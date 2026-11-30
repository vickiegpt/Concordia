//! hetGPU runtime on wgpu: loads PTX, translates it with `ptx_wgsl` and runs
//! it on Vulkan, Metal, DX12 or GL, behind a small CUDA-driver-like C ABI
//! (`include/hetgpu.h`). The browser counterpart is `hetgpu_web/hetgpu.js`,
//! which follows the same memory model so device pointers and snapshots
//! move between the two.
//!
//! Memory model: all device memory is one storage buffer (the heap). A
//! device pointer is `HETGPU_DPTR_BASE + offset`; the base is 4 GiB aligned,
//! so the low 32 bits that WGSL sees are exactly the heap offset.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, c_void, CString};

pub const DPTR_BASE: u64 = 1 << 32;
pub const ALLOC_ALIGN: u64 = 256;
pub const DEFAULT_HEAP_BYTES: u64 = 256 << 20;

pub const HETGPU_SUCCESS: i32 = 0;
pub const HETGPU_ERROR_INVALID_VALUE: i32 = 1;
pub const HETGPU_ERROR_OUT_OF_MEMORY: i32 = 2;
pub const HETGPU_ERROR_NOT_FOUND: i32 = 500;
pub const HETGPU_ERROR_INVALID_PTX: i32 = 218;
pub const HETGPU_ERROR_LAUNCH_FAILED: i32 = 719;
pub const HETGPU_ERROR_NO_DEVICE: i32 = 100;

#[derive(Debug)]
pub struct Error {
    pub code: i32,
    pub message: String,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (code {})", self.message, self.code)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn err<T>(code: i32, message: impl Into<String>) -> Result<T> {
    Err(Error { code, message: message.into() })
}

struct Pipe {
    pipeline: wgpu::ComputePipeline,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

struct Function {
    kernel: ptx_wgsl::Kernel,
    pipes: HashMap<([u32; 3], u32), Pipe>,
}

pub struct Runtime {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: CString,
    heap: wgpu::Buffer,
    heap_bytes: u64,
    allocs: BTreeMap<u64, u64>,
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    staging: Option<wgpu::Buffer>,
    modules: HashMap<u32, Vec<u32>>,
    functions: HashMap<u32, Function>,
    next_handle: u32,
    max_groups: u32,
    pub launches: u64,
}

fn backends() -> wgpu::Backends {
    wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY)
}

impl Runtime {
    /// Opens the adapter chosen by `WGPU_BACKEND` / `WGPU_ADAPTER_NAME`
    /// (default: the high-performance primary-backend adapter).
    pub fn new(heap_bytes: u64) -> Result<Self> {
        pollster::block_on(Self::new_async(heap_bytes))
    }

    async fn new_async(heap_bytes: u64) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: backends(),
            ..wgpu::InstanceDescriptor::from_env_or_default()
        });
        let adapter = match wgpu::util::initialize_adapter_from_env(&instance, None) {
            Ok(a) => a,
            Err(_) => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::from_env()
                        .unwrap_or(wgpu::PowerPreference::HighPerformance),
                    force_fallback_adapter: false,
                    compatible_surface: None,
                })
                .await
                .map_err(|e| Error { code: HETGPU_ERROR_NO_DEVICE, message: format!("no GPU adapter: {e}") })?,
        };
        let info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("hetgpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                ..Default::default()
            })
            .await
            .map_err(|e| Error { code: HETGPU_ERROR_NO_DEVICE, message: format!("request_device: {e}") })?;
        device.on_uncaptured_error(std::sync::Arc::new(|e| eprintln!("hetgpu: uncaptured wgpu error: {e}")));
        let cap = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size) & !(ALLOC_ALIGN - 1);
        let heap_bytes = if heap_bytes == 0 { DEFAULT_HEAP_BYTES } else { heap_bytes };
        if heap_bytes > cap {
            return err(
                HETGPU_ERROR_OUT_OF_MEMORY,
                format!("heap of {heap_bytes} bytes exceeds the adapter's storage binding limit {cap}"),
            );
        }
        let heap_bytes = (heap_bytes + ALLOC_ALIGN - 1) & !(ALLOC_ALIGN - 1);
        let heap = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hetgpu heap"),
            size: heap_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hetgpu"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hetgpu"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let name = CString::new(format!("{} ({:?})", info.name, info.backend)).unwrap_or_default();
        Ok(Self {
            max_groups: device.limits().max_compute_workgroups_per_dimension,
            device,
            queue,
            name,
            heap,
            heap_bytes,
            allocs: BTreeMap::new(),
            layout,
            pipeline_layout,
            staging: None,
            modules: HashMap::new(),
            functions: HashMap::new(),
            next_handle: 1,
            launches: 0,
        })
    }

    pub fn device_name(&self) -> &str {
        self.name.to_str().unwrap_or("")
    }

    pub fn heap_bytes(&self) -> u64 {
        self.heap_bytes
    }

    pub fn allocations(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.allocs.iter().map(|(&o, &s)| (DPTR_BASE + o, s))
    }

    fn rounded(bytes: u64) -> u64 {
        (bytes.max(1) + ALLOC_ALIGN - 1) & !(ALLOC_ALIGN - 1)
    }

    /// First fit; offset 0 is never handed out so a null pointer stays null.
    pub fn alloc(&mut self, bytes: u64) -> Result<u64> {
        let need = Self::rounded(bytes);
        let mut at = ALLOC_ALIGN;
        for (&o, &s) in &self.allocs {
            if o >= at + need {
                break;
            }
            at = at.max(o + Self::rounded(s));
        }
        if at + need > self.heap_bytes {
            return err(HETGPU_ERROR_OUT_OF_MEMORY, format!("out of device memory allocating {bytes} bytes"));
        }
        self.claim(at, bytes)?;
        Ok(DPTR_BASE + at)
    }

    /// Places an allocation at a given pointer (used to restore snapshots).
    pub fn alloc_at(&mut self, dptr: u64, bytes: u64) -> Result<()> {
        let at = dptr.wrapping_sub(DPTR_BASE);
        if dptr < DPTR_BASE || at % ALLOC_ALIGN != 0 || at == 0 || at + Self::rounded(bytes) > self.heap_bytes {
            return err(HETGPU_ERROR_INVALID_VALUE, format!("cannot place {bytes} bytes at {dptr:#x}"));
        }
        let end = at + Self::rounded(bytes);
        if let Some((&o, &s)) = self.allocs.range(..end).next_back() {
            if o + Self::rounded(s) > at {
                return err(HETGPU_ERROR_INVALID_VALUE, format!("{dptr:#x} overlaps a live allocation"));
            }
        }
        self.claim(at, bytes)
    }

    fn claim(&mut self, at: u64, bytes: u64) -> Result<()> {
        self.allocs.insert(at, bytes);
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.heap, at, Some(Self::rounded(bytes)));
        self.queue.submit([enc.finish()]);
        Ok(())
    }

    pub fn free(&mut self, dptr: u64) -> Result<()> {
        match self.allocs.remove(&dptr.wrapping_sub(DPTR_BASE)) {
            Some(_) => Ok(()),
            None => err(HETGPU_ERROR_INVALID_VALUE, format!("{dptr:#x} is not an allocation")),
        }
    }

    fn range(&self, dptr: u64, bytes: u64) -> Result<u64> {
        let at = dptr.wrapping_sub(DPTR_BASE);
        if dptr < DPTR_BASE || at.checked_add(bytes).map_or(true, |e| e > self.heap_bytes) {
            return err(HETGPU_ERROR_INVALID_VALUE, format!("[{dptr:#x}, +{bytes}) is outside device memory"));
        }
        Ok(at)
    }

    pub fn upload(&mut self, dptr: u64, data: &[u8]) -> Result<()> {
        let at = self.range(dptr, data.len() as u64)?;
        if data.is_empty() {
            return Ok(());
        }
        let (lo, hi) = (at & !3, (at + data.len() as u64 + 3) & !3);
        if lo == at && hi == at + data.len() as u64 {
            self.queue.write_buffer(&self.heap, at, data);
            return Ok(());
        }
        // wgpu copies whole words; merge the partial words at the edges.
        let mut words = vec![0u8; (hi - lo) as usize];
        self.read_heap(lo, &mut words)?;
        words[(at - lo) as usize..][..data.len()].copy_from_slice(data);
        self.queue.write_buffer(&self.heap, lo, &words);
        Ok(())
    }

    pub fn download(&mut self, dptr: u64, out: &mut [u8]) -> Result<()> {
        let at = self.range(dptr, out.len() as u64)?;
        if out.is_empty() {
            return Ok(());
        }
        let (lo, hi) = (at & !3, (at + out.len() as u64 + 3) & !3);
        if lo == at && hi == at + out.len() as u64 {
            return self.read_heap(at, out);
        }
        let mut words = vec![0u8; (hi - lo) as usize];
        self.read_heap(lo, &mut words)?;
        out.copy_from_slice(&words[(at - lo) as usize..][..out.len()]);
        Ok(())
    }

    pub fn memset(&mut self, dptr: u64, value: u8, bytes: u64) -> Result<()> {
        let at = self.range(dptr, bytes)?;
        if value == 0 && at % 4 == 0 && bytes % 4 == 0 {
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.clear_buffer(&self.heap, at, Some(bytes));
            self.queue.submit([enc.finish()]);
            return Ok(());
        }
        self.upload(dptr, &vec![value; bytes as usize])
    }

    fn read_heap(&mut self, at: u64, out: &mut [u8]) -> Result<()> {
        let size = out.len() as u64;
        if self.staging.as_ref().map_or(true, |b| b.size() < size) {
            self.staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hetgpu staging"),
                size: size.next_power_of_two().max(1 << 16),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let staging = self.staging.as_ref().unwrap();
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.heap, at, staging, 0, size);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        match rx.recv() {
            Ok(Ok(())) => {}
            other => return err(HETGPU_ERROR_LAUNCH_FAILED, format!("map_async failed: {other:?}")),
        }
        out.copy_from_slice(&slice.get_mapped_range());
        staging.unmap();
        Ok(())
    }

    fn wait(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| Error { code: HETGPU_ERROR_LAUNCH_FAILED, message: format!("device poll: {e}") })
    }

    pub fn synchronize(&mut self) -> Result<()> {
        self.wait()
    }

    fn handle(&mut self) -> u32 {
        let h = self.next_handle;
        self.next_handle += 1;
        h
    }

    /// Translates every `.entry` in the PTX; kernels are compiled to
    /// pipelines lazily, per block shape, at launch.
    pub fn load_module(&mut self, ptx: &str) -> Result<u32> {
        let module = ptx_wgsl::translate(ptx)
            .map_err(|e| Error { code: HETGPU_ERROR_INVALID_PTX, message: format!("PTX translation failed: {e}") })?;
        let mut functions = Vec::new();
        for kernel in module.kernels {
            let h = self.handle();
            self.functions.insert(h, Function { kernel, pipes: HashMap::new() });
            functions.push(h);
        }
        let h = self.handle();
        self.modules.insert(h, functions);
        Ok(h)
    }

    pub fn unload_module(&mut self, module: u32) -> Result<()> {
        let functions = self
            .modules
            .remove(&module)
            .ok_or_else(|| Error { code: HETGPU_ERROR_INVALID_VALUE, message: format!("no module {module}") })?;
        for f in functions {
            self.functions.remove(&f);
        }
        Ok(())
    }

    pub fn get_function(&self, module: u32, name: &str) -> Result<u32> {
        let functions = self
            .modules
            .get(&module)
            .ok_or_else(|| Error { code: HETGPU_ERROR_INVALID_VALUE, message: format!("no module {module}") })?;
        functions
            .iter()
            .copied()
            .find(|f| self.functions[f].kernel.name == name)
            .ok_or_else(|| Error { code: HETGPU_ERROR_NOT_FOUND, message: format!("no kernel named {name}") })
    }

    pub fn kernel(&self, function: u32) -> Result<&ptx_wgsl::Kernel> {
        self.functions
            .get(&function)
            .map(|f| &f.kernel)
            .ok_or_else(|| Error { code: HETGPU_ERROR_INVALID_VALUE, message: format!("no function {function}") })
    }

    fn ensure_pipe(&mut self, function: u32, block: [u32; 3], dynamic_shared: u32) -> Result<()> {
        let f = self
            .functions
            .get_mut(&function)
            .ok_or_else(|| Error { code: HETGPU_ERROR_INVALID_VALUE, message: format!("no function {function}") })?;
        let key = (block, dynamic_shared);
        if !f.pipes.contains_key(&key) {
            let wgsl = f.kernel.wgsl(block, dynamic_shared);
            self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&f.kernel.name),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&f.kernel.name),
                layout: Some(&self.pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            if let Some(e) = pollster::block_on(self.device.pop_error_scope()) {
                return err(HETGPU_ERROR_INVALID_PTX, format!("{}: pipeline creation failed: {e}", f.kernel.name));
            }
            let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hetgpu params"),
                size: f.kernel.uniform_bytes() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hetgpu"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.heap.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: uniform.as_entire_binding() },
                ],
            });
            f.pipes.insert(key, Pipe { pipeline, uniform, bind });
        }
        Ok(())
    }

    /// `args[i]` holds the bytes of parameter `i` (at least its PTX size),
    /// like `kernelParams` of `cuLaunchKernel`.
    pub fn launch(&mut self, function: u32, grid: [u32; 3], block: [u32; 3], dynamic_shared: u32, args: &[&[u8]]) -> Result<()> {
        if grid.iter().chain(block.iter()).any(|&d| d == 0) {
            return err(HETGPU_ERROR_INVALID_VALUE, "zero-sized grid or block");
        }
        let kernel = self.kernel(function)?;
        if args.len() < kernel.params.len() {
            return err(
                HETGPU_ERROR_INVALID_VALUE,
                format!("{} takes {} parameters, got {}", kernel.name, kernel.params.len(), args.len()),
            );
        }
        let mut params = vec![0u8; kernel.uniform_bytes() as usize];
        let max = self.max_groups;
        let (dispatch, fold) = if grid[0] <= max {
            ([grid[0], grid[1], grid[2]], 0)
        } else if grid[2] == 1 {
            ([max, grid[1], grid[0].div_ceil(max)], max)
        } else {
            return err(HETGPU_ERROR_INVALID_VALUE, format!("grid {grid:?} exceeds {max} workgroups per dimension"));
        };
        if dispatch[1] > max || dispatch[2] > max {
            return err(HETGPU_ERROR_INVALID_VALUE, format!("grid {grid:?} exceeds {max} workgroups per dimension"));
        }
        for (i, v) in [grid[0], grid[1], grid[2], fold].iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (p, a) in kernel.params.iter().zip(args) {
            let size = p.size as usize;
            if a.len() < size {
                return err(HETGPU_ERROR_INVALID_VALUE, format!("parameter {} needs {size} bytes", p.name));
            }
            let at = (ptx_wgsl::PARAM_HEADER_BYTES + p.offset) as usize;
            params[at..at + size].copy_from_slice(&a[..size]);
        }
        self.ensure_pipe(function, block, dynamic_shared)?;
        let pipe = &self.functions[&function].pipes[&(block, dynamic_shared)];
        self.queue.write_buffer(&pipe.uniform, 0, &params);
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe.pipeline);
            pass.set_bind_group(0, &pipe.bind, &[]);
            pass.dispatch_workgroups(dispatch[0], dispatch[1], dispatch[2]);
        }
        self.queue.submit([enc.finish()]);
        self.launches += 1;
        Ok(())
    }
}

// ---------------------------------------------------------------- C ABI

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn status(r: Result<()>) -> i32 {
    match r {
        Ok(()) => HETGPU_SUCCESS,
        Err(e) => {
            let code = e.code;
            LAST_ERROR.with(|l| *l.borrow_mut() = CString::new(e.message.replace('\0', " ")).unwrap_or_default());
            code
        }
    }
}

unsafe fn rt<'a>(p: *mut Runtime) -> Result<&'a mut Runtime> {
    p.as_mut().ok_or(Error { code: HETGPU_ERROR_INVALID_VALUE, message: "null runtime".into() })
}

unsafe fn bytes<'a>(p: *const c_void, n: u64) -> Result<&'a [u8]> {
    if n == 0 {
        return Ok(&[]);
    }
    if p.is_null() {
        return err(HETGPU_ERROR_INVALID_VALUE, "null host pointer");
    }
    Ok(std::slice::from_raw_parts(p as *const u8, n as usize))
}

unsafe fn text<'a>(p: *const c_char, n: usize) -> Result<&'a str> {
    std::str::from_utf8(bytes(p as *const c_void, n as u64)?)
        .map_err(|_| Error { code: HETGPU_ERROR_INVALID_VALUE, message: "text is not UTF-8".into() })
}

macro_rules! out {
    ($p:expr, $v:expr) => {{
        let v = $v;
        match $p.as_mut() {
            Some(o) => {
                *o = v;
                Ok(())
            }
            None => err(HETGPU_ERROR_INVALID_VALUE, "null output pointer"),
        }
    }};
}

#[no_mangle]
pub extern "C" fn hetgpu_last_error() -> *const c_char {
    LAST_ERROR.with(|l| l.borrow().as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_create(heap_bytes: u64, out: *mut *mut Runtime) -> i32 {
    status((|| out!(out, Box::into_raw(Box::new(Runtime::new(heap_bytes)?))))())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_destroy(p: *mut Runtime) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_device_name(p: *mut Runtime) -> *const c_char {
    p.as_ref().map_or(std::ptr::null(), |r| r.name.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_heap_bytes(p: *mut Runtime) -> u64 {
    p.as_ref().map_or(0, |r| r.heap_bytes)
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_mem_alloc(p: *mut Runtime, bytes: u64, dptr: *mut u64) -> i32 {
    status((|| out!(dptr, rt(p)?.alloc(bytes)?))())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_mem_alloc_at(p: *mut Runtime, dptr: u64, bytes: u64) -> i32 {
    status((|| rt(p)?.alloc_at(dptr, bytes))())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_mem_free(p: *mut Runtime, dptr: u64) -> i32 {
    status((|| rt(p)?.free(dptr))())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_mem_count(p: *mut Runtime) -> u64 {
    p.as_ref().map_or(0, |r| r.allocs.len() as u64)
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_mem_get(p: *mut Runtime, index: u64, dptr: *mut u64, bytes: *mut u64) -> i32 {
    status((|| {
        let (d, b) = rt(p)?
            .allocations()
            .nth(index as usize)
            .ok_or(Error { code: HETGPU_ERROR_INVALID_VALUE, message: format!("no allocation #{index}") })?;
        out!(dptr, d)?;
        out!(bytes, b)
    })())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_memcpy_htod(p: *mut Runtime, dst: u64, src: *const c_void, n: u64) -> i32 {
    status((|| rt(p)?.upload(dst, bytes(src, n)?))())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_memcpy_dtoh(p: *mut Runtime, dst: *mut c_void, src: u64, n: u64) -> i32 {
    status((|| {
        if n != 0 && dst.is_null() {
            return err(HETGPU_ERROR_INVALID_VALUE, "null host pointer");
        }
        let out = if n == 0 { &mut [][..] } else { std::slice::from_raw_parts_mut(dst as *mut u8, n as usize) };
        rt(p)?.download(src, out)
    })())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_memset_d8(p: *mut Runtime, dst: u64, value: u8, n: u64) -> i32 {
    status((|| rt(p)?.memset(dst, value, n))())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_synchronize(p: *mut Runtime) -> i32 {
    status((|| rt(p)?.synchronize())())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_module_load(p: *mut Runtime, ptx: *const c_char, len: usize, module: *mut u32) -> i32 {
    status((|| out!(module, rt(p)?.load_module(text(ptx, len)?)?))())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_module_unload(p: *mut Runtime, module: u32) -> i32 {
    status((|| rt(p)?.unload_module(module))())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_module_get_function(
    p: *mut Runtime,
    module: u32,
    name: *const c_char,
    len: usize,
    function: *mut u32,
) -> i32 {
    status((|| out!(function, rt(p)?.get_function(module, text(name, len)?)?))())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_function_param_count(p: *mut Runtime, function: u32, count: *mut u32) -> i32 {
    status((|| out!(count, rt(p)?.kernel(function)?.params.len() as u32))())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_function_param_size(p: *mut Runtime, function: u32, index: u32, size: *mut u32) -> i32 {
    status((|| {
        let k = rt(p)?.kernel(function)?;
        let s = k
            .params
            .get(index as usize)
            .ok_or(Error { code: HETGPU_ERROR_INVALID_VALUE, message: format!("{} has no parameter {index}", k.name) })?
            .size;
        out!(size, s)
    })())
}

#[no_mangle]
pub unsafe extern "C" fn hetgpu_launch_kernel(
    p: *mut Runtime,
    function: u32,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared_bytes: u32,
    args: *const *const c_void,
) -> i32 {
    status((|| {
        let r = rt(p)?;
        let sizes: Vec<u32> = r.kernel(function)?.params.iter().map(|q| q.size).collect();
        if !sizes.is_empty() && args.is_null() {
            return err(HETGPU_ERROR_INVALID_VALUE, "null kernel parameter array");
        }
        let mut slices = Vec::with_capacity(sizes.len());
        for (i, &s) in sizes.iter().enumerate() {
            slices.push(bytes(*args.add(i), s as u64)?);
        }
        r.launch(function, [gx, gy, gz], [bx, by, bz], shared_bytes, &slices)
    })())
}
