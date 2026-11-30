// hetGPU for the browser: run PTX on WebGPU.
//
// The twin of the native `hetgpu_wgpu` runtime. PTX is translated to WGSL by
// ptx_wgsl compiled to wasm (ptx_wgsl_web.wasm), and kernels run on one
// storage-buffer heap. Allocation, the parameter block, grid folding, device
// pointer values and error codes all match the native runtime, so a guest
// (and its snapshots) cannot tell which one it is running on.

export const DPTR_BASE = 1n << 32n;
export const ALLOC_ALIGN = 256;
export const PARAM_HEADER_BYTES = 16;
export const DEFAULT_HEAP_BYTES = 64 << 20;

export const Status = Object.freeze({
  SUCCESS: 0,
  INVALID_VALUE: 1,
  OUT_OF_MEMORY: 2,
  NO_DEVICE: 100,
  INVALID_PTX: 218,
  NOT_FOUND: 500,
  LAUNCH_FAILED: 719,
});

export class HetGpuError extends Error {
  constructor(code, message) {
    super(message);
    this.name = 'HetGpuError';
    this.code = code;
  }
}

const fail = (code, message) => {
  throw new HetGpuError(code, message);
};

const hex = (v) => '0x' + BigInt(v).toString(16);

/** ptx_wgsl compiled to wasm32: PTX text in, kernel metadata + WGSL out. */
export class PtxTranslator {
  static async load(source) {
    let result;
    if (source instanceof WebAssembly.Module) {
      result = { instance: await WebAssembly.instantiate(source, {}) };
    } else if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
      result = await WebAssembly.instantiate(source, {});
    } else {
      const response = source instanceof Response ? source : await fetch(source);
      if (!response.ok) fail(Status.NO_DEVICE, `cannot fetch ptx_wgsl: HTTP ${response.status}`);
      const bytes = await response.arrayBuffer();
      result = await WebAssembly.instantiate(bytes, {});
    }
    return new PtxTranslator(result.instance.exports);
  }

  constructor(exports) {
    this.x = exports;
  }

  translate(ptx) {
    const x = this.x;
    const bytes = typeof ptx === 'string' ? new TextEncoder().encode(ptx) : ptx;
    const p = x.hg_alloc(bytes.length);
    new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes);
    try {
      x.hg_translate(p, bytes.length);
    } finally {
      x.hg_free(p, bytes.length);
    }
    const json = new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.hg_result_ptr(), x.hg_result_len()));
    const r = JSON.parse(json);
    if (!r.ok) fail(Status.INVALID_PTX, `PTX translation failed: ${r.error}`);
    return r.kernels;
  }
}

/** Same substitution as `ptx_wgsl::Kernel::wgsl`. */
export function kernelWgsl(kernel, block, dynamicShared) {
  const words = Math.max(1, Math.floor((kernel.shared_bytes + dynamicShared + 3) / 4));
  return kernel.template
    .replaceAll('__HG_WG__', `${block[0]}u, ${block[1]}u, ${block[2]}u`)
    .replaceAll('__HG_SMEM_WORDS__', `${words}`);
}

const LIMITS = [
  'maxStorageBufferBindingSize',
  'maxBufferSize',
  'maxComputeWorkgroupStorageSize',
  'maxComputeInvocationsPerWorkgroup',
  'maxComputeWorkgroupSizeX',
  'maxComputeWorkgroupSizeY',
  'maxComputeWorkgroupSizeZ',
  'maxComputeWorkgroupsPerDimension',
];

const rounded = (bytes) => Math.ceil(Math.max(1, bytes) / ALLOC_ALIGN) * ALLOC_ALIGN;

export class HetGpu {
  /**
   * @param {object} o
   * @param {PtxTranslator} o.translator
   * @param {number} [o.heapBytes]
   * @param {GPUAdapter} [o.adapter]
   */
  static async create({ translator, heapBytes = DEFAULT_HEAP_BYTES, adapter, powerPreference = 'high-performance' } = {}) {
    if (!translator) fail(Status.INVALID_VALUE, 'a PtxTranslator is required');
    if (typeof navigator === 'undefined' || !navigator.gpu) fail(Status.NO_DEVICE, 'WebGPU is not available');
    adapter ??= await navigator.gpu.requestAdapter({ powerPreference });
    if (!adapter) fail(Status.NO_DEVICE, 'no WebGPU adapter');
    const requiredLimits = {};
    for (const k of LIMITS) if (k in adapter.limits) requiredLimits[k] = adapter.limits[k];
    const device = await adapter.requestDevice({ label: 'hetgpu', requiredLimits });
    return new HetGpu(adapter, device, translator, heapBytes);
  }

  constructor(adapter, device, translator, heapBytes) {
    const lim = device.limits;
    // Adapters may report limits up to 2^32 - 1, which JS bitwise ops would
    // wrap negative; heap offsets also go through `& ~3`, so stay below 2^31.
    const cap = Math.floor(Math.min(lim.maxStorageBufferBindingSize, lim.maxBufferSize, 2 ** 31) / ALLOC_ALIGN) * ALLOC_ALIGN;
    if (heapBytes > cap) fail(Status.OUT_OF_MEMORY, `heap of ${heapBytes} bytes exceeds the adapter's storage binding limit ${cap}`);
    const info = adapter.info || {};
    this.deviceName = [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') + ' (WebGPU)';
    this.device = device;
    this.queue = device.queue;
    this.translator = translator;
    this.heapBytes = rounded(heapBytes);
    this.maxGroups = lim.maxComputeWorkgroupsPerDimension;
    this.maxSharedBytes = lim.maxComputeWorkgroupStorageSize;
    this.heap = device.createBuffer({
      label: 'hetgpu heap',
      size: this.heapBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.layout = device.createBindGroupLayout({
      label: 'hetgpu',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });
    this.pipelineLayout = device.createPipelineLayout({ label: 'hetgpu', bindGroupLayouts: [this.layout] });
    this.allocs = new Map(); // heap offset -> requested bytes
    this.modules = new Map(); // handle -> [function handles]
    this.functions = new Map(); // handle -> { kernel, pipes: Map }
    this.nextHandle = 1;
    this.launches = 0;
    // When set, a launch with a new block shape compiles its pipeline
    // synchronously instead of returning a Promise (for guests that cannot
    // wait, e.g. a reactor called once per animation frame).
    this.syncPipelines = false;
    this.staging = null;
    this.lost = null;
    device.lost.then((i) => {
      this.lost = i.message || i.reason || 'device lost';
    });
    device.addEventListener?.('uncapturederror', (e) => console.warn('hetgpu: uncaptured WebGPU error:', e.error?.message));
  }

  destroy() {
    this.heap.destroy();
    this.staging?.destroy();
    this.device.destroy();
  }

  // ------------------------------------------------------------ memory

  allocations() {
    return [...this.allocs.entries()].sort((a, b) => a[0] - b[0]).map(([o, s]) => [DPTR_BASE + BigInt(o), s]);
  }

  /** First fit; offset 0 is never handed out so a null pointer stays null. */
  alloc(bytes) {
    bytes = Number(bytes);
    if (!(bytes >= 0)) fail(Status.INVALID_VALUE, `bad allocation size ${bytes}`);
    const need = rounded(bytes);
    let at = ALLOC_ALIGN;
    for (const [o, s] of [...this.allocs.entries()].sort((a, b) => a[0] - b[0])) {
      if (o >= at + need) break;
      at = Math.max(at, o + rounded(s));
    }
    if (at + need > this.heapBytes) fail(Status.OUT_OF_MEMORY, `out of device memory allocating ${bytes} bytes`);
    this.#claim(at, bytes);
    return DPTR_BASE + BigInt(at);
  }

  /** Places an allocation at a given pointer (used to restore snapshots). */
  allocAt(dptr, bytes) {
    dptr = BigInt(dptr);
    bytes = Number(bytes);
    const at = Number(dptr - DPTR_BASE);
    if (dptr < DPTR_BASE || at % ALLOC_ALIGN !== 0 || at === 0 || at + rounded(bytes) > this.heapBytes) {
      fail(Status.INVALID_VALUE, `cannot place ${bytes} bytes at ${hex(dptr)}`);
    }
    const end = at + rounded(bytes);
    for (const [o, s] of this.allocs) {
      if (o < end && o + rounded(s) > at) fail(Status.INVALID_VALUE, `${hex(dptr)} overlaps a live allocation`);
    }
    this.#claim(at, bytes);
  }

  #claim(at, bytes) {
    this.allocs.set(at, bytes);
    const enc = this.device.createCommandEncoder();
    enc.clearBuffer(this.heap, at, rounded(bytes));
    this.queue.submit([enc.finish()]);
  }

  free(dptr) {
    const at = Number(BigInt(dptr) - DPTR_BASE);
    if (!this.allocs.delete(at)) fail(Status.INVALID_VALUE, `${hex(dptr)} is not an allocation`);
  }

  #range(dptr, bytes) {
    dptr = BigInt(dptr);
    const at = dptr - DPTR_BASE;
    if (dptr < DPTR_BASE || at + BigInt(bytes) > BigInt(this.heapBytes)) {
      fail(Status.INVALID_VALUE, `[${hex(dptr)}, +${bytes}) is outside device memory`);
    }
    return Number(at);
  }

  /** Host to device. Returns a Promise only for copies that are not
   * word-aligned, which need the edge words read back first. */
  upload(dptr, data) {
    const at = this.#range(dptr, data.length);
    if (data.length === 0) return;
    const lo = at & ~3;
    const hi = (at + data.length + 3) & ~3;
    if (lo === at && hi === at + data.length) {
      this.queue.writeBuffer(this.heap, at, data);
      return;
    }
    return this.#readHeap(lo, hi - lo).then((words) => {
      words.set(data, at - lo);
      this.queue.writeBuffer(this.heap, lo, words);
    });
  }

  async download(dptr, bytes) {
    bytes = Number(bytes);
    const at = this.#range(dptr, bytes);
    if (bytes === 0) return new Uint8Array(0);
    const lo = at & ~3;
    const hi = (at + bytes + 3) & ~3;
    const words = await this.#readHeap(lo, hi - lo);
    return lo === at && hi === at + bytes ? words : words.slice(at - lo, at - lo + bytes);
  }

  memset(dptr, value, bytes) {
    bytes = Number(bytes);
    const at = this.#range(dptr, bytes);
    if ((value & 0xff) === 0 && at % 4 === 0 && bytes % 4 === 0) {
      const enc = this.device.createCommandEncoder();
      enc.clearBuffer(this.heap, at, bytes);
      this.queue.submit([enc.finish()]);
      return;
    }
    return this.upload(dptr, new Uint8Array(bytes).fill(value & 0xff));
  }

  async #readHeap(at, size) {
    this.#checkLost();
    if (!this.staging || this.staging.size < size) {
      this.staging?.destroy();
      let s = 1 << 16;
      while (s < size) s *= 2;
      this.staging = this.device.createBuffer({
        label: 'hetgpu staging',
        size: s,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
    }
    const staging = this.staging;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.heap, at, staging, 0, size);
    this.queue.submit([enc.finish()]);
    try {
      await staging.mapAsync(GPUMapMode.READ, 0, size);
    } catch (e) {
      fail(Status.LAUNCH_FAILED, `mapAsync failed: ${e.message}`);
    }
    const out = new Uint8Array(staging.getMappedRange(0, size).slice(0));
    staging.unmap();
    return out;
  }

  async synchronize() {
    await this.queue.onSubmittedWorkDone();
    this.#checkLost();
  }

  #checkLost() {
    if (this.lost) fail(Status.LAUNCH_FAILED, `WebGPU device lost: ${this.lost}`);
  }

  // ------------------------------------------------------------ modules

  /** Translates every `.entry`; pipelines are built lazily per block shape. */
  loadModule(ptx) {
    const kernels = this.translator.translate(ptx);
    const functions = kernels.map((kernel) => {
      const h = this.nextHandle++;
      this.functions.set(h, { kernel, pipes: new Map() });
      return h;
    });
    const h = this.nextHandle++;
    this.modules.set(h, functions);
    return h;
  }

  unloadModule(module) {
    const fns = this.modules.get(module);
    if (!fns) fail(Status.INVALID_VALUE, `no module ${module}`);
    this.modules.delete(module);
    for (const f of fns) this.functions.delete(f);
  }

  getFunction(module, name) {
    const fns = this.modules.get(module);
    if (!fns) fail(Status.INVALID_VALUE, `no module ${module}`);
    const f = fns.find((f) => this.functions.get(f).kernel.name === name);
    if (f === undefined) fail(Status.NOT_FOUND, `no kernel named ${name}`);
    return f;
  }

  kernel(fn) {
    const f = this.functions.get(fn);
    if (!f) fail(Status.INVALID_VALUE, `no function ${fn}`);
    return f.kernel;
  }

  #shader(f, block, dynamicShared) {
    const k = f.kernel;
    if (k.shared_bytes + dynamicShared > this.maxSharedBytes) {
      fail(Status.INVALID_VALUE, `${k.name}: ${k.shared_bytes + dynamicShared} bytes of shared memory exceed ${this.maxSharedBytes}`);
    }
    const module = this.device.createShaderModule({ label: k.name, code: kernelWgsl(k, block, dynamicShared) });
    return { label: k.name, layout: this.pipelineLayout, compute: { module, entryPoint: 'main' } };
  }

  async #makePipe(f, block, dynamicShared) {
    const desc = this.#shader(f, block, dynamicShared);
    let pipeline;
    try {
      pipeline = await this.device.createComputePipelineAsync(desc);
    } catch (e) {
      const info = await desc.compute.module.getCompilationInfo?.();
      const msgs = (info?.messages || []).filter((m) => m.type === 'error').map((m) => `${m.lineNum}:${m.linePos} ${m.message}`);
      fail(Status.INVALID_PTX, `${f.kernel.name}: pipeline creation failed: ${e.message}${msgs.length ? ' — ' + msgs.join('; ') : ''}`);
    }
    return this.#bindPipe(f.kernel, pipeline);
  }

  /** Validation errors of a synchronously created pipeline surface later, as
   * an uncaptured error. */
  #makePipeSync(f, block, dynamicShared) {
    return this.#bindPipe(f.kernel, this.device.createComputePipeline(this.#shader(f, block, dynamicShared)));
  }

  #bindPipe(k, pipeline) {
    const uniform = this.device.createBuffer({
      label: 'hetgpu params',
      size: k.uniform_bytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const bind = this.device.createBindGroup({
      label: 'hetgpu',
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.heap } },
        { binding: 1, resource: { buffer: uniform } },
      ],
    });
    return { pipeline, uniform, bind };
  }

  /**
   * `args[i]` holds the bytes of parameter `i` (at least its PTX size), like
   * `kernelParams` of `cuLaunchKernel`. Returns a Promise the first time a
   * (kernel, block, dynamic shared) shape is launched, while its pipeline is
   * compiled; later launches are enqueued synchronously.
   */
  launch(fn, grid, block, dynamicShared, args) {
    this.#checkLost();
    if ([...grid, ...block].some((d) => !(d > 0))) fail(Status.INVALID_VALUE, 'zero-sized grid or block');
    const f = this.functions.get(fn);
    if (!f) fail(Status.INVALID_VALUE, `no function ${fn}`);
    const k = f.kernel;
    if (args.length < k.params.length) fail(Status.INVALID_VALUE, `${k.name} takes ${k.params.length} parameters, got ${args.length}`);
    const params = new Uint8Array(k.uniform_bytes);
    const max = this.maxGroups;
    let dispatch;
    let fold = 0;
    if (grid[0] <= max) {
      dispatch = [grid[0], grid[1], grid[2]];
    } else if (grid[2] === 1) {
      dispatch = [max, grid[1], Math.ceil(grid[0] / max)];
      fold = max;
    } else {
      fail(Status.INVALID_VALUE, `grid [${grid}] exceeds ${max} workgroups per dimension`);
    }
    if (dispatch[1] > max || dispatch[2] > max) fail(Status.INVALID_VALUE, `grid [${grid}] exceeds ${max} workgroups per dimension`);
    new Uint32Array(params.buffer, 0, 4).set([grid[0], grid[1], grid[2], fold]);
    k.params.forEach((p, i) => {
      if (args[i].length < p.size) fail(Status.INVALID_VALUE, `parameter ${p.name} needs ${p.size} bytes`);
      params.set(args[i].subarray(0, p.size), PARAM_HEADER_BYTES + p.offset);
    });
    const key = `${block.join('x')}+${dynamicShared}`;
    const go = (pipe) => {
      this.queue.writeBuffer(pipe.uniform, 0, params);
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe.pipeline);
      pass.setBindGroup(0, pipe.bind);
      pass.dispatchWorkgroups(dispatch[0], dispatch[1], dispatch[2]);
      pass.end();
      this.queue.submit([enc.finish()]);
      this.launches++;
    };
    let pipe = f.pipes.get(key);
    if (!pipe && this.syncPipelines) {
      pipe = this.#makePipeSync(f, block, dynamicShared);
      f.pipes.set(key, pipe);
    }
    if (pipe) return go(pipe);
    return this.#makePipe(f, block, dynamicShared).then((p) => {
      f.pipes.set(key, p);
      go(p);
    });
  }

  // ------------------------------------------------------------ display

  /** A WebGPU canvas context that present() can copy into. */
  configureCanvas(canvas) {
    const context = canvas.getContext('webgpu');
    if (!context) fail(Status.NO_DEVICE, 'cannot get a WebGPU canvas context');
    context.configure({
      device: this.device,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      alphaMode: 'premultiplied',
    });
    return context;
  }

  /** Copies w x h RGBA8 pixels at dptr (`stride` pixels per row, a multiple
   * of 64) into the canvas's current texture: no readback, no CPU copy. */
  present(context, dptr, w, h, stride) {
    this.#checkLost();
    if (!(w > 0 && h > 0) || stride < w || stride % 64) fail(Status.INVALID_VALUE, `bad frame ${w}x${h} (stride ${stride})`);
    const at = this.#range(dptr, (stride * (h - 1) + w) * 4);
    const texture = context.getCurrentTexture();
    if (texture.width < w || texture.height < h) fail(Status.INVALID_VALUE, `frame ${w}x${h} exceeds the canvas`);
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToTexture({ buffer: this.heap, offset: at, bytesPerRow: stride * 4, rowsPerImage: h }, { texture }, { width: w, height: h });
    this.queue.submit([enc.finish()]);
  }
}
