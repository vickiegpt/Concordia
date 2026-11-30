# hetGPU on WebGPU: `ptx_wgsl`, `hetgpu_wgpu`, `hetgpu_web`

These crates run CUDA PTX without CUDA. PTX is translated to WGSL compute
shaders, which run on WebGPU in a browser and, through wgpu, on Vulkan,
Metal, DX12 or GL natively. [MVVM](https://github.com/Multi-V-VM/MVVM) uses
them so that wasm32 guests can launch PTX kernels in both places and migrate
between them (live demo: <https://asplos.dev/MVVM/>).

| Crate / file | What it is |
|---|---|
| `ptx_wgsl` | PTX → WGSL translator: `ptx_wgsl::translate(ptx) -> Result<Module>`; per kernel a WGSL template (`Kernel::wgsl(block, dynamic_shared)` specializes it), the parameter layout and any warnings |
| `hetgpu_wgpu` | Native runtime on wgpu, with a CUDA-driver-like C API in `hetgpu_wgpu/include/hetgpu.h` (rlib, staticlib, cdylib) |
| `hetgpu_web/ptx_wgsl_web` | `ptx_wgsl` built for `wasm32-unknown-unknown`, for the browser |
| `hetgpu_web/hetgpu.js` | Browser runtime: `PtxTranslator` and `HetGpu` (alloc, upload, download, memset, loadModule, getFunction, launch, synchronize, configureCanvas, present) |

## Translation model

WebGPU has no physical pointers, no 64-bit integers and only structured
control flow. `ptx_wgsl` therefore:

- maps device memory to one storage buffer (`heap`, `array<u32>`); a device
  pointer is a byte offset into it. `.shared` becomes a workgroup array and
  `.local` a private one. Kernel parameters live in a uniform buffer behind a
  16-byte header holding the grid size;
- keeps the low 32 bits of 64-bit integer registers. Address arithmetic on
  buffers below 4 GiB is exact; 64-bit division, right shifts and comparisons
  only see the low word and are reported as warnings;
- rebuilds structured `loop`/`if` from the PTX CFG. Reducible CFGs whose loops
  have a single exit (plus exits that return) are supported, which covers
  nvcc and clang output for structured CUDA.

## Runtimes

Both runtimes behave identically, so a program (and its snapshots) cannot
tell them apart:

- Device pointers are `0x1_0000_0000 + offset` into one heap; allocations are
  zero-filled and 256-byte aligned. `hetgpu_mem_alloc_at` / `allocAt`
  recreate an allocation at a given pointer when restoring a snapshot.
- Grids wider than the per-dimension workgroup limit are folded into the z
  dimension when `gridDim.z == 1`.
- Errors are CUresult-compatible codes (`HETGPU_ERROR_*`, `Status`).
- Copies and launches are ordered like one CUDA stream.

The native heap defaults to 256 MiB (`hetgpu_create(0, …)`); the browser heap
to 64 MiB. Choose the native adapter with `WGPU_BACKEND=vulkan|metal|dx12|gl`
and `WGPU_ADAPTER_NAME=<substring>` (for example `llvmpipe`).

`HetGpu.present(context, dptr, w, h, stride)` copies RGBA8 pixels from
device memory straight into a WebGPU canvas texture configured with
`configureCanvas(canvas)`; `stride` (in pixels) must be a multiple of 64.

## Build and test

```sh
cargo test --release -p ptx_wgsl -p hetgpu_wgpu   # naga validation; kernels vs a CPU reference on the selected adapter
cargo build --release -p hetgpu_wgpu              # target/release/libhetgpu_wgpu.a
hetgpu_web/build.sh                               # hetgpu_web/dist/{hetgpu.js,ptx_wgsl_web.wasm}
node hetgpu_web/test/run.mjs                      # browser self-test (playwright; CHROMIUM=chrome-headless-shell)
```

`hetgpu_web/build.sh` needs the `wasm32-unknown-unknown` Rust target and uses
binaryen's `wasm-opt` when available. `hetgpu_wgpu`'s tests are skipped on a
machine without a GPU adapter; lavapipe (`mesa-vulkan-drivers`) is enough.
