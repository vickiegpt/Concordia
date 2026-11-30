/* hetGPU wgpu runtime: run PTX on Vulkan / Metal / DX12 / GL through
 * ptx_wgsl (PTX -> WGSL). A CUDA-driver-like subset; every call returns 0 on
 * success or a CUresult-compatible error code, with the message available
 * from hetgpu_last_error() on the calling thread.
 *
 * Device pointers are HETGPU_DPTR_BASE + an offset into one device heap, so
 * a pointer means the same thing on every backend (including the browser
 * runtime, hetgpu_web/hetgpu.js) and survives snapshot/restore through
 * hetgpu_mem_alloc_at. The adapter is chosen with WGPU_BACKEND and
 * WGPU_ADAPTER_NAME (e.g. WGPU_ADAPTER_NAME=llvmpipe for lavapipe). */
#ifndef HETGPU_H
#define HETGPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HETGPU_DPTR_BASE 0x100000000ull

enum {
    HETGPU_SUCCESS = 0,
    HETGPU_ERROR_INVALID_VALUE = 1,
    HETGPU_ERROR_OUT_OF_MEMORY = 2,
    HETGPU_ERROR_NO_DEVICE = 100,
    HETGPU_ERROR_INVALID_PTX = 218,
    HETGPU_ERROR_NOT_FOUND = 500,
    HETGPU_ERROR_LAUNCH_FAILED = 719,
};

typedef struct hetgpu_runtime hetgpu_runtime;

const char *hetgpu_last_error(void);

/* heap_bytes == 0 selects the default (256 MiB). */
int hetgpu_create(uint64_t heap_bytes, hetgpu_runtime **out);
void hetgpu_destroy(hetgpu_runtime *rt);
const char *hetgpu_device_name(hetgpu_runtime *rt);
uint64_t hetgpu_heap_bytes(hetgpu_runtime *rt);

/* Allocations are zero-filled and 256-byte aligned. */
int hetgpu_mem_alloc(hetgpu_runtime *rt, uint64_t bytes, uint64_t *dptr);
int hetgpu_mem_alloc_at(hetgpu_runtime *rt, uint64_t dptr, uint64_t bytes);
int hetgpu_mem_free(hetgpu_runtime *rt, uint64_t dptr);
uint64_t hetgpu_mem_count(hetgpu_runtime *rt);
int hetgpu_mem_get(hetgpu_runtime *rt, uint64_t index, uint64_t *dptr, uint64_t *bytes);

/* Copies and launches are ordered like a single CUDA stream; dtoh waits. */
int hetgpu_memcpy_htod(hetgpu_runtime *rt, uint64_t dst, const void *src, uint64_t bytes);
int hetgpu_memcpy_dtoh(hetgpu_runtime *rt, void *dst, uint64_t src, uint64_t bytes);
int hetgpu_memset_d8(hetgpu_runtime *rt, uint64_t dst, uint8_t value, uint64_t bytes);
int hetgpu_synchronize(hetgpu_runtime *rt);

int hetgpu_module_load(hetgpu_runtime *rt, const char *ptx, size_t len, uint32_t *module);
int hetgpu_module_unload(hetgpu_runtime *rt, uint32_t module);
int hetgpu_module_get_function(hetgpu_runtime *rt, uint32_t module, const char *name, size_t len,
                               uint32_t *function);
int hetgpu_function_param_count(hetgpu_runtime *rt, uint32_t function, uint32_t *count);
int hetgpu_function_param_size(hetgpu_runtime *rt, uint32_t function, uint32_t index, uint32_t *size);

/* args[i] points at the value of parameter i, as in cuLaunchKernel. */
int hetgpu_launch_kernel(hetgpu_runtime *rt, uint32_t function, uint32_t gx, uint32_t gy, uint32_t gz,
                         uint32_t bx, uint32_t by, uint32_t bz, uint32_t shared_bytes,
                         const void *const *args);

#ifdef __cplusplus
}
#endif

#endif
