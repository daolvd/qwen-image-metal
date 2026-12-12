#include "common.h"
#include "gemm_quant.metal"
#include "gemm_swiglu.metal"
#include "gemm_dense.metal"
#include "flash_attn.metal"
#include "elementwise.metal"

// Smoke test kernel to verify pure Rust + Metal .metallib pipeline
kernel void smoke_add_f32(
    device const float * a [[buffer(0)]],
    device const float * b [[buffer(1)]],
    device       float * c [[buffer(2)]],
    constant uint32_t  & n [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < n) {
        c[tid] = a[tid] + b[tid];
    }
}
