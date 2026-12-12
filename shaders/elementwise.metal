#pragma once
#include "common.h"

// ============================================================================
// KERNEL 5: Single-Pass Fused Elementwise & Layout Kernels (M3)
// Zero multi-pass DRAM traffic; zero C++/ggml-ext command buffer splits!
// ============================================================================

// ----------------------------------------------------------------------------
// 5.1 Single-Pass Register-Cached LayerNorm(eps) * (1 + Mod[(m < prefix_len) ? 1 : 0])
// - Input X: float[M, D] (D = 4096)
// - Mod: float[2, D] (row 0 = image/target modulation, row 1 = prefix modulation)
// - Output Y: half[M, D] or bfloat[M, D] (controlled by FC_OUT_BF16)
// - 1 threadgroup (256 threads) per token row -> each thread holds 16 floats in regs!
//   DRAM: 1 read of X + 1 write of Y (vs 5 passes in ggml norm.metal!)
// ----------------------------------------------------------------------------
kernel void layernorm_mod_f16(
    device const float * X   [[buffer(0)]],
    device const float * Mod [[buffer(1)]],
    device       void  * Y   [[buffer(2)]],
    constant LayerNormModParams & p [[buffer(3)]],
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint sg_id   [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    if (row_idx >= p.M) return;

    // Supports D = 4096 with 256 threads (16 elements = 4 float4 per thread)
    device const float * xp = X + (ulong)row_idx * p.D;
    const uint base_c = tid * 16;

    float4 x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
    float local_sum = 0.0f;
    if (base_c + 16 <= p.D) {
        x0 = *(device const float4 *)(xp + base_c + 0);
        x1 = *(device const float4 *)(xp + base_c + 4);
        x2 = *(device const float4 *)(xp + base_c + 8);
        x3 = *(device const float4 *)(xp + base_c + 12);
        local_sum = (x0.x + x0.y + x0.z + x0.w)
                  + (x1.x + x1.y + x1.z + x1.w)
                  + (x2.x + x2.y + x2.z + x2.w)
                  + (x3.x + x3.y + x3.z + x3.w);
    }

    threadgroup float sReduce[16];
    float sg_sum = simd_sum(local_sum);
    if (lane_id == 0) sReduce[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sum = 0.0f;
    if (sg_id == 0) {
        float v = (lane_id < 8) ? sReduce[lane_id] : 0.0f;
        float s = simd_sum(v);
        if (lane_id == 0) sReduce[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total_sum = sReduce[0];
    const float mean = total_sum / float(p.D);

    x0 -= mean; x1 -= mean; x2 -= mean; x3 -= mean;
    const float local_var = dot(x0, x0) + dot(x1, x1) + dot(x2, x2) + dot(x3, x3);

    float sg_var = simd_sum(local_var);
    if (lane_id == 0) sReduce[8 + sg_id] = sg_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float v = (lane_id < 8) ? sReduce[8 + lane_id] : 0.0f;
        float s = simd_sum(v);
        if (lane_id == 0) sReduce[8] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float var = sReduce[8] / float(p.D);
    const float inv_std = rsqrt(var + p.eps);

    if (base_c + 16 <= p.D) {
        const uint mod_row = (row_idx < p.prefix_len) ? 1u : 0u;
        device const float * mp = Mod + (ulong)mod_row * p.D + base_c;
        const float4 m0 = 1.0f + *(device const float4 *)(mp + 0);
        const float4 m1 = 1.0f + *(device const float4 *)(mp + 4);
        const float4 m2 = 1.0f + *(device const float4 *)(mp + 8);
        const float4 m3 = 1.0f + *(device const float4 *)(mp + 12);

        const float4 o0 = (x0 * inv_std) * m0;
        const float4 o1 = (x1 * inv_std) * m1;
        const float4 o2 = (x2 * inv_std) * m2;
        const float4 o3 = (x3 * inv_std) * m3;

        if (FC_OUT_BF16) {
            device bfloat * yp = (device bfloat *)Y + (ulong)row_idx * p.D + base_c;
            *(device bfloat4 *)(yp + 0)  = bfloat4(o0);
            *(device bfloat4 *)(yp + 4)  = bfloat4(o1);
            *(device bfloat4 *)(yp + 8)  = bfloat4(o2);
            *(device bfloat4 *)(yp + 12) = bfloat4(o3);
        } else {
            device half * yp = (device half *)Y + (ulong)row_idx * p.D + base_c;
            *(device half4 *)(yp + 0)  = half4(o0);
            *(device half4 *)(yp + 4)  = half4(o1);
            *(device half4 *)(yp + 8)  = half4(o2);
            *(device half4 *)(yp + 12) = half4(o3);
        }
    }
}

// ----------------------------------------------------------------------------
// 5.2 Single-Pass Warp QK RMSNorm (D=128) + 3D Interleaved RoPE + Split Prefix/Img Transpose
// - Input X: half[M, H * 128] (or bfloat when FC_IN_BF16)
// - Weight W: float[128]
// - PE: float2[T_total, 64] where float2 = (cos, sin) per pair j in 0..63
// - Outputs: OutPref[H, prefix_len, 128] (when FC_STORE_PREFIX && t < prefix_len)
//            OutImg [H, img_len, 128]
// - Dispatch: 4 warps/tg (128 threads), grid = (M, H / 4) -> ZERO barriers, ZERO smem!
// ----------------------------------------------------------------------------
kernel void qk_norm_rope_split_f16(
    device const void   * X_raw   [[buffer(0)]],
    device const float  * W       [[buffer(1)]],
    device const float2 * PE      [[buffer(2)]],
    device       half   * OutPref [[buffer(3)]],
    device       half   * OutImg  [[buffer(4)]],
    constant QkNormRopeParams & p [[buffer(5)]],
    uint2 tg_pos  [[threadgroup_position_in_grid]], // x = token m, y = head_group (4 heads)
    uint  sg_id   [[simdgroup_index_in_threadgroup]],
    uint  lane_id [[thread_index_in_simdgroup]]
) {
    const uint m = tg_pos.x;
    const uint h = tg_pos.y * 4 + sg_id;
    if (m >= p.M || h >= p.num_heads) return;

    const ulong in_off = (ulong)m * (p.num_heads * 128u) + (ulong)h * 128u + lane_id * 4u;
    float4 v;
    if (FC_IN_BF16) {
        v = float4(*(device const bfloat4 *)((device const bfloat *)X_raw + in_off));
    } else if (FC_IN_F32) {
        v = *(device const float4 *)((device const float *)X_raw + in_off);
    } else {
        v = float4(*(device const half4 *)((device const half *)X_raw + in_off));
    }

    const float ss = simd_sum(dot(v, v));
    const float inv_rms = rsqrt(ss / 128.0f + p.eps);
    const float4 w = *(device const float4 *)(W + lane_id * 4u);
    const float4 nv = (v * inv_rms) * w;

    device const float2 * pe_row = PE + (ulong)(p.pe_offset + m) * 64u;
    const float2 cs0 = pe_row[lane_id * 2u + 0u];
    const float2 cs1 = pe_row[lane_id * 2u + 1u];

    float4 rot;
    rot.x = nv.x * cs0.x - nv.y * cs0.y;
    rot.y = nv.x * cs0.y + nv.y * cs0.x;
    rot.z = nv.z * cs1.x - nv.w * cs1.y;
    rot.w = nv.z * cs1.y + nv.w * cs1.x;

    if (FC_STORE_PREFIX && m < p.prefix_len) {
        const ulong out_off = ((ulong)h * p.prefix_len + m) * 128u + lane_id * 4u;
        *(device half4 *)(OutPref + out_off) = half4(rot);
    } else {
        const uint img_len = FC_STORE_PREFIX ? (p.M - p.prefix_len) : p.M;
        const uint m_out   = FC_STORE_PREFIX ? (m - p.prefix_len) : m;
        const ulong out_off = ((ulong)h * img_len + m_out) * 128u + lane_id * 4u;
        *(device half4 *)(OutImg + out_off) = half4(rot);
    }
}

// ----------------------------------------------------------------------------
// 5.3 V Transpose + Optional Prefix Split: [M, H*128] -> [H, part_len, 128] FP16
// Dispatch: 128 threads/tg (4 heads x 32 lanes), grid = (M, H/4)
// ----------------------------------------------------------------------------
kernel void v_transpose_split_f16(
    device const void * V_raw   [[buffer(0)]],
    device       half * OutPref [[buffer(1)]],
    device       half * OutImg  [[buffer(2)]],
    constant VTransposeParams & p [[buffer(3)]],
    uint2 tg_pos  [[threadgroup_position_in_grid]],
    uint  sg_id   [[simdgroup_index_in_threadgroup]],
    uint  lane_id [[thread_index_in_simdgroup]]
) {
    const uint m = tg_pos.x;
    const uint h = tg_pos.y * 4 + sg_id;
    if (m >= p.M || h >= p.num_heads) return;

    const ulong in_off = (ulong)m * (p.num_heads * 128u) + (ulong)h * 128u + lane_id * 4u;
    half4 v;
    if (FC_IN_BF16) {
        v = half4(float4(*(device const bfloat4 *)((device const bfloat *)V_raw + in_off)));
    } else if (FC_IN_F32) {
        v = half4(*(device const float4 *)((device const float *)V_raw + in_off));
    } else {
        v = *(device const half4 *)((device const half *)V_raw + in_off);
    }

    if (FC_STORE_PREFIX && m < p.prefix_len) {
        const ulong out_off = ((ulong)h * p.prefix_len + m) * 128u + lane_id * 4u;
        *(device half4 *)(OutPref + out_off) = v;
    } else {
        const uint img_len  = FC_STORE_PREFIX ? (p.M - p.prefix_len) : p.M;
        const uint m_out    = FC_STORE_PREFIX ? (m - p.prefix_len) : m;
        const ulong out_off = ((ulong)h * img_len + m_out) * 128u + lane_id * 4u;
        *(device half4 *)(OutImg + out_off) = v;
    }
}

// ----------------------------------------------------------------------------
// 5.4 ZeroCenterRMSNorm for txt_in.text_norm: y = rms_norm(x, 1e-6) * (1 + weight)
// weight is F32 [D=4096], x is F32 [M_txt, D], y is F32 [M_txt, D].
// ----------------------------------------------------------------------------
kernel void zero_center_rms_norm_f32(
    device const float * X [[buffer(0)]],
    device const float * W [[buffer(1)]],
    device       float * Y [[buffer(2)]],
    constant ElementwiseParams & p [[buffer(3)]], // aux0 = M_txt, dim = D (4096), f0 = eps
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint sg_id   [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    if (row_idx >= p.aux0) return;

    device const float * xp = X + (ulong)row_idx * p.dim;
    const uint base_c = tid * 16;

    float4 x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
    float local_ss = 0.0f;
    if (base_c + 16 <= p.dim) {
        x0 = *(device const float4 *)(xp + base_c + 0);
        x1 = *(device const float4 *)(xp + base_c + 4);
        x2 = *(device const float4 *)(xp + base_c + 8);
        x3 = *(device const float4 *)(xp + base_c + 12);
        local_ss = dot(x0, x0) + dot(x1, x1) + dot(x2, x2) + dot(x3, x3);
    }

    threadgroup float sReduce[16];
    float sg_ss = simd_sum(local_ss);
    if (lane_id == 0) sReduce[sg_id] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float v = (lane_id < 8) ? sReduce[lane_id] : 0.0f;
        float s = simd_sum(v);
        if (lane_id == 0) sReduce[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = rsqrt(sReduce[0] / float(p.dim) + p.f0);
    if (base_c + 16 <= p.dim) {
        device float * yp = Y + (ulong)row_idx * p.dim + base_c;
        const float4 w0 = 1.0f + *(device const float4 *)(W + base_c + 0);
        const float4 w1 = 1.0f + *(device const float4 *)(W + base_c + 4);
        const float4 w2 = 1.0f + *(device const float4 *)(W + base_c + 8);
        const float4 w3 = 1.0f + *(device const float4 *)(W + base_c + 12);
        *(device float4 *)(yp + 0)  = (x0 * inv_rms) * w0;
        *(device float4 *)(yp + 4)  = (x1 * inv_rms) * w1;
        *(device float4 *)(yp + 8)  = (x2 * inv_rms) * w2;
        *(device float4 *)(yp + 12) = (x3 * inv_rms) * w3;
    }
}

// ----------------------------------------------------------------------------
// 5.5 NormOut + Modulate for final head: LayerNorm(X, 1e-6) * (1 + Scale[D])
// X: F32 [M_img, D], Scale: F32 [D], Y: F32 [M_img, D]
// ----------------------------------------------------------------------------
kernel void norm_out_mod_f32(
    device const float * X     [[buffer(0)]],
    device const float * Scale [[buffer(1)]],
    device       float * Y     [[buffer(2)]],
    constant ElementwiseParams & p [[buffer(3)]], // aux0 = M_img, dim = D, f0 = eps
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint sg_id   [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    if (row_idx >= p.aux0) return;
    device const float * xp = X + (ulong)row_idx * p.dim;
    const uint base_c = tid * 16;

    float4 x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
    float local_sum = 0.0f;
    if (base_c + 16 <= p.dim) {
        x0 = *(device const float4 *)(xp + base_c + 0);
        x1 = *(device const float4 *)(xp + base_c + 4);
        x2 = *(device const float4 *)(xp + base_c + 8);
        x3 = *(device const float4 *)(xp + base_c + 12);
        local_sum = (x0.x + x0.y + x0.z + x0.w)
                  + (x1.x + x1.y + x1.z + x1.w)
                  + (x2.x + x2.y + x2.z + x2.w)
                  + (x3.x + x3.y + x3.z + x3.w);
    }

    threadgroup float sReduce[16];
    float sg_sum = simd_sum(local_sum);
    if (lane_id == 0) sReduce[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float s = simd_sum((lane_id < 8) ? sReduce[lane_id] : 0.0f);
        if (lane_id == 0) sReduce[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sReduce[0] / float(p.dim);

    x0 -= mean; x1 -= mean; x2 -= mean; x3 -= mean;
    const float local_var = dot(x0, x0) + dot(x1, x1) + dot(x2, x2) + dot(x3, x3);
    float sg_var = simd_sum(local_var);
    if (lane_id == 0) sReduce[8 + sg_id] = sg_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float s = simd_sum((lane_id < 8) ? sReduce[8 + lane_id] : 0.0f);
        if (lane_id == 0) sReduce[8] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = rsqrt(sReduce[8] / float(p.dim) + p.f0);

    if (base_c + 16 <= p.dim) {
        device float * yp = Y + (ulong)row_idx * p.dim + base_c;
        const float4 s0 = 1.0f + *(device const float4 *)(Scale + base_c + 0);
        const float4 s1 = 1.0f + *(device const float4 *)(Scale + base_c + 4);
        const float4 s2 = 1.0f + *(device const float4 *)(Scale + base_c + 8);
        const float4 s3 = 1.0f + *(device const float4 *)(Scale + base_c + 12);
        *(device float4 *)(yp + 0)  = (x0 * inv_std) * s0;
        *(device float4 *)(yp + 4)  = (x1 * inv_std) * s1;
        *(device float4 *)(yp + 8)  = (x2 * inv_std) * s2;
        *(device float4 *)(yp + 12) = (x3 * inv_std) * s3;
    }
}

// ----------------------------------------------------------------------------
// 5.6 Unary / Activation / Patchify / Unpatchify / Euler Kernels
// ----------------------------------------------------------------------------
kernel void gelu_tanh_inplace_f32(
    device float * X [[buffer(0)]],
    constant ElementwiseParams & p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.n) {
        X[tid] = fast_gelu_tanh(X[tid]);
    }
}

kernel void silu_inplace_f32(
    device float * X [[buffer(0)]],
    constant ElementwiseParams & p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.n) {
        X[tid] = fast_silu(X[tid]);
    }
}

// ggml_ext_timestep_embedding: dim=256 (half=128), rows=2 ([t_img, 0.0])
kernel void timestep_embedding_f32(
    device const float * timesteps [[buffer(0)]], // [rows]
    device       float * out       [[buffer(1)]], // [rows, dim]
    constant ElementwiseParams & p [[buffer(2)]], // dim = 256, aux0 = rows, f0 = log(max_period)
    uint2 gid [[thread_position_in_grid]]         // x = j in 0..half-1, y = row
) {
    const uint half_dim = p.dim >> 1;
    if (gid.x >= half_dim || gid.y >= p.aux0) return;
    const float freq = exp(-p.f0 * float(gid.x) / float(half_dim));
    const float arg  = timesteps[gid.y] * freq;
    const ulong base = (ulong)gid.y * p.dim;
    out[base + gid.x]            = cos(arg);
    out[base + half_dim + gid.x] = sin(arg);
}

// patchify(pw=1, ph=1): X[C=64, T] -> Y[T, C=64] (out[t * 64 + c] = x[c * T + t])
kernel void patchify_1x1_f32(
    device const float * X [[buffer(0)]],
    device       float * Y [[buffer(1)]],
    constant ElementwiseParams & p [[buffer(2)]], // aux0 = T (H*W), dim = C (64)
    uint2 gid [[thread_position_in_grid]]         // x = c, y = t
) {
    if (gid.x >= p.dim || gid.y >= p.aux0) return;
    Y[(ulong)gid.y * p.dim + gid.x] = X[(ulong)gid.x * p.aux0 + gid.y];
}

// unpatchify(pw=1, ph=1): X[T, C=64] -> Y[C=64, T]
kernel void unpatchify_1x1_f32(
    device const float * X [[buffer(0)]],
    device       float * Y [[buffer(1)]],
    constant ElementwiseParams & p [[buffer(2)]], // aux0 = T (H*W), dim = C (64)
    uint2 gid [[thread_position_in_grid]]         // x = c, y = t
) {
    if (gid.x >= p.dim || gid.y >= p.aux0) return;
    Y[(ulong)gid.x * p.aux0 + gid.y] = X[(ulong)gid.y * p.dim + gid.x];
}

// Assemble `joint_f32[T_total, 4096]` in Step 1 from `txt_out[T_txt, 4096]` and projected image segments
// Or even simpler: for txt2img (prefix_len = T_txt), `joint[0..T_txt]` is `txt_out`, `joint[T_txt..]` is `img_in_out`!
// And for edit mode (arbitrary interleaved segments of text and ref_latents), Rust can just issue 1 tiny memcpy kernel per segment (3-5 segments total)!
kernel void copy_rows_f32(
    device const float * src [[buffer(0)]],
    device       float * dst [[buffer(1)]],
    constant ElementwiseParams & p [[buffer(2)]], // n = float count
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.n) {
        dst[tid] = src[tid];
    }
}

// Reorder modulation.1 output [2, 4 * D] -> [4, 2, D] (4 contiguous [2, D] chunks!)
kernel void split_mod_chunks_f32(
    device const float * src [[buffer(0)]], // [2, 4 * D]
    device       float * dst [[buffer(1)]], // [4, 2, D]
    constant ElementwiseParams & p [[buffer(2)]], // dim = D (4096)
    uint tid [[thread_position_in_grid]] // 0 .. 8 * D - 1
) {
    const uint total = 8u * p.dim;
    if (tid >= total) return;
    const uint chunk = tid / (2u * p.dim);
    const uint rem   = tid - chunk * (2u * p.dim);
    const uint row   = rem / p.dim;
    const uint col   = rem - row * p.dim;
    dst[tid] = src[(ulong)row * (4u * p.dim) + (ulong)chunk * p.dim + col];
}

// Euler step: x[i] += dt * model_out[i]
kernel void euler_step_f32(
    device       float * x         [[buffer(0)]],
    device const float * model_out [[buffer(1)]],
    constant ElementwiseParams & p [[buffer(2)]], // n = numel, f0 = dt
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.n) {
        x[tid] = fma(model_out[tid], p.f0, x[tid]);
    }
}

// Average pool 2x2 on spatial tokens [H, W, D=4096] -> [H/2, W/2, D=4096] (used for optional M5 Step-0 acceleration)
// Input X: float[prefix + H*W, D], Output Y: float[prefix + (H/2)*(W/2), D] (copies prefix as-is, pools image tokens 2x2)
kernel void spatial_pool2x2_f32(
    device const float * X [[buffer(0)]],
    device       float * Y [[buffer(1)]],
    constant ElementwiseParams & p [[buffer(2)]], // dim = D (4096), aux0 = H_in, aux1 = W_in
    uint2 gid [[thread_position_in_grid]]         // x = d, y = out_img_idx
) {
    const uint H_out = p.aux0 >> 1;
    const uint W_out = p.aux1 >> 1;
    const uint out_tokens = H_out * W_out;
    if (gid.x >= p.dim || gid.y >= out_tokens) return;

    const uint oy = gid.y / W_out;
    const uint ox = gid.y % W_out;
    const uint iy = oy * 2u;
    const uint ix = ox * 2u;
    const ulong stride = p.dim;

    const float v00 = X[((ulong)iy * p.aux1 + ix) * stride + gid.x];
    const float v01 = X[((ulong)iy * p.aux1 + ix + 1u) * stride + gid.x];
    const float v10 = X[((ulong)(iy + 1u) * p.aux1 + ix) * stride + gid.x];
    const float v11 = X[((ulong)(iy + 1u) * p.aux1 + ix + 1u) * stride + gid.x];
    Y[(ulong)gid.y * stride + gid.x] = 0.25f * ((v00 + v01) + (v10 + v11));
}

// Bilinear upsample 2x2 delta addition: X_full[i] += (Y_coarse_out - Y_coarse_in)_bilinear(oy, ox)
kernel void spatial_unpool2x2_add_delta_f32(
    device const float * CoarseIn  [[buffer(0)]],
    device const float * CoarseOut [[buffer(1)]],
    device       float * FullOut   [[buffer(2)]],
    constant ElementwiseParams & p [[buffer(3)]], // dim = D (4096), aux0 = H_full, aux1 = W_full
    uint2 gid [[thread_position_in_grid]]         // x = d, y = full_img_idx
) {
    const uint H_f = p.aux0;
    const uint W_f = p.aux1;
    if (gid.x >= p.dim || gid.y >= H_f * W_f) return;

    const uint fy = gid.y / W_f;
    const uint fx = gid.y % W_f;
    const uint H_c = H_f >> 1;
    const uint W_c = W_f >> 1;

    // Align centers: full pixel (fy, fx) maps to coarse coord ((fy + 0.5)*0.5 - 0.5)
    const float cy_f = clamp((float(fy) + 0.5f) * 0.5f - 0.5f, 0.0f, float(H_c - 1u));
    const float cx_f = clamp((float(fx) + 0.5f) * 0.5f - 0.5f, 0.0f, float(W_c - 1u));
    const uint y0 = uint(floor(cy_f));
    const uint x0 = uint(floor(cx_f));
    const uint y1 = min(y0 + 1u, H_c - 1u);
    const uint x1 = min(x0 + 1u, W_c - 1u);
    const float wy = cy_f - float(y0);
    const float wx = cx_f - float(x0);

    const ulong stride = p.dim;
    auto delta = [&](uint yy, uint xx) -> float {
        const ulong idx = ((ulong)yy * W_c + xx) * stride + gid.x;
        return CoarseOut[idx] - CoarseIn[idx];
    };

    const float d00 = delta(y0, x0);
    const float d01 = delta(y0, x1);
    const float d10 = delta(y1, x0);
    const float d11 = delta(y1, x1);
    const float d = mix(mix(d00, d01, wx), mix(d10, d11, wx), wy);
    FullOut[(ulong)gid.y * stride + gid.x] += d;
}
