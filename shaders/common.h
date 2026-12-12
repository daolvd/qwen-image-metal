#pragma once
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// GGUF Quantization Block Layouts (bit-exact match with ggml-common.h)
// ============================================================================

#define QK_K 256
#define K_SCALE_SIZE 12

// 144 bytes per 256 elements (16-byte aligned in GGUF!)
struct block_q4_K {
    half2   dm;                   // d = dm.x, dmin = dm.y (bytes 0..3)
    uint8_t scales[K_SCALE_SIZE]; // 6-bit packed scales & mins (bytes 4..15)
    uint8_t qs[QK_K / 2];         // 128 bytes of packed 4-bit quants (bytes 16..143)
};

// 210 bytes per 256 elements (2-byte aligned!)
struct block_q6_K {
    uint8_t ql[QK_K / 2];         // 128 bytes lower 4 bits (bytes 0..127)
    uint8_t qh[QK_K / 4];         //  64 bytes upper 2 bits (bytes 128..191)
    int8_t  scales[QK_K / 16];    //  16 bytes signed 8-bit scales (bytes 192..207)
    half    d;                    //   2 bytes superblock scale (bytes 208..209)
};

// ============================================================================
// Function Constants (compile-time kernel specialization)
// ============================================================================

constant bool FC_HAS_LORA      [[function_constant(0)]];
constant bool FC_GATED_RES     [[function_constant(1)]];
constant bool FC_IS_Q6K        [[function_constant(2)]];
constant bool FC_OUT_F16       [[function_constant(3)]];
constant bool FC_OUT_BF16      [[function_constant(4)]];
constant bool FC_IN_BF16       [[function_constant(5)]];
constant bool FC_IN_F32        [[function_constant(6)]];
constant bool FC_CAUSAL        [[function_constant(7)]];
constant bool FC_HAS_PREFIX    [[function_constant(8)]];
constant bool FC_FUSED_GATE_UP [[function_constant(9)]];
constant bool FC_STORE_PREFIX  [[function_constant(10)]];
constant bool FC_SKIP_PV       [[function_constant(11)]];
constant bool FC_EPILOGUE_SILU [[function_constant(12)]];
constant bool FC_EPILOGUE_MUL  [[function_constant(13)]];
constant bool FC_SWIZZLE_M     [[function_constant(14)]];

// ============================================================================
// Parameter Structs (passed via setBytes, must match #[repr(C)] in Rust)
// ============================================================================

// C[M, N] = X[M, K] @ W[N, K]^T  (+ optional LoRA T[M, R] @ B[N, R]^T)
// Note: row-major conventions throughout our pure Rust+Metal engine:
//   X: [M, K] (M = tokens, K = in_features)
//   W: [N, K] (N = out_features, K = in_features, quantized along K)
//   Y: [M, N] (M = tokens, N = out_features)
//   LoraT: [M, R] (FP16, R = 64)
//   LoraB: [N, R] (FP16, R = 64, row-major so each output col n has contiguous R=64)
struct GemmParams {
    uint32_t M;            // number of tokens
    uint32_t N;            // output features
    uint32_t K;            // input features (multiple of 256 for Q4_K/Q6_K)
    uint32_t R;            // LoRA rank (64 when FC_HAS_LORA)
    uint32_t prefix_len;   // tokens < prefix_len use mod_row 1, >= prefix_len use mod_row 0
    uint32_t stride_x;     // row stride of X in elements (>= K)
    uint32_t stride_y;     // row stride of Y in elements (>= N)
    float    lora_scale;   // scalar LoRA multiplier (typically 1.0)
    float    act_scale;    // input/output scale multiplier (1.0 normally)
    uint32_t out_col_off;  // column offset into Y (for split writes if needed)
    uint32_t stride_lt;    // row stride of LoraT in elements (>= R; e.g. 192 for batched QKV)
    uint32_t lt_col_off;   // starting column offset in LoraT (e.g. 0, 64, 128)
};

// Fused Gate + Up + LoRA + SwiGLU:
//   gate = X @ W_gate^T (+ T_gate @ B_gate^T)
//   up   = X @ W_up^T   (+ T_up   @ B_up^T)
//   Y    = silu(gate) * up * out_scale
struct SwigluGemmParams {
    uint32_t M;
    uint32_t N;            // intermediate_size = 12288
    uint32_t K;            // hidden_size = 4096
    uint32_t R;            // LoRA rank = 64
    float    lora_scale_gate;
    float    lora_scale_up;
    float    out_scale;    // optional power-of-2 downscale before FP16 store (e.g. 1.0)
    uint32_t stride_lt_g;  // row stride of LoraTG (>= R)
    uint32_t lt_col_off_g; // column offset in LoraTG
    uint32_t stride_lt_u;  // row stride of LoraTU (>= R)
    uint32_t lt_col_off_u; // column offset in LoraTU
    uint32_t _pad;
};

// FlashAttention D=128 (layout: Q=[H, q_stride_tokens, D], K/V=[H, kv_stride_tokens, D], O=[Q_total, H*D])
struct FlashAttnParams {
    uint32_t Q_len;
    uint32_t KV_len;           // total KV tokens (prefix_len + img_kv_len)
    uint32_t prefix_len;       // tokens in K_pref/V_pref when FC_HAS_PREFIX
    uint32_t num_heads;        // 32
    uint32_t q_offset;         // global position of query 0 (for causal mask: kv_idx > q_offset + q_idx)
    uint32_t q_row_offset;     // starting token offset inside Q_all and O buffers
    uint32_t q_stride_tokens;  // token stride between heads in Q_all (>= Q_len)
    uint32_t kv_stride_tokens; // token stride between heads in K_img/V_img (>= img_kv_len)
    float    scale;            // 1.0 / sqrt(128.0)
    float    skip_threshold;   // e.g. 12.0f for lossless P@V skip (skip if tile_max < m_i - threshold)
};

struct LayerNormModParams {
    uint32_t M;            // number of tokens
    uint32_t D;            // hidden_size = 4096
    uint32_t prefix_len;   // tokens < prefix_len use mod_row 1, >= prefix_len use mod_row 0
    float    eps;          // 1e-6f
};

struct QkNormRopeParams {
    uint32_t M;            // number of tokens processed
    uint32_t num_heads;    // 32
    uint32_t head_dim;     // 128
    uint32_t prefix_len;   // when FC_STORE_PREFIX: t < prefix_len -> prefix_k, t >= prefix_len -> img_k
    uint32_t pe_offset;    // starting token offset into PE buffer
    float    eps;          // 1e-6f
};

struct VTransposeParams {
    uint32_t M;            // number of tokens
    uint32_t num_heads;    // 32
    uint32_t head_dim;     // 128
    uint32_t prefix_len;   // when FC_STORE_PREFIX: t < prefix_len -> prefix_v, t >= prefix_len -> img_v
};

struct ElementwiseParams {
    uint32_t n;
    uint32_t dim;
    uint32_t aux0;
    uint32_t aux1;
    float    f0;
    float    f1;
};

// ============================================================================
// Fast Helpers
// ============================================================================

inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float fast_gelu_tanh(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float GELU_COEF_A    = 0.044715f;
    return 0.5f * x * (1.0f + precise::tanh(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x)));
}

// 2D swizzle helper for SLC-friendly GEMM tile scheduling:
// - Default (`FC_SWIZZLE_M = false`): groups GROUP_N=8 N-tiles along M-strips (best when W is large or K<=4096).
// - `FC_SWIZZLE_M = true`: groups GROUP_M=8 M-tiles along N-strips (best when X >> W, e.g. K=12288, N=4096).
inline uint2 swizzle_tile_2d(uint2 tg_pos, uint2 grid_dims) {
    uint linear = tg_pos.y * grid_dims.x + tg_pos.x;
    if (FC_SWIZZLE_M) {
        constexpr uint GROUP_M = 8;
        uint group_size = GROUP_M * grid_dims.y;
        uint group_id   = linear / group_size;
        uint first_m    = group_id * GROUP_M;
        uint group_m    = min(grid_dims.x - first_m, GROUP_M);
        uint in_group   = linear - group_id * group_size;
        uint tile_m     = first_m + (in_group % group_m);
        uint tile_n     = in_group / group_m;
        return uint2(tile_m, tile_n);
    } else {
        constexpr uint GROUP_N = 8;
        uint group_size = GROUP_N * grid_dims.x;
        uint group_id   = linear / group_size;
        uint first_n    = group_id * GROUP_N;
        uint group_n    = min(grid_dims.y - first_n, GROUP_N);
        uint in_group   = linear - group_id * group_size;
        uint tile_n     = first_n + (in_group % group_n);
        uint tile_m     = in_group / group_n;
        return uint2(tile_m, tile_n);
    }
}
