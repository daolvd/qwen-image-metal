#![allow(dead_code)]

use crate::metal::{ComputePipeline, FunctionConstants, MetalLibrary};
use anyhow::Result;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GemmParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub r: u32,
    pub prefix_len: u32,
    pub stride_x: u32,
    pub stride_y: u32,
    pub lora_scale: f32,
    pub act_scale: f32,
    pub out_col_off: u32,
    pub stride_lt: u32,
    pub lt_col_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SwigluGemmParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub r: u32,
    pub lora_scale_gate: f32,
    pub lora_scale_up: f32,
    pub out_scale: f32,
    pub stride_lt_g: u32,
    pub lt_col_off_g: u32,
    pub stride_lt_u: u32,
    pub lt_col_off_u: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FlashAttnParams {
    pub q_len: u32,
    pub kv_len: u32,
    pub prefix_len: u32,
    pub num_heads: u32,
    pub q_offset: u32,
    pub q_row_offset: u32,
    pub q_stride_tokens: u32,
    pub kv_stride_tokens: u32,
    pub scale: f32,
    pub skip_threshold: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LayerNormModParams {
    pub m: u32,
    pub d: u32,
    pub prefix_len: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QkNormRopeParams {
    pub m: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub prefix_len: u32,
    pub pe_offset: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VTransposeParams {
    pub m: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub prefix_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ElementwiseParams {
    pub n: u32,
    pub dim: u32,
    pub aux0: u32,
    pub aux1: u32,
    pub f0: f32,
    pub f1: f32,
}

pub fn default_fc() -> Result<FunctionConstants> {
    let mut fc = FunctionConstants::new()?;
    for i in 0..15 {
        fc.set_bool(i, false);
    }
    Ok(fc)
}

#[allow(clippy::too_many_arguments)]
pub fn make_gemm_pipe(
    lib: &MetalLibrary,
    name: &str,
    is_q6k: bool,
    has_lora: bool,
    gated_res: bool,
    out_f16: bool,
    out_bf16: bool,
    epilogue_silu: bool,
    epilogue_mul: bool,
    swizzle_m: bool,
) -> Result<ComputePipeline> {
    let mut fc = default_fc()?;
    fc.set_bool(0, has_lora)
        .set_bool(1, gated_res)
        .set_bool(2, is_q6k)
        .set_bool(3, out_f16)
        .set_bool(4, out_bf16)
        .set_bool(12, epilogue_silu)
        .set_bool(13, epilogue_mul)
        .set_bool(14, swizzle_m);
    lib.pipeline_with_constants(name, Some(&fc))
}

pub fn make_swiglu_pipe(
    lib: &MetalLibrary,
    name: &str,
    has_lora: bool,
    fused_gate_up: bool,
    out_f16: bool,
    out_bf16: bool,
) -> Result<ComputePipeline> {
    let mut fc = default_fc()?;
    fc.set_bool(0, has_lora)
        .set_bool(3, out_f16)
        .set_bool(4, out_bf16)
        .set_bool(9, fused_gate_up);
    lib.pipeline_with_constants(name, Some(&fc))
}

pub fn make_fa_pipe(
    lib: &MetalLibrary,
    name: &str,
    causal: bool,
    has_prefix: bool,
    out_f16: bool,
    skip_pv: bool,
) -> Result<ComputePipeline> {
    let mut fc = default_fc()?;
    fc.set_bool(3, out_f16)
        .set_bool(7, causal)
        .set_bool(8, has_prefix)
        .set_bool(11, skip_pv);
    lib.pipeline_with_constants(name, Some(&fc))
}
