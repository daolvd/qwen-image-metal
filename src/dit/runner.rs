use crate::{
    dit::{
        loader::{BlockWeights, QwenConfig, QwenWeights, Window, WeightSlice},
        lora::{BlockLoraOffsets, QwenLora},
        params::{
            ElementwiseParams, FlashAttnParams, GemmParams, LayerNormModParams, QkNormRopeParams,
            SwigluGemmParams, VTransposeParams, make_fa_pipe, make_gemm_pipe, make_swiglu_pipe,
        },
        rope::{QwenImage21Layout, Segment, build_cos_sin_pe},
        sampler::{PhiloxRng, sample_er_sde, sigmas_for_preset},
    },
    ffi::{F32, Tensor},
    metal::{
        CommandBuffer, CommandQueue, ComputeEncoder, ComputePipeline, MetalBuffer, MetalDevice, MetalLibrary,
        MtlSize, QWEN_DIT_METALLIB,
    },
    pipeline::{Job, Preset},
};
use anyhow::{Context, Result, ensure};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::{path::Path, time::Instant};

struct Kernels {
    gemm_q4k_f16: ComputePipeline,
    gemm_q6k_f16: ComputePipeline,
    gemm_q4k_lora_f16: ComputePipeline,
    gemm_q6k_lora_f16: ComputePipeline,
    gemm_q4k_gated_res: ComputePipeline,
    gemm_q6k_gated_res: ComputePipeline,
    gemm_q4k_lora_gated_res: ComputePipeline,
    gemm_q6k_lora_gated_res: ComputePipeline,
    gemm_q4k_swizm_gated_res: ComputePipeline,
    gemm_q4k_lora_swizm_gated_res: ComputePipeline,
    swiglu_k64_f16: ComputePipeline,
    swiglu_k64_lora_f16: ComputePipeline,
    swiglu_k64_fused_f16: ComputePipeline,
    swiglu_k64_fused_lora_f16: ComputePipeline,
    gemm_dense_f16: ComputePipeline,
    gemm_f32_bf16w: ComputePipeline,
    gemv_f32_bf16w: ComputePipeline,
    gemm_dense_bf16: ComputePipeline,
    fa_bidir_single: ComputePipeline,
    fa_causal_single: ComputePipeline,
    fa_bidir_prefix: ComputePipeline,
    fa_bidir_prefix_skip: ComputePipeline,
    layernorm_mod_f16: ComputePipeline,
    qk_norm_rope_split_f16: ComputePipeline,
    qk_norm_rope_img_f16: ComputePipeline,
    v_transpose_split_f16: ComputePipeline,
    v_transpose_img_f16: ComputePipeline,
    zero_center_rms_norm_f32: ComputePipeline,
    norm_out_mod_f32: ComputePipeline,
    gelu_tanh_inplace_f32: ComputePipeline,
    silu_inplace_f32: ComputePipeline,
    timestep_embedding_f32: ComputePipeline,
    patchify_1x1_f32: ComputePipeline,
    unpatchify_1x1_f32: ComputePipeline,
    copy_rows_f32: ComputePipeline,
    split_mod_chunks_f32: ComputePipeline,
    spatial_pool2x2_f32: ComputePipeline,
    spatial_unpool2x2_add_delta_f32: ComputePipeline,
}

impl Kernels {
    fn compile(lib: &MetalLibrary) -> Result<Self> {
        let mut fc_pref = crate::dit::params::default_fc()?;
        fc_pref.set_bool(10, true); // FC_STORE_PREFIX
        let fc_zero = crate::dit::params::default_fc()?;

        Ok(Self {
            gemm_q4k_f16: make_gemm_pipe(
                lib, "gemm_mpp_64x64_k128_4sg", false, false, false, true, false, false, false, false,
            )?,
            gemm_q6k_f16: make_gemm_pipe(
                lib, "gemm_mpp_64x64_k128_4sg", true, false, false, true, false, false, false, false,
            )?,
            gemm_q4k_lora_f16: make_gemm_pipe(
                lib, "gemm_mpp_64x64_k128_4sg", false, true, false, true, false, false, false, false,
            )?,
            gemm_q6k_lora_f16: make_gemm_pipe(
                lib, "gemm_mpp_64x64_k128_4sg", true, true, false, true, false, false, false, false,
            )?,
            gemm_q4k_gated_res: make_gemm_pipe(
                lib, "gemm_mpp_64x64_k128_4sg", false, false, true, false, false, false, false, false,
            )?,
            gemm_q6k_gated_res: make_gemm_pipe(
                lib, "gemm_mpp_64x64_k128_4sg", true, false, true, false, false, false, false, false,
            )?,
            gemm_q4k_lora_gated_res: make_gemm_pipe(
                lib, "gemm_mpp_64x64_k128_4sg", false, true, true, false, false, false, false, false,
            )?,
            gemm_q6k_lora_gated_res: make_gemm_pipe(
                lib, "gemm_mpp_64x64_k128_4sg", true, true, true, false, false, false, false, false,
            )?,
            gemm_q4k_swizm_gated_res: make_gemm_pipe(
                lib, "gemm_mpp_64x64_k128_4sg", false, false, true, false, false, false, false, true,
            )?,
            gemm_q4k_lora_swizm_gated_res: make_gemm_pipe(
                lib, "gemm_mpp_64x64_k128_4sg", false, true, true, false, false, false, false, true,
            )?,
            swiglu_k64_f16: make_swiglu_pipe(
                lib, "gemm_swiglu_mpp_64x64_k64_4sg", false, false, true, false,
            )?,
            swiglu_k64_lora_f16: make_swiglu_pipe(
                lib, "gemm_swiglu_mpp_64x64_k64_4sg", true, false, true, false,
            )?,
            swiglu_k64_fused_f16: make_swiglu_pipe(
                lib, "gemm_swiglu_mpp_64x64_k64_4sg", false, true, true, false,
            )?,
            swiglu_k64_fused_lora_f16: make_swiglu_pipe(
                lib, "gemm_swiglu_mpp_64x64_k64_4sg", true, true, true, false,
            )?,
            gemm_dense_f16: lib.pipeline("gemm_dense_f16_64x64_k64_4sg")?,
            gemm_f32_bf16w: lib.pipeline("gemm_f32_bf16w")?,
            gemv_f32_bf16w: lib.pipeline("gemv_f32_bf16w")?,
            gemm_dense_bf16: lib.pipeline("gemm_dense_bf16_64x64_k64_4sg")?,
            fa_bidir_single: make_fa_pipe(
                lib, "qwen_flash_attn_128_mpp_32x64", false, false, true, false,
            )?,
            fa_causal_single: make_fa_pipe(
                lib, "qwen_flash_attn_128_mpp_32x64", true, false, true, false,
            )?,
            fa_bidir_prefix: make_fa_pipe(
                lib, "qwen_flash_attn_128_mpp_32x64", false, true, true, false,
            )?,
            fa_bidir_prefix_skip: make_fa_pipe(
                lib, "qwen_flash_attn_128_mpp_32x64", false, true, true, true,
            )?,
            layernorm_mod_f16: lib.pipeline_with_constants("layernorm_mod_f16", Some(&fc_zero))?,
            qk_norm_rope_split_f16: lib
                .pipeline_with_constants("qk_norm_rope_split_f16", Some(&fc_pref))?,
            qk_norm_rope_img_f16: lib
                .pipeline_with_constants("qk_norm_rope_split_f16", Some(&fc_zero))?,
            v_transpose_split_f16: lib
                .pipeline_with_constants("v_transpose_split_f16", Some(&fc_pref))?,
            v_transpose_img_f16: lib
                .pipeline_with_constants("v_transpose_split_f16", Some(&fc_zero))?,
            zero_center_rms_norm_f32: lib.pipeline("zero_center_rms_norm_f32")?,
            norm_out_mod_f32: lib.pipeline("norm_out_mod_f32")?,
            gelu_tanh_inplace_f32: lib.pipeline("gelu_tanh_inplace_f32")?,
            silu_inplace_f32: lib.pipeline("silu_inplace_f32")?,
            timestep_embedding_f32: lib.pipeline("timestep_embedding_f32")?,
            patchify_1x1_f32: lib.pipeline("patchify_1x1_f32")?,
            unpatchify_1x1_f32: lib.pipeline("unpatchify_1x1_f32")?,
            copy_rows_f32: lib.pipeline("copy_rows_f32")?,
            split_mod_chunks_f32: lib.pipeline("split_mod_chunks_f32")?,
            spatial_pool2x2_f32: lib.pipeline("spatial_pool2x2_f32")?,
            spatial_unpool2x2_add_delta_f32: lib.pipeline("spatial_unpool2x2_add_delta_f32")?,
        })
    }
}

pub struct PrefixKvCache {
    pub prefix_len: usize,
    pub k_pref: Vec<MetalBuffer>,
    pub v_pref: Vec<MetalBuffer>,
    pub populated: bool,
}

impl PrefixKvCache {
    fn new(dev: &MetalDevice, config: &QwenConfig, prefix_len: usize) -> Result<Self> {
        let bytes = config.num_heads * prefix_len * config.head_dim * 2;
        let mut k_pref = Vec::with_capacity(config.num_layers);
        let mut v_pref = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            k_pref.push(dev.alloc_private(bytes)?);
            v_pref.push(dev.alloc_private(bytes)?);
        }
        Ok(Self {
            prefix_len,
            k_pref,
            v_pref,
            populated: false,
        })
    }
}

struct ScratchPool {
    x_buf: MetalBuffer,
    h_buf: MetalBuffer,
    tmp_qkv: MetalBuffer,
    q_buf: MetalBuffer,
    k_img: MetalBuffer,
    v_img: MetalBuffer,
    lora_t: MetalBuffer,
    time_in: MetalBuffer,
    time_2x256: MetalBuffer,
    time_2x4096: MetalBuffer,
    time_post: MetalBuffer,
    mod_raw: MetalBuffer,
    mod_chunks: MetalBuffer,
    scale_out: MetalBuffer,
    norm_out: MetalBuffer,
    patch_tmp: MetalBuffer,
    x_coarse: Option<MetalBuffer>,
}

impl ScratchPool {
    fn new(
        dev: &MetalDevice,
        config: &QwenConfig,
        max_tokens: usize,
        img_tokens: usize,
        rank: usize,
        with_coarse: bool,
    ) -> Result<Self> {
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let r_max = rank.max(64);
        let mlp_elems = max_tokens * inter;
        let qkv_elems = 3 * max_tokens * h;
        let shared_mid_bytes = mlp_elems.max(qkv_elems) * 2;
        let f16_tok_bytes = max_tokens * h * 2;
        let f32_tok_bytes = max_tokens * h * 4;
        let img_kv_bytes = img_tokens * h * 2;

        Ok(Self {
            x_buf: if std::env::var_os("QWEN_DEBUG_DUMP").is_some() || std::env::var_os("QWEN_DEBUG_BLOCKDELTA").is_some() { dev.alloc_shared(f32_tok_bytes)? } else { dev.alloc_private(f32_tok_bytes)? },
            h_buf: if std::env::var_os("QWEN_DEBUG_DUMP").is_some() { dev.alloc_shared(f16_tok_bytes)? } else { dev.alloc_private(f16_tok_bytes)? },
            tmp_qkv: if std::env::var_os("QWEN_DEBUG_DUMP").is_some() { dev.alloc_shared(shared_mid_bytes)? } else { dev.alloc_private(shared_mid_bytes)? },
            q_buf: dev.alloc_private(f16_tok_bytes)?,
            k_img: dev.alloc_private(img_kv_bytes)?,
            v_img: dev.alloc_private(img_kv_bytes)?,
            lora_t: dev.alloc_private(max_tokens * 3 * r_max * 2)?,
            time_in: dev.alloc_shared(8)?,
            time_2x256: dev.alloc_private(2 * 256 * 4)?,
            time_2x4096: dev.alloc_private(2 * h * 4)?,
            time_post: dev.alloc_private(2 * h * 4)?,
            mod_raw: dev.alloc_private(2 * 4 * h * 4)?,
            mod_chunks: if std::env::var_os("QWEN_DEBUG_DUMP").is_some() { dev.alloc_shared(4 * 2 * h * 4)? } else { dev.alloc_private(4 * 2 * h * 4)? },
            scale_out: if std::env::var_os("QWEN_DEBUG_DUMP").is_some() { dev.alloc_shared(h * 4)? } else { dev.alloc_private(h * 4)? },
            norm_out: dev.alloc_private(f32_tok_bytes)?,
            patch_tmp: dev.alloc_private(max_tokens * config.in_channels * 4)?,
            x_coarse: if with_coarse {
                Some(dev.alloc_private(f32_tok_bytes)?)
            } else {
                None
            },
        })
    }
}

pub struct BranchBuffers {
    pub text_len: usize,
    pub layout: QwenImage21Layout,
    pub coarse_segments: Vec<Segment>,
    pub pe_buf: MetalBuffer,
    pub pe_coarse_buf: Option<MetalBuffer>,
    pub txt_cross_buf: Option<MetalBuffer>,
    pub ref_latents_buf: Vec<MetalBuffer>,
    pub prefix_kv: PrefixKvCache,
}

impl BranchBuffers {
    fn build(
        dev: &MetalDevice,
        config: &QwenConfig,
        crossattn: &Tensor,
        token_types: &Tensor,
        references: &[&Tensor],
        lat_h: usize,
        lat_w: usize,
        with_coarse_pe: bool,
    ) -> Result<Self> {
        ensure!(crossattn.kind == F32, "expected F32 crossattn tensor");
        ensure!(
            crossattn.shape.len() >= 2 && crossattn.shape[0] == config.context_dim as i64
        );
        let text_len = usize::try_from(crossattn.shape[1])?;
        let slots: Vec<i32> = if token_types.data.is_empty() {
            Vec::new()
        } else {
            ensure!(token_types.data.len() == text_len * 4);
            token_types
                .data
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };

        let mut shapes = Vec::with_capacity(references.len() + 1);
        for r in references {
            ensure!(r.shape.len() >= 3 && r.shape[2] == config.in_channels as i64);
            shapes.push((usize::try_from(r.shape[1])?, usize::try_from(r.shape[0])?));
        }
        shapes.push((lat_h, lat_w));

        let layout = QwenImage21Layout::build(text_len, &slots, &shapes)?;
        let pe = build_cos_sin_pe(&layout.positions, 10000.0, [16, 56, 56]);
        let pe_buf = dev.buffer_with_slice(&pe)?;

        let mut coarse_segments = Vec::new();
        let pe_coarse_buf =
            if with_coarse_pe && lat_h >= 4 && lat_w >= 4 && lat_h.is_multiple_of(2) && lat_w.is_multiple_of(2) {
                let mut coarse_pos = layout.positions[..layout.prefix_length].to_vec();
                let ch = lat_h / 2;
                let cw = lat_w / 2;
                let start_pos = layout
                    .positions
                    .get(layout.prefix_length)
                    .map_or(0.0, |p| p[0]);
                for hh in 0..ch {
                    for ww in 0..cw {
                        let fy = (hh as f32 * 2.0 + 0.5) - (lat_h - lat_h / 2) as f32;
                        let fx = (ww as f32 * 2.0 + 0.5) - (lat_w - lat_w / 2) as f32;
                        coarse_pos.push([start_pos, fy, fx]);
                    }
                }
                for seg in &layout.segments {
                    if seg.end <= layout.prefix_length {
                        coarse_segments.push(*seg);
                    } else {
                        coarse_segments.push(Segment {
                            start: seg.start,
                            end: seg.start + ch * cw,
                            context_start: seg.context_start,
                            image_index: seg.image_index,
                        });
                    }
                }
                let pe_c = build_cos_sin_pe(&coarse_pos, 10000.0, [16, 56, 56]);
                Some(dev.buffer_with_slice(&pe_c)?)
            } else {
                None
            };

        let txt_cross_buf = Some(dev.buffer_with_bytes(&crossattn.data)?);
        let mut ref_latents_buf = Vec::with_capacity(references.len());
        for r in references {
            ref_latents_buf.push(dev.buffer_with_bytes(&r.data)?);
        }
        let prefix_kv = PrefixKvCache::new(dev, config, layout.prefix_length)?;

        Ok(Self {
            text_len,
            layout,
            coarse_segments,
            pe_buf,
            pe_coarse_buf,
            txt_cross_buf,
            ref_latents_buf,
            prefix_kv,
        })
    }
}

/// Previous step's block-residual snapshots for the `QWEN_DEBUG_BLOCKDELTA` diagnostic.
static BLOCKDELTA_PREV: std::sync::Mutex<Option<(Vec<f32>, Vec<f32>)>> = std::sync::Mutex::new(None);

pub struct QwenDitEngine {
    dev: MetalDevice,
    queue: CommandQueue,
    kernels: Kernels,
    weights: QwenWeights,
    lora: Option<QwenLora>,
    skip_pv_threshold: Option<f32>,
    fast45_mid_pool_blocks: Option<(usize, usize)>,
    /// Blocks per streamed weight group; equal to the layer count when all weights stay resident.
    group_blocks: usize,
    /// Per-block windows kept for the whole run when streaming is off.
    resident_blocks: Vec<Window>,
}

impl QwenDitEngine {
    pub fn load(dit_path: &Path, lora_path: Option<&Path>) -> Result<Self> {
        let dev = MetalDevice::system_default()?;
        let queue = dev.new_command_queue()?;
        let lib = dev.new_library_from_bytes(QWEN_DIT_METALLIB)?;
        let kernels = Kernels::compile(&lib)?;
        let weights = QwenWeights::load(&dev, dit_path)?;
        let lora = if let Some(lp) = lora_path {
            Some(QwenLora::load(&dev, lp, &weights.config)?)
        } else {
            None
        };

        let skip_pv_threshold = match std::env::var("QWEN_DIT_SKIP_PV").ok().as_deref() {
            Some("0" | "off" | "false") => None,
            Some(val) => Some(val.parse::<f32>().unwrap_or(11.0)),
            None => Some(11.0),
        };

        let fast45_mid_pool_blocks = match std::env::var("QWEN_DIT_FAST45").ok().as_deref() {
            Some("1" | "on" | "true") => Some((8, 22)),
            Some(spec) if spec.contains("..") => {
                let parts: Vec<&str> = spec.split("..").collect();
                if let (Ok(a), Ok(b)) = (parts[0].parse::<usize>(), parts[1].parse::<usize>()) {
                    Some((a, b))
                } else {
                    None
                }
            }
            _ => None,
        };

        let layers = weights.config.num_layers;
        let average_block = weights
            .block_ranges
            .iter()
            .map(|(lo, hi)| hi - lo)
            .sum::<usize>()
            / layers.max(1);
        let group_blocks = match (
            std::env::var("QWEN_DIT_GROUP").ok().and_then(|v| v.parse::<usize>().ok()),
            std::env::var("QWEN_DIT_STREAM_GIB").ok().and_then(|v| v.parse::<f64>().ok()),
        ) {
            (Some(group), _) => group.clamp(1, layers),
            // Two groups are alive at once: the one executing and the one being encoded.
            (None, Some(gib)) => {
                (((gib * (1u64 << 30) as f64) / (2.0 * average_block as f64)) as usize)
                    .clamp(1, layers)
            }
            // Streaming costs no measurable time and keeps far less memory, so it is the default.
            _ => 2.min(layers),
        };
        let resident_blocks = if group_blocks < layers {
            Vec::new()
        } else {
            (0..layers)
                .map(|layer| weights.block_window(&dev, layer))
                .collect::<Result<Vec<_>>>()?
        };
        if group_blocks < layers {
            eprintln!(
                "[METAL-DIT] streaming weights: {group_blocks} blocks per group (~{:.2} GiB per group)",
                (group_blocks * average_block) as f64 / (1u64 << 30) as f64
            );
        }

        Ok(Self {
            dev,
            queue,
            kernels,
            weights,
            lora,
            skip_pv_threshold,
            fast45_mid_pool_blocks,
            group_blocks,
            resident_blocks,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_bf16_linear(
        &self,
        enc: &ComputeEncoder<'_>,
        x_buf: &MetalBuffer,
        x_off: usize,
        w_slice: WeightSlice,
        y_buf: &MetalBuffer,
        y_off: usize,
        m: usize,
    ) {
        let wins: &[Window] = &[];
        let p = GemmParams {
            m: m as u32,
            n: w_slice.n as u32,
            k: w_slice.k as u32,
            r: 0,
            prefix_len: 0,
            stride_x: w_slice.k as u32,
            stride_y: w_slice.n as u32,
            lora_scale: 1.0,
            act_scale: 1.0,
            out_col_off: 0,
            stride_lt: 0,
            lt_col_off: 0,
        };
        if m <= 16 && w_slice.k >= 128 {
            enc.set_pipeline(&self.kernels.gemv_f32_bf16w);
            enc.set_buffer(0, x_buf, x_off);
            { let (wb, wo) = self.weights.locate(wins, w_slice.offset); enc.set_buffer(1, wb, wo); }
            enc.set_buffer(2, y_buf, y_off);
            enc.set_bytes(3, &p);
            enc.dispatch_threadgroups(MtlSize::d2(w_slice.n.div_ceil(4), m), MtlSize::d1(128));
        } else if w_slice.k.is_multiple_of(64) && w_slice.n.is_multiple_of(64) && m >= 32 {
            enc.set_pipeline(&self.kernels.gemm_dense_bf16);
            enc.set_buffer(0, x_buf, x_off);
            { let (wb, wo) = self.weights.locate(wins, w_slice.offset); enc.set_buffer(1, wb, wo); }
            enc.set_buffer(2, y_buf, y_off);
            enc.set_bytes(3, &p);
            enc.dispatch_threadgroups(
                MtlSize::d2(m.div_ceil(64), w_slice.n.div_ceil(64)),
                MtlSize::d1(128),
            );
        } else {
            enc.set_pipeline(&self.kernels.gemm_f32_bf16w);
            enc.set_buffer(0, x_buf, x_off);
            { let (wb, wo) = self.weights.locate(wins, w_slice.offset); enc.set_buffer(1, wb, wo); }
            enc.set_buffer(2, y_buf, y_off);
            enc.set_bytes(3, &p);
            enc.dispatch_threads(MtlSize::d2(w_slice.n, m), MtlSize::d2(16, 16));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_block(
        &self,
        enc: &ComputeEncoder<'_>,
        pool: &ScratchPool,
        x_buf: &MetalBuffer,
        pe_buf: &MetalBuffer,
        pe_offset: usize,
        block: &BlockWeights,
        wins: &[Window],
        lora: Option<(&MetalBuffer, &BlockLoraOffsets, usize)>,
        k_pref_layer: &MetalBuffer,
        v_pref_layer: &MetalBuffer,
        segments: &[Segment],
        prefix_kv_mode_store: bool,
        active_tokens: usize,
        prefix_len_total: usize,
        img_tokens: usize,
    ) {
        let cfg = &self.weights.config;
        let h_dim = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let num_heads = cfg.num_heads;
        let elem_qkv = active_tokens * h_dim * 2;
        let k_off = elem_qkv;
        let v_off = 2 * elem_qkv;
        let norm_pref_arg = if prefix_kv_mode_store {
            prefix_len_total as u32
        } else {
            0
        };
        let has_lora = lora.is_some();
        let dummy_buf = &pool.scale_out;
        let qkv_grid = MtlSize::d2(active_tokens.div_ceil(64), h_dim.div_ceil(64));

        // 1. LayerNorm + Mod[0] -> h_buf (FP16)
        {
            let p = LayerNormModParams {
                m: active_tokens as u32,
                d: h_dim as u32,
                prefix_len: norm_pref_arg,
                eps: 1e-6,
            };
            enc.set_pipeline(&self.kernels.layernorm_mod_f16);
            enc.set_buffer(0, x_buf, 0);
            enc.set_buffer(1, &pool.mod_chunks, 0);
            enc.set_buffer(2, &pool.h_buf, 0);
            enc.set_bytes(3, &p);
            enc.dispatch_threadgroups(MtlSize::d1(active_tokens), MtlSize::d1(256));
            enc.memory_barrier_buffers();
        }

        // 2. Optional Batched LoRA-down for Q/K/V
        if let Some((lbuf, loff, rank)) = lora {
            let p = GemmParams {
                m: active_tokens as u32,
                n: (3 * rank) as u32,
                k: h_dim as u32,
                r: 0,
                prefix_len: 0,
                stride_x: h_dim as u32,
                stride_y: (3 * rank) as u32,
                lora_scale: 1.0,
                act_scale: 1.0,
                out_col_off: 0,
                stride_lt: 0,
                lt_col_off: 0,
            };
            enc.set_pipeline(&self.kernels.gemm_dense_f16);
            enc.set_buffer(0, &pool.h_buf, 0);
            enc.set_buffer(1, lbuf, loff.a_qkv_off);
            enc.set_buffer(2, &pool.lora_t, 0);
            enc.set_bytes(3, &p);
            enc.dispatch_threadgroups(
                MtlSize::d2(active_tokens.div_ceil(64), (3 * rank).div_ceil(64)),
                MtlSize::d1(128),
            );
            enc.memory_barrier_buffers();
        }

        // 3. to_q, to_k, to_v (independent destinations -> run concurrently before barrier)
        for (idx, (ws, dst_off)) in [
            (block.to_q, 0usize),
            (block.to_k, k_off),
            (block.to_v, v_off),
        ]
        .into_iter()
        .enumerate()
        {
            let pipe = match (ws.is_q6k(), has_lora) {
                (false, false) => &self.kernels.gemm_q4k_f16,
                (true, false) => &self.kernels.gemm_q6k_f16,
                (false, true) => &self.kernels.gemm_q4k_lora_f16,
                (true, true) => &self.kernels.gemm_q6k_lora_f16,
            };
            let (lbuf, lb_off, rank, lt_stride, lt_col) = if let Some((b, lo, r)) = lora {
                let bo = match idx {
                    0 => lo.b_q_off,
                    1 => lo.b_k_off,
                    _ => lo.b_v_off,
                };
                (b, bo, r as u32, (3 * r) as u32, (idx * r) as u32)
            } else {
                (dummy_buf, 0usize, 0u32, 0u32, 0u32)
            };
            let p = GemmParams {
                m: active_tokens as u32,
                n: ws.n as u32,
                k: ws.k as u32,
                r: rank,
                prefix_len: 0,
                stride_x: h_dim as u32,
                stride_y: h_dim as u32,
                lora_scale: 1.0,
                act_scale: 1.0,
                out_col_off: 0,
                stride_lt: lt_stride,
                lt_col_off: lt_col,
            };
            enc.set_pipeline(pipe);
            enc.set_buffer(0, &pool.h_buf, 0);
            { let (wb, wo) = self.weights.locate(wins, ws.offset); enc.set_buffer(1, wb, wo); }
            enc.set_buffer(2, &pool.tmp_qkv, dst_off);
            enc.set_buffer(3, &pool.lora_t, 0);
            enc.set_buffer(4, lbuf, lb_off);
            enc.set_buffer(5, &pool.mod_chunks, 0);
            enc.set_bytes(6, &p);
            enc.dispatch_threadgroups(qkv_grid, MtlSize::d1(128));
        }
        enc.memory_barrier_buffers();

        // 4. QK RMSNorm + 3D mRoPE + V Transpose (independent outputs -> concurrent before barrier)
        {
            let q_p = QkNormRopeParams {
                m: active_tokens as u32,
                num_heads: num_heads as u32,
                head_dim: cfg.head_dim as u32,
                prefix_len: 0,
                pe_offset: pe_offset as u32,
                eps: 1e-6,
            };
            enc.set_pipeline(&self.kernels.qk_norm_rope_img_f16);
            enc.set_buffer(0, &pool.tmp_qkv, 0);
            { let (wb, wo) = self.weights.locate(wins, block.norm_q.offset); enc.set_buffer(1, wb, wo); }
            enc.set_buffer(2, pe_buf, 0);
            enc.set_buffer(3, k_pref_layer, 0);
            enc.set_buffer(4, &pool.q_buf, 0);
            enc.set_bytes(5, &q_p);
            enc.dispatch_threadgroups(
                MtlSize::d2(active_tokens, num_heads / 4),
                MtlSize::d1(128),
            );

            let k_pipe = if prefix_kv_mode_store {
                &self.kernels.qk_norm_rope_split_f16
            } else {
                &self.kernels.qk_norm_rope_img_f16
            };
            let k_p = QkNormRopeParams {
                m: active_tokens as u32,
                num_heads: num_heads as u32,
                head_dim: cfg.head_dim as u32,
                prefix_len: norm_pref_arg,
                pe_offset: pe_offset as u32,
                eps: 1e-6,
            };
            enc.set_pipeline(k_pipe);
            enc.set_buffer(0, &pool.tmp_qkv, k_off);
            { let (wb, wo) = self.weights.locate(wins, block.norm_k.offset); enc.set_buffer(1, wb, wo); }
            enc.set_buffer(2, pe_buf, 0);
            enc.set_buffer(3, k_pref_layer, 0);
            enc.set_buffer(4, &pool.k_img, 0);
            enc.set_bytes(5, &k_p);
            enc.dispatch_threadgroups(
                MtlSize::d2(active_tokens, num_heads / 4),
                MtlSize::d1(128),
            );

            let v_pipe = if prefix_kv_mode_store {
                &self.kernels.v_transpose_split_f16
            } else {
                &self.kernels.v_transpose_img_f16
            };
            let v_p = VTransposeParams {
                m: active_tokens as u32,
                num_heads: num_heads as u32,
                head_dim: cfg.head_dim as u32,
                prefix_len: norm_pref_arg,
            };
            enc.set_pipeline(v_pipe);
            enc.set_buffer(0, &pool.tmp_qkv, v_off);
            enc.set_buffer(1, v_pref_layer, 0);
            enc.set_buffer(2, &pool.v_img, 0);
            enc.set_bytes(3, &v_p);
            enc.dispatch_threadgroups(
                MtlSize::d2(active_tokens, num_heads / 4),
                MtlSize::d1(128),
            );
            enc.memory_barrier_buffers();
        }

        // 5. FlashAttention D=128 MPP -> h_buf[active_tokens, 4096]
        {
            let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
            let fa_pref_pipe = if self.skip_pv_threshold.is_some() {
                &self.kernels.fa_bidir_prefix_skip
            } else {
                &self.kernels.fa_bidir_prefix
            };
            let skip_thr = self.skip_pv_threshold.unwrap_or(1e6);

            if prefix_kv_mode_store {
                for seg in segments {
                    let seg_len = seg.end - seg.start;
                    if seg.end <= prefix_len_total {
                        let pipe = if seg.image_index < 0 {
                            &self.kernels.fa_causal_single
                        } else {
                            &self.kernels.fa_bidir_single
                        };
                        let p = FlashAttnParams {
                            q_len: seg_len as u32,
                            kv_len: seg.end as u32,
                            prefix_len: 0,
                            num_heads: num_heads as u32,
                            q_offset: seg.start as u32,
                            q_row_offset: seg.start as u32,
                            q_stride_tokens: active_tokens as u32,
                            kv_stride_tokens: prefix_len_total as u32,
                            scale,
                            skip_threshold: skip_thr,
                        };
                        enc.set_pipeline(pipe);
                        enc.set_buffer(0, &pool.q_buf, 0);
                        enc.set_buffer(1, k_pref_layer, 0);
                        enc.set_buffer(2, v_pref_layer, 0);
                        enc.set_buffer(3, k_pref_layer, 0);
                        enc.set_buffer(4, v_pref_layer, 0);
                        enc.set_buffer(5, &pool.h_buf, 0);
                        enc.set_bytes(6, &p);
                        enc.dispatch_threadgroups(
                            MtlSize::d2(seg_len.div_ceil(32), num_heads),
                            MtlSize::d1(128),
                        );
                    } else {
                        let p = FlashAttnParams {
                            q_len: img_tokens as u32,
                            kv_len: (prefix_len_total + img_tokens) as u32,
                            prefix_len: prefix_len_total as u32,
                            num_heads: num_heads as u32,
                            q_offset: 0,
                            q_row_offset: seg.start as u32,
                            q_stride_tokens: active_tokens as u32,
                            kv_stride_tokens: img_tokens as u32,
                            scale,
                            skip_threshold: skip_thr,
                        };
                        enc.set_pipeline(fa_pref_pipe);
                        enc.set_buffer(0, &pool.q_buf, 0);
                        enc.set_buffer(1, k_pref_layer, 0);
                        enc.set_buffer(2, v_pref_layer, 0);
                        enc.set_buffer(3, &pool.k_img, 0);
                        enc.set_buffer(4, &pool.v_img, 0);
                        enc.set_buffer(5, &pool.h_buf, 0);
                        enc.set_bytes(6, &p);
                        enc.dispatch_threadgroups(
                            MtlSize::d2(img_tokens.div_ceil(32), num_heads),
                            MtlSize::d1(128),
                        );
                    }
                }
            } else {
                let p = FlashAttnParams {
                    q_len: img_tokens as u32,
                    kv_len: (prefix_len_total + img_tokens) as u32,
                    prefix_len: prefix_len_total as u32,
                    num_heads: num_heads as u32,
                    q_offset: 0,
                    q_row_offset: 0,
                    q_stride_tokens: img_tokens as u32,
                    kv_stride_tokens: img_tokens as u32,
                    scale,
                    skip_threshold: skip_thr,
                };
                enc.set_pipeline(fa_pref_pipe);
                enc.set_buffer(0, &pool.q_buf, 0);
                enc.set_buffer(1, k_pref_layer, 0);
                enc.set_buffer(2, v_pref_layer, 0);
                enc.set_buffer(3, &pool.k_img, 0);
                enc.set_buffer(4, &pool.v_img, 0);
                enc.set_buffer(5, &pool.h_buf, 0);
                enc.set_bytes(6, &p);
                enc.dispatch_threadgroups(
                    MtlSize::d2(img_tokens.div_ceil(32), num_heads),
                    MtlSize::d1(128),
                );
            }
            enc.memory_barrier_buffers();
        }

        // 6. to_out.0 (+ LoRA + gated residual into x_buf)
        if let Some((lbuf, loff, rank)) = lora {
            let p = GemmParams {
                m: active_tokens as u32,
                n: rank as u32,
                k: h_dim as u32,
                r: 0,
                prefix_len: 0,
                stride_x: h_dim as u32,
                stride_y: rank as u32,
                lora_scale: 1.0,
                act_scale: 1.0,
                out_col_off: 0,
                stride_lt: 0,
                lt_col_off: 0,
            };
            enc.set_pipeline(&self.kernels.gemm_dense_f16);
            enc.set_buffer(0, &pool.h_buf, 0);
            enc.set_buffer(1, lbuf, loff.a_out_off);
            enc.set_buffer(2, &pool.lora_t, 0);
            enc.set_bytes(3, &p);
            enc.dispatch_threadgroups(
                MtlSize::d2(active_tokens.div_ceil(64), rank.div_ceil(64)),
                MtlSize::d1(128),
            );
            enc.memory_barrier_buffers();
        }

        {
            let ws = block.to_out;
            let pipe = match (ws.is_q6k(), has_lora) {
                (false, false) => &self.kernels.gemm_q4k_gated_res,
                (true, false) => &self.kernels.gemm_q6k_gated_res,
                (false, true) => &self.kernels.gemm_q4k_lora_gated_res,
                (true, true) => &self.kernels.gemm_q6k_lora_gated_res,
            };
            let (lbuf, lb_off, rank) = if let Some((b, lo, r)) = lora {
                (b, lo.b_out_off, r as u32)
            } else {
                (dummy_buf, 0usize, 0u32)
            };
            let p = GemmParams {
                m: active_tokens as u32,
                n: ws.n as u32,
                k: ws.k as u32,
                r: rank,
                prefix_len: norm_pref_arg,
                stride_x: h_dim as u32,
                stride_y: h_dim as u32,
                lora_scale: 1.0,
                act_scale: 1.0,
                out_col_off: 0,
                stride_lt: rank,
                lt_col_off: 0,
            };
            let mod1_off = 2 * h_dim * 4;
            enc.set_pipeline(pipe);
            enc.set_buffer(0, &pool.h_buf, 0);
            { let (wb, wo) = self.weights.locate(wins, ws.offset); enc.set_buffer(1, wb, wo); }
            enc.set_buffer(2, x_buf, 0);
            enc.set_buffer(3, &pool.lora_t, 0);
            enc.set_buffer(4, lbuf, lb_off);
            enc.set_buffer(5, &pool.mod_chunks, mod1_off);
            enc.set_bytes(6, &p);
            enc.dispatch_threadgroups(qkv_grid, MtlSize::d1(128));
            enc.memory_barrier_buffers();
        }

        // 7. LayerNorm + Mod[2] -> h_buf (FP16)
        {
            let mod2_off = 2 * 2 * h_dim * 4;
            let p = LayerNormModParams {
                m: active_tokens as u32,
                d: h_dim as u32,
                prefix_len: norm_pref_arg,
                eps: 1e-6,
            };
            enc.set_pipeline(&self.kernels.layernorm_mod_f16);
            enc.set_buffer(0, x_buf, 0);
            enc.set_buffer(1, &pool.mod_chunks, mod2_off);
            enc.set_buffer(2, &pool.h_buf, 0);
            enc.set_bytes(3, &p);
            enc.dispatch_threadgroups(MtlSize::d1(active_tokens), MtlSize::d1(256));
            enc.memory_barrier_buffers();
        }

        // 8. Batched LoRA-down Gate + Proj
        if let Some((lbuf, loff, rank)) = lora {
            let p = GemmParams {
                m: active_tokens as u32,
                n: (2 * rank) as u32,
                k: h_dim as u32,
                r: 0,
                prefix_len: 0,
                stride_x: h_dim as u32,
                stride_y: (2 * rank) as u32,
                lora_scale: 1.0,
                act_scale: 1.0,
                out_col_off: 0,
                stride_lt: 0,
                lt_col_off: 0,
            };
            enc.set_pipeline(&self.kernels.gemm_dense_f16);
            enc.set_buffer(0, &pool.h_buf, 0);
            enc.set_buffer(1, lbuf, loff.a_gp_off);
            enc.set_buffer(2, &pool.lora_t, 0);
            enc.set_bytes(3, &p);
            enc.dispatch_threadgroups(
                MtlSize::d2(active_tokens.div_ceil(64), (2 * rank).div_ceil(64)),
                MtlSize::d1(128),
            );
            enc.memory_barrier_buffers();
        }

        // 9. Fused 1-Pass SRAM SwiGLU -> tmp_qkv (reused as mlp_mid)
        {
            let (wg_off, wu_off, fused) = if let Some(gu) = block.gate_up {
                (gu.offset, gu.offset, true)
            } else {
                (
                    block.gate_layer.unwrap().offset,
                    block.proj.unwrap().offset,
                    false,
                )
            };
            let pipe = match (fused, has_lora) {
                (false, false) => &self.kernels.swiglu_k64_f16,
                (false, true) => &self.kernels.swiglu_k64_lora_f16,
                (true, false) => &self.kernels.swiglu_k64_fused_f16,
                (true, true) => &self.kernels.swiglu_k64_fused_lora_f16,
            };
            let (lbuf, bg_off, bu_off, rank) = if let Some((b, lo, r)) = lora {
                (b, lo.b_gate_off, lo.b_proj_off, r as u32)
            } else {
                (dummy_buf, 0usize, 0usize, 0u32)
            };
            let p = SwigluGemmParams {
                m: active_tokens as u32,
                n: inter as u32,
                k: h_dim as u32,
                r: rank,
                lora_scale_gate: 1.0,
                lora_scale_up: 1.0,
                out_scale: 1.0,
                stride_lt_g: 2 * rank,
                lt_col_off_g: 0,
                stride_lt_u: 2 * rank,
                lt_col_off_u: rank,
                _pad: 0,
            };
            enc.set_pipeline(pipe);
            enc.set_buffer(0, &pool.h_buf, 0);
            { let (wb, wo) = self.weights.locate(wins, wg_off); enc.set_buffer(1, wb, wo); }
            { let (wb, wo) = self.weights.locate(wins, wu_off); enc.set_buffer(2, wb, wo); }
            enc.set_buffer(3, &pool.tmp_qkv, 0);
            enc.set_buffer(4, &pool.lora_t, 0);
            enc.set_buffer(5, lbuf, bg_off);
            enc.set_buffer(6, &pool.lora_t, 0);
            enc.set_buffer(7, lbuf, bu_off);
            enc.set_bytes(8, &p);
            enc.dispatch_threadgroups(
                MtlSize::d2(active_tokens.div_ceil(64), inter.div_ceil(64)),
                MtlSize::d1(128),
            );
            enc.memory_barrier_buffers();
        }

        // 10. MLP.out (+ LoRA + gated residual into x_buf)
        if let Some((lbuf, loff, rank)) = lora {
            let p = GemmParams {
                m: active_tokens as u32,
                n: rank as u32,
                k: inter as u32,
                r: 0,
                prefix_len: 0,
                stride_x: inter as u32,
                stride_y: rank as u32,
                lora_scale: 1.0,
                act_scale: 1.0,
                out_col_off: 0,
                stride_lt: 0,
                lt_col_off: 0,
            };
            enc.set_pipeline(&self.kernels.gemm_dense_f16);
            enc.set_buffer(0, &pool.tmp_qkv, 0);
            enc.set_buffer(1, lbuf, loff.a_mout_off);
            enc.set_buffer(2, &pool.lora_t, 0);
            enc.set_bytes(3, &p);
            enc.dispatch_threadgroups(
                MtlSize::d2(active_tokens.div_ceil(64), rank.div_ceil(64)),
                MtlSize::d1(128),
            );
            enc.memory_barrier_buffers();
        }

        {
            let ws = block.mlp_out;
            let pipe = if has_lora {
                &self.kernels.gemm_q4k_lora_swizm_gated_res
            } else {
                &self.kernels.gemm_q4k_swizm_gated_res
            };
            let (lbuf, lb_off, rank) = if let Some((b, lo, r)) = lora {
                (b, lo.b_mout_off, r as u32)
            } else {
                (dummy_buf, 0usize, 0u32)
            };
            let p = GemmParams {
                m: active_tokens as u32,
                n: ws.n as u32,
                k: ws.k as u32,
                r: rank,
                prefix_len: norm_pref_arg,
                stride_x: inter as u32,
                stride_y: h_dim as u32,
                lora_scale: 1.0,
                act_scale: 1.0,
                out_col_off: 0,
                stride_lt: rank,
                lt_col_off: 0,
            };
            let mod3_off = 3 * 2 * h_dim * 4;
            enc.set_pipeline(pipe);
            enc.set_buffer(0, &pool.tmp_qkv, 0);
            { let (wb, wo) = self.weights.locate(wins, ws.offset); enc.set_buffer(1, wb, wo); }
            enc.set_buffer(2, x_buf, 0);
            enc.set_buffer(3, &pool.lora_t, 0);
            enc.set_buffer(4, lbuf, lb_off);
            enc.set_buffer(5, &pool.mod_chunks, mod3_off);
            enc.set_bytes(6, &p);
            enc.dispatch_threadgroups(qkv_grid, MtlSize::d1(128));
            enc.memory_barrier_buffers();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step(
        &self,
        pool: &ScratchPool,
        branch: &mut BranchBuffers,
        x_in_buf: &MetalBuffer,
        x_out_buf: &MetalBuffer,
        sigma: f32,
        lat_h: usize,
        lat_w: usize,
        is_step0: bool,
    ) -> Result<f64> {
        let wins: &[Window] = &[];
        let cfg = &self.weights.config;
        let h_dim = cfg.hidden_size;
        let in_ch = cfg.in_channels;
        let out_ch = cfg.out_channels;
        let img_tokens = lat_h * lat_w;
        let prefix_len = branch.layout.prefix_length;
        let store_mode = !branch.prefix_kv.populated;
        let active_tokens = if store_mode {
            prefix_len + img_tokens
        } else {
            img_tokens
        };

        let ts = pool.time_in.as_mut_slice::<f32>();
        ts[0] = sigma * 1000.0;
        ts[1] = 0.0;

        let mut cb = self.queue.command_buffer()?;
        let mut enc = cb.concurrent_compute_encoder()?;
        let streaming = self.group_blocks < cfg.num_layers;
        let mut inflight: std::collections::VecDeque<(CommandBuffer, Vec<Window>)> =
            std::collections::VecDeque::new();
        let mut cur_wins: Vec<Window> = Vec::new();
        let (mut cur_lo, mut cur_hi) = (0usize, 0usize);
        let mut gpu_ms = 0.0f64;
        let blockdelta = std::env::var_os("QWEN_DEBUG_BLOCKDELTA").is_some();
        let mut bd_snaps: [Option<Vec<f32>>; 3] = [None, None, None];
        let profile = std::env::var_os("QWEN_DIT_PROFILE").is_some();
        let mut profile_ms: Vec<f64> = Vec::new();
        // Start a new command buffer holding the weight group that begins at `$layer`.
        macro_rules! ensure_window {
            ($layer:expr) => {
                if streaming && !($layer >= cur_lo && $layer < cur_hi) {
                    let new_cb = self.queue.command_buffer()?;
                    let new_enc = new_cb.concurrent_compute_encoder()?;
                    std::mem::replace(&mut enc, new_enc).end();
                    let old_cb = std::mem::replace(&mut cb, new_cb);
                    old_cb.commit();
                    if blockdelta {
                        // State before block `$layer`: wait for the committed buffer, then copy the image rows.
                        old_cb.wait_until_completed()?;
                        let slot = match $layer { 0 => Some(0), 4 => Some(1), 31 => Some(2), _ => None };
                        if let Some(slot) = slot {
                            let row0 = if store_mode { prefix_len } else { 0 };
                            let ptr = pool.x_buf.contents_ptr() as *const f32;
                            let view = unsafe {
                                std::slice::from_raw_parts(ptr.add(row0 * h_dim), img_tokens * h_dim)
                            };
                            bd_snaps[slot] = Some(view.to_vec());
                        }
                    }
                    inflight.push_back((old_cb, std::mem::take(&mut cur_wins)));
                    while inflight.len() > 1 {
                        let (done, windows) = inflight.pop_front().unwrap();
                        done.wait_until_completed()?;
                        gpu_ms += done.gpu_duration_ms();
                        if profile {
                            profile_ms.push(done.gpu_duration_ms());
                        }
                        drop(windows);
                    }
                    cur_lo = $layer;
                    cur_hi = ($layer + self.group_blocks).min(cfg.num_layers);
                    for layer in cur_lo..cur_hi {
                        cur_wins.push(self.weights.block_window(&self.dev, layer)?);
                    }
                    for layer in cur_hi..(cur_hi + self.group_blocks).min(cfg.num_layers) {
                        self.weights.prefetch_block(layer);
                    }
                }
            };
        }

        // ---- Prelude A: Timestep Embedding & Modulation (can run concurrently with Prelude B!) ----
        {
            let te_p = ElementwiseParams {
                n: 0,
                dim: 256,
                aux0: 2,
                aux1: 0,
                f0: 10000.0f32.ln(),
                f1: 0.0,
            };
            enc.set_pipeline(&self.kernels.timestep_embedding_f32);
            enc.set_buffer(0, &pool.time_in, 0);
            enc.set_buffer(1, &pool.time_2x256, 0);
            enc.set_bytes(2, &te_p);
            enc.dispatch_threads(MtlSize::d2(128, 2), MtlSize::d2(32, 2));
            enc.memory_barrier_buffers();

            self.dispatch_bf16_linear(
                &enc,
                &pool.time_2x256,
                0,
                self.weights.time_linear1,
                &pool.time_2x4096,
                0,
                2,
            );
            enc.memory_barrier_buffers();

            let silu_p = ElementwiseParams {
                n: (2 * h_dim) as u32,
                dim: 0,
                aux0: 0,
                aux1: 0,
                f0: 0.0,
                f1: 0.0,
            };
            enc.set_pipeline(&self.kernels.silu_inplace_f32);
            enc.set_buffer(0, &pool.time_2x4096, 0);
            enc.set_bytes(1, &silu_p);
            enc.dispatch_threads(MtlSize::d1(2 * h_dim), MtlSize::d1(256));
            enc.memory_barrier_buffers();

            self.dispatch_bf16_linear(
                &enc,
                &pool.time_2x4096,
                0,
                self.weights.time_linear2,
                &pool.time_post,
                0,
                2,
            );
            enc.memory_barrier_buffers();

            enc.set_pipeline(&self.kernels.silu_inplace_f32);
            enc.set_buffer(0, &pool.time_post, 0);
            enc.set_bytes(1, &silu_p);
            enc.dispatch_threads(MtlSize::d1(2 * h_dim), MtlSize::d1(256));
            enc.memory_barrier_buffers();

            self.dispatch_bf16_linear(
                &enc,
                &pool.time_post,
                0,
                self.weights.modulation1,
                &pool.mod_raw,
                0,
                2,
            );
            enc.memory_barrier_buffers();

            let sp = ElementwiseParams {
                n: 0,
                dim: h_dim as u32,
                aux0: 0,
                aux1: 0,
                f0: 0.0,
                f1: 0.0,
            };
            enc.set_pipeline(&self.kernels.split_mod_chunks_f32);
            enc.set_buffer(0, &pool.mod_raw, 0);
            enc.set_buffer(1, &pool.mod_chunks, 0);
            enc.set_bytes(2, &sp);
            enc.dispatch_threads(MtlSize::d1(8 * h_dim), MtlSize::d1(256));
            enc.memory_barrier_buffers();
        }

        // ---- Prelude B: Project context + refs + patchified latent -> x_buf ----
        if store_mode {
            let text_len = branch.text_len;
            let txt_cross = branch
                .txt_cross_buf
                .as_ref()
                .context("missing txt_cross_buf on Step 1")?;
            let z_p = ElementwiseParams {
                n: 0,
                dim: cfg.context_dim as u32,
                aux0: text_len as u32,
                aux1: 0,
                f0: 1e-6,
                f1: 0.0,
            };
            enc.set_pipeline(&self.kernels.zero_center_rms_norm_f32);
            enc.set_buffer(0, txt_cross, 0);
            { let (wb, wo) = self.weights.locate(wins, self.weights.txt_norm.offset); enc.set_buffer(1, wb, wo); }
            enc.set_buffer(2, &pool.x_buf, 0);
            enc.set_bytes(3, &z_p);
            enc.dispatch_threadgroups(MtlSize::d1(text_len), MtlSize::d1(256));
            enc.memory_barrier_buffers();

            self.dispatch_bf16_linear(
                &enc,
                &pool.x_buf,
                0,
                self.weights.txt_in_layer,
                &pool.norm_out,
                0,
                text_len,
            );
            enc.memory_barrier_buffers();

            let gelu_p = ElementwiseParams {
                n: (text_len * h_dim) as u32,
                dim: 0,
                aux0: 0,
                aux1: 0,
                f0: 0.0,
                f1: 0.0,
            };
            enc.set_pipeline(&self.kernels.gelu_tanh_inplace_f32);
            enc.set_buffer(0, &pool.norm_out, 0);
            enc.set_bytes(1, &gelu_p);
            enc.dispatch_threads(MtlSize::d1(text_len * h_dim), MtlSize::d1(256));
            enc.memory_barrier_buffers();

            // Write full txt_out [text_len, 4096] F32 into tmp_qkv (safe before transformer blocks!)
            self.dispatch_bf16_linear(
                &enc,
                &pool.norm_out,
                0,
                self.weights.txt_out_layer,
                &pool.tmp_qkv,
                0,
                text_len,
            );
            enc.memory_barrier_buffers();

            // Assemble all segments into x_buf
            let ref_count = branch.ref_latents_buf.len();
            for seg in &branch.layout.segments {
                let seg_len = seg.end - seg.start;
                let dst_byte_off = seg.start * h_dim * 4;
                if seg.image_index < 0 {
                    let cp = ElementwiseParams {
                        n: (seg_len * h_dim) as u32,
                        dim: 0,
                        aux0: 0,
                        aux1: 0,
                        f0: 0.0,
                        f1: 0.0,
                    };
                    enc.set_pipeline(&self.kernels.copy_rows_f32);
                    enc.set_buffer(0, &pool.tmp_qkv, seg.context_start * h_dim * 4);
                    enc.set_buffer(1, &pool.x_buf, dst_byte_off);
                    enc.set_bytes(2, &cp);
                    enc.dispatch_threads(MtlSize::d1(seg_len * h_dim), MtlSize::d1(256));
                } else {
                    let src_buf = if (seg.image_index as usize) < ref_count {
                        &branch.ref_latents_buf[seg.image_index as usize]
                    } else {
                        x_in_buf
                    };
                    let patch_p = ElementwiseParams {
                        n: 0,
                        dim: in_ch as u32,
                        aux0: seg_len as u32,
                        aux1: 0,
                        f0: 0.0,
                        f1: 0.0,
                    };
                    enc.set_pipeline(&self.kernels.patchify_1x1_f32);
                    enc.set_buffer(0, src_buf, 0);
                    enc.set_buffer(1, &pool.patch_tmp, 0);
                    enc.set_bytes(2, &patch_p);
                    enc.dispatch_threads(MtlSize::d2(in_ch, seg_len), MtlSize::d2(16, 16));
                    enc.memory_barrier_buffers();

                    self.dispatch_bf16_linear(
                        &enc,
                        &pool.patch_tmp,
                        0,
                        self.weights.img_in,
                        &pool.x_buf,
                        dst_byte_off,
                        seg_len,
                    );
                }
                enc.memory_barrier_buffers();
            }
        } else {
            let patch_p = ElementwiseParams {
                n: 0,
                dim: in_ch as u32,
                aux0: img_tokens as u32,
                aux1: 0,
                f0: 0.0,
                f1: 0.0,
            };
            enc.set_pipeline(&self.kernels.patchify_1x1_f32);
            enc.set_buffer(0, x_in_buf, 0);
            enc.set_buffer(1, &pool.patch_tmp, 0);
            enc.set_bytes(2, &patch_p);
            enc.dispatch_threads(MtlSize::d2(in_ch, img_tokens), MtlSize::d2(16, 16));
            enc.memory_barrier_buffers();

            self.dispatch_bf16_linear(
                &enc,
                &pool.patch_tmp,
                0,
                self.weights.img_in,
                &pool.x_buf,
                0,
                img_tokens,
            );
            enc.memory_barrier_buffers();
        }

        // ---- 32 Transformer Blocks ----
        let pe_offset = if store_mode { 0 } else { prefix_len };
        let use_coarse = is_step0
            && self.fast45_mid_pool_blocks.is_some()
            && branch.pe_coarse_buf.is_some()
            && pool.x_coarse.is_some();

        let (pool_start, pool_end) = if use_coarse {
            let (a, b) = self.fast45_mid_pool_blocks.unwrap();
            (a.min(cfg.num_layers), b.min(cfg.num_layers))
        } else {
            (cfg.num_layers, cfg.num_layers)
        };

        // Phase A: blocks 0..pool_start (all 32 if lossless)
        for layer in 0..pool_start {
            ensure_window!(layer);
            let block_wins: &[Window] = if streaming { &cur_wins } else { &self.resident_blocks };
            let lora = self
                .lora
                .as_ref()
                .map(|l| (&l.buffer, &l.blocks[layer], l.rank));
            self.encode_block(
                &enc,
                pool,
                &pool.x_buf,
                &branch.pe_buf,
                pe_offset,
                &self.weights.blocks[layer],
                block_wins,
                lora,
                &branch.prefix_kv.k_pref[layer],
                &branch.prefix_kv.v_pref[layer],
                &branch.layout.segments,
                store_mode,
                active_tokens,
                prefix_len,
                img_tokens,
            );
        }

        // Optional M5 Fast45 Step-0 mid-block 2x2 spatial pooling (blocks pool_start..pool_end)
        if use_coarse && pool_start < pool_end {
            let x_coarse = pool.x_coarse.as_ref().unwrap();
            let pe_coarse = branch.pe_coarse_buf.as_ref().unwrap();
            let coarse_img_tokens = (lat_h / 2) * (lat_w / 2);
            let coarse_pref_tokens = if store_mode { prefix_len } else { 0 };
            let coarse_active = coarse_pref_tokens + coarse_img_tokens;
            let img_src_byte_off = if store_mode { prefix_len * h_dim * 4 } else { 0 };
            let img_coarse_byte_off = coarse_pref_tokens * h_dim * 4;

            if store_mode && prefix_len > 0 {
                let cp = ElementwiseParams {
                    n: (prefix_len * h_dim) as u32,
                    dim: 0,
                    aux0: 0,
                    aux1: 0,
                    f0: 0.0,
                    f1: 0.0,
                };
                enc.set_pipeline(&self.kernels.copy_rows_f32);
                enc.set_buffer(0, &pool.x_buf, 0);
                enc.set_buffer(1, x_coarse, 0);
                enc.set_bytes(2, &cp);
                enc.dispatch_threads(MtlSize::d1(prefix_len * h_dim), MtlSize::d1(256));
            }

            // Pool image tokens into norm_out (saved cleanly as CoarseIn!) AND x_coarse[coarse_pref..]
            let pp = ElementwiseParams {
                n: 0,
                dim: h_dim as u32,
                aux0: lat_h as u32,
                aux1: lat_w as u32,
                f0: 0.0,
                f1: 0.0,
            };
            enc.set_pipeline(&self.kernels.spatial_pool2x2_f32);
            enc.set_buffer(0, &pool.x_buf, img_src_byte_off);
            enc.set_buffer(1, &pool.norm_out, 0);
            enc.set_bytes(2, &pp);
            enc.dispatch_threads(MtlSize::d2(h_dim, coarse_img_tokens), MtlSize::d2(16, 16));
            enc.memory_barrier_buffers();

            let cp_img = ElementwiseParams {
                n: (coarse_img_tokens * h_dim) as u32,
                dim: 0,
                aux0: 0,
                aux1: 0,
                f0: 0.0,
                f1: 0.0,
            };
            enc.set_pipeline(&self.kernels.copy_rows_f32);
            enc.set_buffer(0, &pool.norm_out, 0);
            enc.set_buffer(1, x_coarse, img_coarse_byte_off);
            enc.set_bytes(2, &cp_img);
            enc.dispatch_threads(MtlSize::d1(coarse_img_tokens * h_dim), MtlSize::d1(256));
            enc.memory_barrier_buffers();

            for layer in pool_start..pool_end {
                ensure_window!(layer);
                let block_wins: &[Window] = if streaming { &cur_wins } else { &self.resident_blocks };
                let lora = self
                    .lora
                    .as_ref()
                    .map(|l| (&l.buffer, &l.blocks[layer], l.rank));
                self.encode_block(
                    &enc,
                    pool,
                    x_coarse,
                    pe_coarse,
                    pe_offset,
                    &self.weights.blocks[layer],
                    block_wins,
                    lora,
                    &branch.prefix_kv.k_pref[layer],
                    &branch.prefix_kv.v_pref[layer],
                    &branch.coarse_segments,
                    store_mode,
                    coarse_active,
                    prefix_len,
                    coarse_img_tokens,
                );
            }

            if store_mode && prefix_len > 0 {
                let cp = ElementwiseParams {
                    n: (prefix_len * h_dim) as u32,
                    dim: 0,
                    aux0: 0,
                    aux1: 0,
                    f0: 0.0,
                    f1: 0.0,
                };
                enc.set_pipeline(&self.kernels.copy_rows_f32);
                enc.set_buffer(0, x_coarse, 0);
                enc.set_buffer(1, &pool.x_buf, 0);
                enc.set_bytes(2, &cp);
                enc.dispatch_threads(MtlSize::d1(prefix_len * h_dim), MtlSize::d1(256));
            }

            let up = ElementwiseParams {
                n: 0,
                dim: h_dim as u32,
                aux0: lat_h as u32,
                aux1: lat_w as u32,
                f0: 0.0,
                f1: 0.0,
            };
            enc.set_pipeline(&self.kernels.spatial_unpool2x2_add_delta_f32);
            enc.set_buffer(0, &pool.norm_out, 0);
            enc.set_buffer(1, x_coarse, img_coarse_byte_off);
            enc.set_buffer(2, &pool.x_buf, img_src_byte_off);
            enc.set_bytes(3, &up);
            enc.dispatch_threads(MtlSize::d2(h_dim, img_tokens), MtlSize::d2(16, 16));
            enc.memory_barrier_buffers();

            // Finish remaining tail blocks at full resolution
            for layer in pool_end..cfg.num_layers {
                ensure_window!(layer);
                let block_wins: &[Window] = if streaming { &cur_wins } else { &self.resident_blocks };
                let lora = self
                    .lora
                    .as_ref()
                    .map(|l| (&l.buffer, &l.blocks[layer], l.rank));
                self.encode_block(
                    &enc,
                    pool,
                    &pool.x_buf,
                    &branch.pe_buf,
                    pe_offset,
                    &self.weights.blocks[layer],
                    block_wins,
                    lora,
                    &branch.prefix_kv.k_pref[layer],
                    &branch.prefix_kv.v_pref[layer],
                    &branch.layout.segments,
                    store_mode,
                    active_tokens,
                    prefix_len,
                    img_tokens,
                );
            }
        }

        // ---- Postlude: norm_out.linear + norm_out.norm * (1+scale) + proj_out + unpatchify ----
        {
            let img_x_off = if store_mode { prefix_len * h_dim * 4 } else { 0 };
            self.dispatch_bf16_linear(
                &enc,
                &pool.time_post,
                0,
                self.weights.norm_out_linear,
                &pool.scale_out,
                0,
                1,
            );
            enc.memory_barrier_buffers();

            let no_p = ElementwiseParams {
                n: 0,
                dim: h_dim as u32,
                aux0: img_tokens as u32,
                aux1: 0,
                f0: 1e-6,
                f1: 0.0,
            };
            enc.set_pipeline(&self.kernels.norm_out_mod_f32);
            enc.set_buffer(0, &pool.x_buf, img_x_off);
            enc.set_buffer(1, &pool.scale_out, 0);
            enc.set_buffer(2, &pool.norm_out, 0);
            enc.set_bytes(3, &no_p);
            enc.dispatch_threadgroups(MtlSize::d1(img_tokens), MtlSize::d1(256));
            enc.memory_barrier_buffers();

            self.dispatch_bf16_linear(
                &enc,
                &pool.norm_out,
                0,
                self.weights.proj_out,
                &pool.patch_tmp,
                0,
                img_tokens,
            );
            enc.memory_barrier_buffers();

            let unp_p = ElementwiseParams {
                n: 0,
                dim: out_ch as u32,
                aux0: img_tokens as u32,
                aux1: 0,
                f0: 0.0,
                f1: 0.0,
            };
            enc.set_pipeline(&self.kernels.unpatchify_1x1_f32);
            enc.set_buffer(0, &pool.patch_tmp, 0);
            enc.set_buffer(1, x_out_buf, 0);
            enc.set_bytes(2, &unp_p);
            enc.dispatch_threads(MtlSize::d2(out_ch, img_tokens), MtlSize::d2(16, 16));
        }

        enc.end();
        cb.commit_and_wait()?;
        gpu_ms += cb.gpu_duration_ms();
        while let Some((done, windows)) = inflight.pop_front() {
            done.wait_until_completed()?;
            gpu_ms += done.gpu_duration_ms();
            if profile {
                profile_ms.push(done.gpu_duration_ms());
            }
            drop(windows);
        }
        if let [Some(s0), Some(s4), Some(s31)] = &bd_snaps {
            let diff = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x - y).collect() };
            let probe = diff(s4, s0); // blocks 0..4
            let rest = diff(s31, s4); // blocks 4..31
            let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            let rel = |a: &[f32], b: &[f32]| {
                let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>().sqrt();
                d / norm(b).max(1e-12)
            };
            let mut prev = BLOCKDELTA_PREV.lock().unwrap();
            if let Some((pp, pr)) = prev.as_ref() {
                eprintln!(
                    "[BLOCKDELTA] sigma {sigma:.3}: probe(b0-3) rel change {:.3} | tail(b4-30) rel change {:.3} | tail/input norm {:.3}",
                    rel(&probe, pp), rel(&rest, pr), norm(&rest) / norm(s4).max(1e-12)
                );
            } else {
                eprintln!("[BLOCKDELTA] sigma {sigma:.3}: first step (baseline)");
            }
            *prev = Some((probe, rest));
        }
        if profile {
            profile_ms.push(cb.gpu_duration_ms());
            eprintln!(
                "[PROFILE] command buffer GPU ms (prelude, groups of {} blocks, postlude): {:?}",
                self.group_blocks,
                profile_ms.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>()
            );
        }
        if let Some(dir) = std::env::var_os("QWEN_DEBUG_DUMP") {
            let write = |name: &str, data: &[f32]| {
                let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(name), bytes)
            };
            write("x_buf.f32", pool.x_buf.as_slice::<f32>())?;
            write("mod_chunks.f32", pool.mod_chunks.as_slice::<f32>())?;
            write("scale_out.f32", pool.scale_out.as_slice::<f32>())?;
            let dump16 = |name: &str, data: &[u16]| {
                let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(name), bytes)
            };
            dump16("h_buf.f16", pool.h_buf.as_slice::<u16>())?;
            dump16("tmp_qkv.f16", pool.tmp_qkv.as_slice::<u16>())?;
            eprintln!("[DEBUG] prefix_len={} img_tokens={}", branch.layout.prefix_length, img_tokens);
        }
        if store_mode {
            branch.prefix_kv.populated = true;
            branch.txt_cross_buf = None;
            branch.ref_latents_buf.clear();
        }
        Ok(gpu_ms)
    }

    pub fn run(
        &self,
        job: &Job,
        conditioning: &[Tensor],
        reference: Option<&Tensor>,
    ) -> Result<Tensor> {
        let lat_w = (job.width / 16) as usize;
        let lat_h = (job.height / 16) as usize;
        let in_ch = self.weights.config.in_channels;
        let latent_numel = lat_w * lat_h * in_ch;
        let img_tokens = lat_w * lat_h;
        let refs: Vec<&Tensor> = reference.into_iter().collect();

        let with_coarse = self.fast45_mid_pool_blocks.is_some();
        let mut pos_branch = BranchBuffers::build(
            &self.dev,
            &self.weights.config,
            &conditioning[0],
            &conditioning[1],
            &refs,
            lat_h,
            lat_w,
            with_coarse,
        )?;
        let mut neg_branch = if job.preset == Preset::Quality35 {
            Some(BranchBuffers::build(
                &self.dev,
                &self.weights.config,
                &conditioning[2],
                &conditioning[3],
                &refs,
                lat_h,
                lat_w,
                with_coarse,
            )?)
        } else {
            None
        };

        let max_pref = neg_branch.as_ref().map_or(pos_branch.layout.prefix_length, |nb| {
            pos_branch.layout.prefix_length.max(nb.layout.prefix_length)
        });
        let max_tokens = (max_pref + img_tokens).max(pos_branch.text_len);
        let rank = self.lora.as_ref().map_or(0, |l| l.rank);
        let pool = ScratchPool::new(
            &self.dev,
            &self.weights.config,
            max_tokens,
            img_tokens,
            rank,
            with_coarse,
        )?;

        let x_in_buf = self.dev.alloc_shared(latent_numel * 4)?;
        let x_out_buf = self.dev.alloc_shared(latent_numel * 4)?;

        let debug_out = std::env::var("QWEN_DEBUG_ONESTEP").ok();
        let sigmas = if debug_out.is_some() {
            vec![1.0f32, 0.0]
        } else if let Some(custom) = std::env::var("QWEN_SIGMAS")
            .ok()
            .map(|v| v.split(',').filter_map(|t| t.trim().parse::<f32>().ok()).collect::<Vec<_>>())
            .filter(|v| v.len() >= 2)
        {
            eprintln!("[METAL-DIT] custom sigmas {custom:?}");
            custom
        } else {
            sigmas_for_preset(job.preset, job.width, job.height)
        };
        eprintln!("[METAL-DIT] sigmas {sigmas:?}");
        let mut rng = PhiloxRng::new(job.seed as u64);
        let noise = rng.randn(latent_numel);
        // base = 0, add_noise(sigma[0], noise, base) = noise * sigma[0] (FlowDenoiser scaling)
        let sigma0 = sigmas[0];
        let mut x: Vec<f32> = noise.into_iter().map(|n| n * sigma0).collect();

        let steps = sigmas.len().saturating_sub(1);
        let bar = ProgressBar::with_draw_target(Some(steps as u64), ProgressDrawTarget::stderr());
        bar.set_style(
            ProgressStyle::with_template("  generating [{bar:24}] {pos}/{len} ({elapsed})")
                .unwrap_or_else(|_| ProgressStyle::default_bar()),
        );

        let mut total_gpu_ms = 0.0;
        let cpu_t0 = Instant::now();

        if job.preset == Preset::Quality35 {
            let cfg_scale = 5.0f32;
            let mut neg_b = neg_branch.take().unwrap();
            x = sample_er_sde(x, sigmas, &mut rng, |cur_x, sigma, step_1based| {
                x_in_buf.as_mut_slice::<f32>().copy_from_slice(cur_x);
                let dt_pos = self.forward_step(
                    &pool,
                    &mut pos_branch,
                    &x_in_buf,
                    &x_out_buf,
                    sigma,
                    lat_h,
                    lat_w,
                    step_1based == 1,
                )?;
                let pred_pos = x_out_buf.as_slice::<f32>().to_vec();
                let dt_neg = self.forward_step(
                    &pool,
                    &mut neg_b,
                    &x_in_buf,
                    &x_out_buf,
                    sigma,
                    lat_h,
                    lat_w,
                    step_1based == 1,
                )?;
                let pred_neg = x_out_buf.as_slice::<f32>();
                total_gpu_ms += dt_pos + dt_neg;
                bar.set_position(step_1based as u64);

                let denoised: Vec<f32> = cur_x
                    .iter()
                    .zip(pred_pos.iter().zip(pred_neg))
                    .map(|(&xv, (&vp, &vn))| {
                        let dp = xv - sigma * vp;
                        let dn = xv - sigma * vn;
                        dn + cfg_scale * (dp - dn)
                    })
                    .collect();
                Ok(denoised)
            })?;
        } else {
            for i in 0..steps {
                let sigma = sigmas[i];
                let sigma_next = sigmas[i + 1];
                if (sigma - sigma_next).abs() == 0.0 {
                    bar.set_position((i + 1) as u64);
                    continue;
                }
                x_in_buf.as_mut_slice::<f32>().copy_from_slice(&x);
                let step_ms = self.forward_step(
                    &pool,
                    &mut pos_branch,
                    &x_in_buf,
                    &x_out_buf,
                    sigma,
                    lat_h,
                    lat_w,
                    i == 0,
                )?;
                total_gpu_ms += step_ms;
                let pred = x_out_buf.as_slice::<f32>();
                let dt = sigma_next - sigma;
                // Euler DiscreteFlow: denoised = x - sigma * pred; d = (x - denoised)/sigma = pred; x += pred * (sigma_next - sigma)
                for (xv, &pv) in x.iter_mut().zip(pred) {
                    *xv += pv * dt;
                }
                bar.set_position((i + 1) as u64);
                eprintln!(
                    "[METAL-DIT] step {}/{} sigma={:.4} -> {:.4} ({:.2} ms GPU)",
                    i + 1,
                    steps,
                    sigma,
                    sigma_next,
                    step_ms
                );
            }
        }
        bar.finish_and_clear();
        if let Some(path) = &debug_out {
            let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{path}.native.f32"), bytes)?;
        }
        eprintln!(
            "[METAL-DIT] done {steps} steps | GPU {:.3} s | wall {:.3} s",
            total_gpu_ms / 1000.0,
            cpu_t0.elapsed().as_secs_f64()
        );

        Ok(Tensor::from_f32(
            vec![lat_w as i64, lat_h as i64, in_ch as i64, 1],
            x,
        ))
    }
}
