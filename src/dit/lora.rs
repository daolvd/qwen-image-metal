use crate::{
    dit::loader::QwenConfig,
    gguf,
    metal::{MetalBuffer, MetalDevice},
};
use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::{collections::HashMap, fs::File, path::Path};

#[derive(Clone, Copy, Debug)]
pub struct BlockLoraOffsets {
    /// Batched [A_q, A_k, A_v] scaled, shape [3 * rank, hidden_size] FP16
    pub a_qkv_off: usize,
    pub b_q_off: usize,
    pub b_k_off: usize,
    pub b_v_off: usize,
    pub a_out_off: usize,
    pub b_out_off: usize,
    /// Batched [A_gate, A_proj] scaled, shape [2 * rank, hidden_size] FP16
    pub a_gp_off: usize,
    pub b_gate_off: usize,
    pub b_proj_off: usize,
    pub a_mout_off: usize,
    pub b_mout_off: usize,
}

pub struct QwenLora {
    pub buffer: MetalBuffer,
    pub rank: usize,
    pub blocks: Vec<BlockLoraOffsets>,
}

#[derive(Default)]
struct RawPair<'a> {
    down: Option<TensorView<'a>>,
    up: Option<TensorView<'a>>,
    alpha: Option<TensorView<'a>>,
    scale: Option<TensorView<'a>>,
}

fn view_to_f16_scaled(view: &TensorView<'_>, scale: f32, out: &mut [u16]) -> Result<()> {
    let data = view.data();
    let count = out.len();
    match view.dtype() {
        Dtype::F16 => {
            ensure!(data.len() == count * 2);
            if (scale - 1.0).abs() < 1e-7 {
                for (i, chunk) in data.chunks_exact(2).enumerate() {
                    out[i] = u16::from_le_bytes([chunk[0], chunk[1]]);
                }
            } else {
                for (i, chunk) in data.chunks_exact(2).enumerate() {
                    let v = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32() * scale;
                    out[i] = f16::from_f32(v).to_bits();
                }
            }
        }
        Dtype::BF16 => {
            ensure!(data.len() == count * 2);
            for (i, chunk) in data.chunks_exact(2).enumerate() {
                let v = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32() * scale;
                out[i] = f16::from_f32(v).to_bits();
            }
        }
        Dtype::F32 => {
            ensure!(data.len() == count * 4);
            for (i, chunk) in data.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes(chunk.try_into().unwrap()) * scale;
                out[i] = f16::from_f32(v).to_bits();
            }
        }
        other => bail!("unsupported LoRA tensor dtype {other:?}"),
    }
    Ok(())
}

fn view_scalar(view: &TensorView<'_>) -> Result<f32> {
    let data = view.data();
    Ok(match view.dtype() {
        Dtype::F32 => f32::from_le_bytes(data.try_into().context("expected scalar F32")?),
        Dtype::F16 => f16::from_le_bytes(data.try_into().context("expected scalar F16")?).to_f32(),
        Dtype::BF16 => bf16::from_le_bytes(data.try_into().context("expected scalar BF16")?).to_f32(),
        other => bail!("unsupported scalar dtype {other:?}"),
    })
}

fn normalize_lora_key(raw: &str) -> &str {
    let k = gguf::key_name(raw);
    k.strip_prefix("lora_unet_")
        .or_else(|| k.strip_prefix("lora_transformer_"))
        .unwrap_or(k)
}

impl QwenLora {
    pub fn load(dev: &MetalDevice, path: &Path, config: &QwenConfig) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open LoRA {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let (_, meta) = SafeTensors::read_metadata(&mmap)?;
        let metadata_alpha = meta
            .metadata()
            .as_ref()
            .and_then(|m| m.get("alpha"))
            .map(|s| s.parse::<f32>())
            .transpose()
            .context("invalid LoRA metadata alpha")?;
        let tensors = SafeTensors::deserialize(&mmap)?;

        let mut pairs: HashMap<String, RawPair<'_>> = HashMap::new();
        for (raw_name, view) in tensors.tensors() {
            let key = normalize_lora_key(&raw_name);
            let (base, kind) = if let Some(b) = key.strip_suffix(".lora_A.weight") {
                (b, 0)
            } else if let Some(b) = key.strip_suffix(".lora_down.weight") {
                (b, 0)
            } else if let Some(b) = key.strip_suffix(".lora.down.weight") {
                (b, 0)
            } else if let Some(b) = key.strip_suffix(".lora_B.weight") {
                (b, 1)
            } else if let Some(b) = key.strip_suffix(".lora_up.weight") {
                (b, 1)
            } else if let Some(b) = key.strip_suffix(".lora.up.weight") {
                (b, 1)
            } else if let Some(b) = key.strip_suffix(".alpha") {
                (b, 2)
            } else if let Some(b) = key.strip_suffix(".scale") {
                (b, 3)
            } else {
                bail!("unsupported LoRA key {raw_name}");
            };
            let entry = pairs.entry(base.to_string()).or_default();
            let slot = match kind {
                0 => &mut entry.down,
                1 => &mut entry.up,
                2 => &mut entry.alpha,
                _ => &mut entry.scale,
            };
            ensure!(slot.replace(view).is_none(), "duplicate LoRA key {raw_name}");
        }

        let rank = pairs
            .values()
            .next()
            .and_then(|p| p.down.as_ref())
            .map(|d| d.shape()[0])
            .context("empty LoRA adapter")?;
        ensure!(
            rank > 0 && rank.is_multiple_of(32),
            "pure Metal LoRA expects rank multiple of 32 (got {rank})"
        );

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        // Per block elements (in u16 / f16):
        //   a_qkv: 3 * R * H
        //   b_q, b_k, b_v: 3 * H * R
        //   a_out: R * H, b_out: H * R
        //   a_gp: 2 * R * H
        //   b_gate, b_proj: 2 * inter * R
        //   a_mout: R * inter, b_mout: H * R
        let elems_per_block =
            (3 * rank * h)
                + (3 * h * rank)
                + (rank * h)
                + (h * rank)
                + (2 * rank * h)
                + (2 * inter * rank)
                + (rank * inter)
                + (h * rank);
        let align_elems = 16usize; // 32-byte alignment
        let mut cursor = 0usize;
        let alloc_bytes = config.num_layers * (elems_per_block * 2 + 12 * align_elems * 2);
        let buffer = dev.alloc_shared(alloc_bytes)?;
        let dst_u16 = buffer.as_mut_slice::<u16>();

        let mut push = |len: usize| -> usize {
            cursor = (cursor + align_elems - 1) & !(align_elems - 1);
            let off = cursor;
            cursor += len;
            off
        };

        let resolve_scale = |p: &RawPair<'_>, r: usize| -> Result<f32> {
            if let Some(s) = &p.scale {
                view_scalar(s)
            } else if let Some(a) = &p.alpha {
                Ok(view_scalar(a)? / r as f32)
            } else if let Some(a) = metadata_alpha {
                Ok(a / r as f32)
            } else {
                Ok(1.0)
            }
        };

        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let prefix = format!("transformer_blocks.{i}");
            let get_pair = |suffix: &str| -> Result<&RawPair<'_>> {
                pairs
                    .get(&format!("{prefix}.{suffix}"))
                    .with_context(|| format!("missing LoRA pair {prefix}.{suffix}"))
            };

            let a_qkv_off = push(3 * rank * h);
            let b_q_off = push(h * rank);
            let b_k_off = push(h * rank);
            let b_v_off = push(h * rank);
            let a_out_off = push(rank * h);
            let b_out_off = push(h * rank);
            let a_gp_off = push(2 * rank * h);
            let b_gate_off = push(inter * rank);
            let b_proj_off = push(inter * rank);
            let a_mout_off = push(rank * inter);
            let b_mout_off = push(h * rank);

            // Q, K, V
            for (idx, (suffix, b_off)) in [
                ("attn.to_q", b_q_off),
                ("attn.to_k", b_k_off),
                ("attn.to_v", b_v_off),
            ]
            .into_iter()
            .enumerate()
            {
                let p = get_pair(suffix)?;
                let d = p.down.as_ref().context("missing down")?;
                let u = p.up.as_ref().context("missing up")?;
                ensure!(d.shape() == [rank, h] && u.shape() == [h, rank]);
                let sc = resolve_scale(p, rank)?;
                let a_off = a_qkv_off + idx * rank * h;
                view_to_f16_scaled(d, sc, &mut dst_u16[a_off..a_off + rank * h])?;
                view_to_f16_scaled(u, 1.0, &mut dst_u16[b_off..b_off + h * rank])?;
            }

            // to_out.0
            {
                let p = get_pair("attn.to_out.0")?;
                let d = p.down.as_ref().context("missing down")?;
                let u = p.up.as_ref().context("missing up")?;
                ensure!(d.shape() == [rank, h] && u.shape() == [h, rank]);
                let sc = resolve_scale(p, rank)?;
                view_to_f16_scaled(d, sc, &mut dst_u16[a_out_off..a_out_off + rank * h])?;
                view_to_f16_scaled(u, 1.0, &mut dst_u16[b_out_off..b_out_off + h * rank])?;
            }

            // An attention-only adapter has no MLP pairs: leave those regions at zero (no effect).
            let has_mlp = pairs.contains_key(&format!("{prefix}.img_mlp.gate_up"))
                || pairs.contains_key(&format!("{prefix}.img_mlp.gate_layer"));
            if !has_mlp {
                for (off, len) in [
                    (a_gp_off, 2 * rank * h),
                    (b_gate_off, inter * rank),
                    (b_proj_off, inter * rank),
                    (a_mout_off, rank * inter),
                    (b_mout_off, h * rank),
                ] {
                    dst_u16[off..off + len].fill(0);
                }
            }

            // MLP gate_layer + proj (supports both split LoRA and fused gate_up LoRA)
            if !has_mlp {
            } else if let Some(gu) = pairs.get(&format!("{prefix}.img_mlp.gate_up")) {
                let d = gu.down.as_ref().context("missing gate_up down")?;
                let u = gu.up.as_ref().context("missing gate_up up")?;
                ensure!(d.shape() == [rank, h] && u.shape() == [2 * inter, rank]);
                let sc = resolve_scale(gu, rank)?;
                view_to_f16_scaled(d, sc, &mut dst_u16[a_gp_off..a_gp_off + rank * h])?;
                view_to_f16_scaled(d, sc, &mut dst_u16[a_gp_off + rank * h..a_gp_off + 2 * rank * h])?;
                // Split u[2*inter, rank] into gate & proj
                let mut tmp = vec![0u16; 2 * inter * rank];
                view_to_f16_scaled(u, 1.0, &mut tmp)?;
                dst_u16[b_gate_off..b_gate_off + inter * rank].copy_from_slice(&tmp[..inter * rank]);
                dst_u16[b_proj_off..b_proj_off + inter * rank].copy_from_slice(&tmp[inter * rank..]);
            } else {
                for (idx, (suffix, b_off)) in [
                    ("img_mlp.gate_layer", b_gate_off),
                    ("img_mlp.proj", b_proj_off),
                ]
                .into_iter()
                .enumerate()
                {
                    let p = get_pair(suffix)?;
                    let d = p.down.as_ref().context("missing down")?;
                    let u = p.up.as_ref().context("missing up")?;
                    ensure!(d.shape() == [rank, h] && u.shape() == [inter, rank]);
                    let sc = resolve_scale(p, rank)?;
                    let a_off = a_gp_off + idx * rank * h;
                    view_to_f16_scaled(d, sc, &mut dst_u16[a_off..a_off + rank * h])?;
                    view_to_f16_scaled(u, 1.0, &mut dst_u16[b_off..b_off + inter * rank])?;
                }
            }

            // MLP out
            if has_mlp {
                let p = get_pair("img_mlp.out")?;
                let d = p.down.as_ref().context("missing down")?;
                let u = p.up.as_ref().context("missing up")?;
                ensure!(d.shape() == [rank, inter] && u.shape() == [h, rank]);
                let sc = resolve_scale(p, rank)?;
                view_to_f16_scaled(d, sc, &mut dst_u16[a_mout_off..a_mout_off + rank * inter])?;
                view_to_f16_scaled(u, 1.0, &mut dst_u16[b_mout_off..b_mout_off + h * rank])?;
            }

            blocks.push(BlockLoraOffsets {
                a_qkv_off: a_qkv_off * 2,
                b_q_off: b_q_off * 2,
                b_k_off: b_k_off * 2,
                b_v_off: b_v_off * 2,
                a_out_off: a_out_off * 2,
                b_out_off: b_out_off * 2,
                a_gp_off: a_gp_off * 2,
                b_gate_off: b_gate_off * 2,
                b_proj_off: b_proj_off * 2,
                a_mout_off: a_mout_off * 2,
                b_mout_off: b_mout_off * 2,
            });
        }

        Ok(Self {
            buffer,
            rank,
            blocks,
        })
    }
}
