use crate::{
    gguf::{self, GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K},
    metal::{MetalBuffer, MetalDevice},
};
use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use std::{collections::HashMap, fs::File, path::Path, sync::Arc};

#[derive(Clone, Copy, Debug)]
pub struct WeightSlice {
    pub offset: usize,
    pub bytes: usize,
    pub k: usize,
    pub n: usize,
    pub kind: u32,
}

impl WeightSlice {
    #[inline]
    pub fn is_q6k(&self) -> bool {
        self.kind == GGML_TYPE_Q6_K
    }
}

/// A zero-copy view of part of the model file. `start` is the file offset of buffer offset 0.
pub struct Window {
    pub start: usize,
    pub buf: MetalBuffer,
}

#[derive(Debug)]
pub struct BlockWeights {
    pub norm_q: WeightSlice,
    pub norm_k: WeightSlice,
    pub to_q: WeightSlice,
    pub to_k: WeightSlice,
    pub to_v: WeightSlice,
    pub to_out: WeightSlice,
    pub gate_up: Option<WeightSlice>,
    pub gate_layer: Option<WeightSlice>,
    pub proj: Option<WeightSlice>,
    pub mlp_out: WeightSlice,
}

#[derive(Debug, Clone, Copy)]
pub struct QwenConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub hidden_size: usize,
    pub context_dim: usize,
    pub head_dim: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub fused_mlp: bool,
}

pub struct QwenWeights {
    pub mmap: Arc<Mmap>,
    /// Windows over tensors outside the transformer blocks. They stay resident.
    pub global_windows: Vec<Window>,
    /// File byte range covering all tensors of each transformer block.
    pub block_ranges: Vec<(usize, usize)>,
    pub config: QwenConfig,
    pub img_in: WeightSlice,
    pub time_linear1: WeightSlice,
    pub time_linear2: WeightSlice,
    pub modulation1: WeightSlice,
    pub txt_norm: WeightSlice,
    pub txt_in_layer: WeightSlice,
    pub txt_out_layer: WeightSlice,
    pub norm_out_linear: WeightSlice,
    pub proj_out: WeightSlice,
    pub blocks: Vec<BlockWeights>,
}

impl QwenWeights {
    pub fn load(dev: &MetalDevice, path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let meta = gguf::parse(&file)?;
        let mmap = Arc::new(unsafe { Mmap::map(&file)? });

        let mut map: HashMap<String, WeightSlice> = HashMap::with_capacity(meta.tensors.len());
        let mut max_block = 0usize;
        let mut block_ranges: Vec<(usize, usize)> = Vec::new();
        let mut global_spans: Vec<(usize, usize)> = Vec::new();
        for t in &meta.tensors {
            let key = gguf::key_name(&t.name).to_string();
            let (k, n) = match t.dimensions.as_slice() {
                &[d0] => (usize::try_from(d0)?, 1usize),
                &[d0, d1] => (usize::try_from(d0)?, usize::try_from(d1)?),
                other => bail!("unsupported tensor rank for {key}: {other:?}"),
            };
            if let Some(rest) = key.strip_prefix("transformer_blocks.")
                && let Some((idx_str, _)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_block = max_block.max(idx + 1);
            }
            let offset = usize::try_from(meta.data_start + t.offset)?;
            let bytes = usize::try_from(t.bytes)?;
            let span = (offset, offset + bytes);
            let block_index = key
                .strip_prefix("transformer_blocks.")
                .and_then(|rest| rest.split_once('.'))
                .and_then(|(idx, _)| idx.parse::<usize>().ok());
            match block_index {
                Some(idx) => {
                    if block_ranges.len() <= idx {
                        block_ranges.resize(idx + 1, (usize::MAX, 0));
                    }
                    let range = &mut block_ranges[idx];
                    range.0 = range.0.min(span.0);
                    range.1 = range.1.max(span.1);
                }
                None => global_spans.push(span),
            }
            map.insert(
                key,
                WeightSlice {
                    offset,
                    bytes,
                    k,
                    n,
                    kind: t.kind,
                },
            );
        }

        let get = |name: &str| -> Result<WeightSlice> {
            map.get(name)
                .copied()
                .with_context(|| format!("missing GGUF tensor {name}"))
        };

        let img_in = get("img_in.weight")?;
        let txt_in_layer = get("txt_in.in_layer.weight")?;
        let proj_out = get("proj_out.weight")?;
        let b0_norm_q = get("transformer_blocks.0.attn.norm_q.weight")?;
        let b0_gate_up = map.get("transformer_blocks.0.img_mlp.gate_up.weight").copied();
        let fused_mlp = b0_gate_up.is_some();
        let intermediate_size = if let Some(gu) = b0_gate_up {
            gu.n / 2
        } else {
            get("transformer_blocks.0.img_mlp.proj.weight")?.n
        };

        let head_dim = b0_norm_q.k;
        let hidden_size = img_in.n;
        ensure!(head_dim > 0 && hidden_size.is_multiple_of(head_dim));
        let config = QwenConfig {
            in_channels: img_in.k,
            out_channels: proj_out.n,
            hidden_size,
            context_dim: txt_in_layer.k,
            head_dim,
            num_heads: hidden_size / head_dim,
            intermediate_size,
            num_layers: max_block,
            fused_mlp,
        };

        let check_quant = |w: WeightSlice, label: &str| -> Result<()> {
            ensure!(
                w.kind == GGML_TYPE_Q4_K || w.kind == GGML_TYPE_Q6_K,
                "{label} must be Q4_K or Q6_K, got ggml type {}",
                w.kind
            );
            Ok(())
        };
        let check_bf16 = |w: WeightSlice, label: &str| -> Result<()> {
            ensure!(
                w.kind == GGML_TYPE_BF16,
                "{label} must be BF16, got ggml type {}",
                w.kind
            );
            Ok(())
        };
        let check_f32 = |w: WeightSlice, label: &str| -> Result<()> {
            ensure!(
                w.kind == GGML_TYPE_F32,
                "{label} must be F32, got ggml type {}",
                w.kind
            );
            Ok(())
        };

        let time_linear1 = get("time_text_embed.timestep_embedder.linear_1.weight")?;
        let time_linear2 = get("time_text_embed.timestep_embedder.linear_2.weight")?;
        let modulation1 = get("modulation.1.weight")?;
        let txt_norm = get("txt_in.text_norm.weight")?;
        let txt_out_layer = get("txt_in.out_layer.weight")?;
        let norm_out_linear = get("norm_out.linear.weight")?;

        for (w, lbl) in [
            (img_in, "img_in"),
            (time_linear1, "time_linear1"),
            (time_linear2, "time_linear2"),
            (modulation1, "modulation.1"),
            (txt_in_layer, "txt_in.in_layer"),
            (txt_out_layer, "txt_in.out_layer"),
            (norm_out_linear, "norm_out.linear"),
            (proj_out, "proj_out"),
        ] {
            check_bf16(w, lbl)?;
        }
        check_f32(txt_norm, "txt_in.text_norm")?;

        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let p = format!("transformer_blocks.{i}");
            let norm_q = get(&format!("{p}.attn.norm_q.weight"))?;
            let norm_k = get(&format!("{p}.attn.norm_k.weight"))?;
            check_f32(norm_q, "norm_q")?;
            check_f32(norm_k, "norm_k")?;
            let to_q = get(&format!("{p}.attn.to_q.weight"))?;
            let to_k = get(&format!("{p}.attn.to_k.weight"))?;
            let to_v = get(&format!("{p}.attn.to_v.weight"))?;
            let to_out = get(&format!("{p}.attn.to_out.0.weight"))?;
            let mlp_out = get(&format!("{p}.img_mlp.out.weight"))?;
            check_quant(to_q, "to_q")?;
            check_quant(to_k, "to_k")?;
            check_quant(to_v, "to_v")?;
            check_quant(to_out, "to_out.0")?;
            check_quant(mlp_out, "img_mlp.out")?;

            let (gate_up, gate_layer, proj) = if fused_mlp {
                let gu = get(&format!("{p}.img_mlp.gate_up.weight"))?;
                ensure!(
                    gu.kind == GGML_TYPE_Q4_K,
                    "img_mlp.gate_up must be Q4_K"
                );
                (Some(gu), None, None)
            } else {
                let g = get(&format!("{p}.img_mlp.gate_layer.weight"))?;
                let pr = get(&format!("{p}.img_mlp.proj.weight"))?;
                ensure!(
                    g.kind == GGML_TYPE_Q4_K && pr.kind == GGML_TYPE_Q4_K,
                    "img_mlp gate/proj must be Q4_K"
                );
                (None, Some(g), Some(pr))
            };
            blocks.push(BlockWeights {
                norm_q,
                norm_k,
                to_q,
                to_k,
                to_v,
                to_out,
                gate_up,
                gate_layer,
                proj,
                mlp_out,
            });
        }

        // Cluster non-block tensors into windows, splitting at gaps over 16 MiB.
        global_spans.sort_unstable();
        let mut clusters: Vec<(usize, usize)> = Vec::new();
        for (lo, hi) in global_spans {
            match clusters.last_mut() {
                Some(last) if lo < last.1 + (16 << 20) => last.1 = last.1.max(hi),
                _ => clusters.push((lo, hi)),
            }
        }
        let mut global_windows = Vec::with_capacity(clusters.len());
        for (lo, hi) in clusters {
            let (buf, start) = dev.wrap_mmap_range(&mmap, lo, hi)?;
            global_windows.push(Window { start, buf });
        }
        ensure!(
            block_ranges.len() == config.num_layers && block_ranges.iter().all(|r| r.0 < r.1),
            "transformer block tensors are not contiguous per block"
        );

        Ok(Self {
            mmap,
            global_windows,
            block_ranges,
            config,
            img_in,
            time_linear1,
            time_linear2,
            modulation1,
            txt_norm,
            txt_in_layer,
            txt_out_layer,
            norm_out_linear,
            proj_out,
            blocks,
        })
    }
}

impl QwenWeights {
    /// Zero-copy window over one transformer block.
    pub fn block_window(&self, dev: &MetalDevice, layer: usize) -> Result<Window> {
        let (lo, hi) = self.block_ranges[layer];
        let (buf, start) = dev.wrap_mmap_range(&self.mmap, lo, hi)?;
        Ok(Window { start, buf })
    }

    /// Ask the OS to read a block's pages into the page cache ahead of use.
    pub fn prefetch_block(&self, layer: usize) {
        let (lo, hi) = self.block_ranges[layer];
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let start = lo & !(page - 1);
        unsafe {
            libc::madvise(
                self.mmap.as_ptr().add(start) as *mut libc::c_void,
                hi - start,
                libc::MADV_WILLNEED,
            );
        }
    }

    /// Buffer and offset for a tensor. Windows are rounded out to whole pages, so a window can
    /// contain the first bytes of a tensor that continues past its end. The window with the most
    /// bytes left after `offset` is the one that holds the whole tensor.
    pub fn locate<'a>(&'a self, extra: &'a [Window], offset: usize) -> (&'a MetalBuffer, usize) {
        self.global_windows
            .iter()
            .chain(extra)
            .filter(|w| offset >= w.start && offset < w.start + w.buf.len())
            .max_by_key(|w| w.start + w.buf.len() - offset)
            .map(|w| (&w.buf, offset - w.start))
            .unwrap_or_else(|| panic!("tensor at file offset {offset} is not covered by a resident window"))
    }
}
