use crate::{
    cache,
    gguf::{self, TensorInfo},
    memory,
};
use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use safetensors::tensor::{Dtype, Metadata, TensorInfo as SafeTensorInfo};
use std::{
    collections::{BTreeMap, HashMap},
    ffi::c_void,
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

const MAX_MATRIX_BYTES: usize = 64 * 1024 * 1024;

unsafe extern "C" {
    fn qwen_dequantize_row(kind: u32, source: *const c_void, dest: *mut f32, columns: i64) -> bool;
    fn qwen_quantize_rows(
        kind: u32,
        source: *const f32,
        dest: *mut c_void,
        rows: i64,
        columns: i64,
    ) -> bool;
    fn qwen_lora_add(
        weights: *mut f32,
        up: *const f32,
        down: *const f32,
        rows: i32,
        columns: i32,
        rank: i32,
        scale: f32,
    );
}

struct Adapter {
    file: File,
    start: u64,
    metadata: Metadata,
    alpha: Option<f32>,
}

impl Adapter {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut header_len = [0u8; 8];
        file.read_exact_at(&mut header_len, 0)?;
        let header_len = u64::from_le_bytes(header_len);
        ensure!(
            header_len <= 16 * 1024 * 1024 && header_len + 8 <= len,
            "invalid LoRA header length"
        );
        // Map just the metadata. Tensor data is streamed using positioned reads.
        let header = unsafe {
            memmap2::MmapOptions::new()
                .len(header_len as usize + 8)
                .map(&file)?
        };
        let metadata: Metadata = serde_json::from_slice(&header[8..])?;
        let alpha = metadata
            .metadata()
            .as_ref()
            .filter(|values| !values.contains_key("baked_scale"))
            .and_then(|values| values.get("alpha"))
            .map(|value| -> Result<f32> {
                let value: f32 = value.parse().context("invalid LoRA metadata alpha")?;
                ensure!(
                    value.is_finite() && value >= 0.0,
                    "invalid LoRA metadata alpha"
                );
                Ok(value)
            })
            .transpose()?;
        let start = 8 + header_len;
        ensure!(
            metadata.data_len() as u64 == len - start,
            "incorrect LoRA data length"
        );
        Ok(Self {
            file,
            start,
            metadata,
            alpha,
        })
    }

    fn scalar(&self, tensor: &SafeTensorInfo) -> Result<f32> {
        let values = self.read(tensor)?;
        ensure!(
            values.len() == 1,
            "LoRA alpha and scale tensors must be scalar"
        );
        Ok(values[0])
    }

    fn read(&self, tensor: &SafeTensorInfo) -> Result<Vec<f32>> {
        let count = tensor.data_offsets.1 - tensor.data_offsets.0;
        ensure!(
            count <= MAX_MATRIX_BYTES,
            "LoRA matrix exceeds supported size"
        );
        let mut data = vec![0; count];
        self.file
            .read_exact_at(&mut data, self.start + tensor.data_offsets.0 as u64)?;
        let floats: Vec<_> = match tensor.dtype {
            Dtype::F32 => data
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect(),
            Dtype::F16 => data
                .chunks_exact(2)
                .map(|v| f16::from_le_bytes(v.try_into().unwrap()).to_f32())
                .collect(),
            Dtype::BF16 => data
                .chunks_exact(2)
                .map(|v| bf16::from_le_bytes(v.try_into().unwrap()).to_f32())
                .collect(),
            other => bail!("unsupported LoRA dtype {other:?}"),
        };
        ensure!(
            floats.iter().all(|value| value.is_finite()),
            "non-finite LoRA value"
        );
        Ok(floats)
    }
}

pub fn fp16(path: &Path, cache_dir: &Path) -> Result<PathBuf> {
    let adapter = Adapter::open(path).with_context(|| format!("open LoRA {}", path.display()))?;
    let tensors = adapter.metadata.tensors();
    ensure!(!tensors.is_empty(), "empty LoRA");
    if !tensors
        .values()
        .any(|tensor| matches!(tensor.dtype, Dtype::F32 | Dtype::BF16))
    {
        return Ok(path.to_owned());
    }

    let directory = cache_dir.join("lora");
    fs::create_dir_all(&directory)?;
    let id = cache::identity(path)?;
    let output = directory.join(format!(
        "{}.safetensors",
        cache::key(&[b"lora-fp16-v2", &id])
    ));
    if output.is_file() && Adapter::open(&output).is_ok() {
        return Ok(output);
    }

    let mut offset: usize = 0;
    let keys = adapter.metadata.offset_keys();
    let mut mapped = Vec::with_capacity(keys.len());
    for name in &keys {
        let input = tensors[name];
        let old_size = input.data_offsets.1 - input.data_offsets.0;
        let (dtype, size) = match input.dtype {
            Dtype::F32 => (Dtype::F16, old_size / 2),
            Dtype::BF16 => (Dtype::F16, old_size),
            dtype => (dtype, old_size),
        };
        // Keep scalar coefficients at their source precision.
        let (dtype, size) = if name.ends_with(".alpha") || name.ends_with(".scale") {
            (input.dtype, old_size)
        } else {
            (dtype, size)
        };
        let end = offset
            .checked_add(size)
            .context("FP16 LoRA data size overflow")?;
        mapped.push((
            name.clone(),
            SafeTensorInfo {
                dtype,
                shape: input.shape.clone(),
                data_offsets: (offset, end),
            },
        ));
        offset = end;
    }
    let metadata = Metadata::new(adapter.metadata.metadata().clone(), mapped)?;
    let mut header = serde_json::to_vec(&metadata)?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut temporary = tempfile::NamedTempFile::new_in(directory)?;
    {
        let mut writer = BufWriter::new(temporary.as_file_mut());
        writer.write_all(&(header.len() as u64).to_le_bytes())?;
        writer.write_all(&header)?;
        for name in &keys {
            let input = tensors[name];
            if input.dtype == metadata.info(name).context("missing FP16 mapping")?.dtype {
                let start = adapter.start + input.data_offsets.0 as u64;
                let size = (input.data_offsets.1 - input.data_offsets.0) as u64;
                copy_range(&adapter.file, start, size, &mut writer)?;
            } else {
                for value in adapter.read(input)? {
                    let half = f16::from_f32(value);
                    ensure!(half.is_finite(), "LoRA tensor {name} exceeds FP16 range");
                    writer.write_all(&half.to_le_bytes())?;
                }
            }
        }
        writer.flush()?;
    }
    ensure!(
        cache::identity(path)? == id,
        "LoRA changed during FP16 conversion"
    );
    temporary
        .persist(&output)
        .with_context(|| format!("publish {}", output.display()))?;
    eprintln!("[LORA] FP16 {} tensors, {} bytes", keys.len(), offset);
    Ok(output)
}

#[derive(Default)]
struct Parts<'a> {
    down: Option<&'a SafeTensorInfo>,
    up: Option<&'a SafeTensorInfo>,
    alpha: Option<&'a SafeTensorInfo>,
    scale: Option<&'a SafeTensorInfo>,
}

#[derive(Clone, Copy)]
struct Pair<'a> {
    down: &'a SafeTensorInfo,
    up: &'a SafeTensorInfo,
    alpha: Option<&'a SafeTensorInfo>,
    scale: Option<&'a SafeTensorInfo>,
}

impl<'a> Parts<'a> {
    fn pair(&self, name: &str) -> Result<Pair<'a>> {
        let down = self
            .down
            .with_context(|| format!("missing LoRA A for {name}"))?;
        let up = self
            .up
            .with_context(|| format!("missing LoRA B for {name}"))?;
        ensure!(
            down.shape.len() == 2
                && up.shape.len() == 2
                && down.shape[0] > 0
                && down.shape[0] == up.shape[1],
            "invalid LoRA matrix shape for {name}"
        );
        Ok(Pair {
            down,
            up,
            alpha: self.alpha,
            scale: self.scale,
        })
    }
}

struct Patch<'a> {
    pair: Pair<'a>,
    source_start: usize,
    target_start: usize,
    rows: usize,
}

type Patches<'a> = BTreeMap<usize, Vec<Patch<'a>>>;

fn tensor_names(tensors: &[TensorInfo]) -> Result<HashMap<&str, usize>> {
    let mut names = HashMap::new();
    for (index, tensor) in tensors.iter().enumerate() {
        let name = gguf::key_name(&tensor.name);
        let name = name.strip_suffix(".weight").unwrap_or(name);
        ensure!(
            names.insert(name, index).is_none(),
            "ambiguous normalized GGUF name {name}"
        );
    }
    Ok(names)
}

fn matrix(tensors: &[TensorInfo], index: usize) -> Result<(usize, usize)> {
    let tensor = &tensors[index];
    ensure!(
        tensor.dimensions.len() == 2,
        "LoRA target {} is not a matrix",
        tensor.name
    );
    Ok((
        usize::try_from(tensor.dimensions[0])?,
        usize::try_from(tensor.dimensions[1])?,
    ))
}

fn map_patches<'a>(adapter: &'a Adapter, tensors: &[TensorInfo]) -> Result<Patches<'a>> {
    let names = tensor_names(tensors)?;
    let mut pairs = BTreeMap::<String, Parts>::new();
    for (key, tensor) in adapter.metadata.tensors() {
        let key = gguf::key_name(&key);
        let (name, part) = key
            .strip_suffix(".lora_A.weight")
            .map(|name| (name, 0))
            .or_else(|| key.strip_suffix(".lora_B.weight").map(|name| (name, 1)))
            .or_else(|| key.strip_suffix(".lora_down.weight").map(|name| (name, 0)))
            .or_else(|| key.strip_suffix(".lora_up.weight").map(|name| (name, 1)))
            .or_else(|| key.strip_suffix(".alpha").map(|name| (name, 2)))
            .or_else(|| key.strip_suffix(".scale").map(|name| (name, 3)))
            .with_context(|| format!("unmatched LoRA key {key}"))?;
        let pair = pairs.entry(name.into()).or_default();
        let slot = match part {
            0 => &mut pair.down,
            1 => &mut pair.up,
            2 => &mut pair.alpha,
            _ => &mut pair.scale,
        };
        ensure!(
            slot.replace(tensor).is_none(),
            "duplicate LoRA part for {name}"
        );
    }
    ensure!(!pairs.is_empty(), "no LoRA matrix pairs");

    let mut patches = BTreeMap::<usize, Vec<Patch>>::new();
    for (name, parts) in &pairs {
        let pair = parts.pair(name)?;
        let columns = pair.down.shape[1];
        let rows = pair.up.shape[0];
        if let Some(&target) = names.get(name.as_str()) {
            ensure!(
                (columns, rows) == matrix(tensors, target)?,
                "shape mismatch for {name}"
            );
            patches.entry(target).or_default().push(Patch {
                pair,
                source_start: 0,
                target_start: 0,
                rows,
            });
        } else if let Some(prefix) = name.strip_suffix(".img_mlp.gate_up") {
            let gate = *names
                .get(format!("{prefix}.img_mlp.gate_layer").as_str())
                .with_context(|| format!("unmatched fused LoRA gate {name}"))?;
            let up = *names
                .get(format!("{prefix}.img_mlp.proj").as_str())
                .with_context(|| format!("unmatched fused LoRA projection {name}"))?;
            let (gate_columns, gate_rows) = matrix(tensors, gate)?;
            let (up_columns, up_rows) = matrix(tensors, up)?;
            ensure!(
                columns == gate_columns && columns == up_columns && rows == gate_rows + up_rows,
                "split gate shape mismatch for {name}"
            );
            patches.entry(gate).or_default().push(Patch {
                pair,
                source_start: 0,
                target_start: 0,
                rows: gate_rows,
            });
            patches.entry(up).or_default().push(Patch {
                pair,
                source_start: gate_rows,
                target_start: 0,
                rows: up_rows,
            });
        } else {
            let (prefix, projection) = name
                .strip_suffix(".img_mlp.gate_layer")
                .map(|name| (name, false))
                .or_else(|| name.strip_suffix(".img_mlp.proj").map(|name| (name, true)))
                .with_context(|| format!("unmatched LoRA matrix {name}"))?;
            let target = *names
                .get(format!("{prefix}.img_mlp.gate_up").as_str())
                .with_context(|| format!("unmatched split LoRA matrix {name}"))?;
            let (target_columns, target_rows) = matrix(tensors, target)?;
            ensure!(
                columns == target_columns && rows.checked_mul(2) == Some(target_rows),
                "fused gate shape mismatch for {name}"
            );
            patches.entry(target).or_default().push(Patch {
                pair,
                source_start: 0,
                target_start: if projection { rows } else { 0 },
                rows,
            });
        }
    }
    for (index, updates) in &mut patches {
        updates.sort_by_key(|patch| patch.target_start);
        ensure!(
            updates
                .windows(2)
                .all(|two| two[0].target_start + two[0].rows <= two[1].target_start),
            "overlapping LoRA updates to {}",
            tensors[*index].name
        );
    }
    Ok(patches)
}

fn copy_range(file: &File, start: u64, bytes: u64, writer: &mut impl Write) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let mut reader = BufReader::with_capacity(256 * 1024, file.try_clone()?);
    reader.seek(SeekFrom::Start(start))?;
    let copied = std::io::copy(&mut reader.take(bytes), writer)?;
    ensure!(
        copied == bytes,
        "source file changed or truncated during copy"
    );
    Ok(())
}

fn apply_patch(
    file: &File,
    writer: &mut impl Write,
    adapter: &Adapter,
    tensor: &TensorInfo,
    start: u64,
    row_bytes: usize,
    patch: &Patch<'_>,
) -> Result<()> {
    let down = adapter.read(patch.pair.down)?;
    let up = adapter.read(patch.pair.up)?;
    let rank = patch.pair.down.shape[0];
    let columns = patch.pair.down.shape[1];
    let alpha = patch
        .pair
        .alpha
        .map(|tensor| adapter.scalar(tensor))
        .transpose()?;
    let scale = if let Some(tensor) = patch.pair.scale {
        adapter.scalar(tensor)?
    } else {
        alpha
            .or(adapter.alpha)
            .map_or(1.0, |value| value / rank as f32)
    };
    let per_chunk = ((4 * 1024 * 1024) / (columns * 4))
        .clamp(1, 256)
        .min(patch.rows);
    let mut serialized = vec![0; row_bytes * per_chunk];
    let mut weights = vec![0.0; columns * per_chunk];
    let columns_i32 = i32::try_from(columns)?;
    let rank_i32 = i32::try_from(rank)?;
    for index in (0..patch.rows).step_by(per_chunk) {
        let rows = (patch.rows - index).min(per_chunk);
        let block = &mut serialized[..row_bytes * rows];
        let offset = start + ((patch.target_start + index) * row_bytes) as u64;
        file.read_exact_at(block, offset)?;
        for (raw, floats) in block
            .chunks_exact(row_bytes)
            .zip(weights.chunks_exact_mut(columns))
        {
            let converted = unsafe {
                qwen_dequantize_row(
                    tensor.kind,
                    raw.as_ptr().cast(),
                    floats.as_mut_ptr(),
                    columns as i64,
                )
            };
            ensure!(
                converted,
                "cannot dequantize {} type {}",
                tensor.name,
                tensor.kind
            );
        }
        unsafe {
            qwen_lora_add(
                weights.as_mut_ptr(),
                up[(patch.source_start + index) * rank..].as_ptr(),
                down.as_ptr(),
                rows as i32,
                columns_i32,
                rank_i32,
                scale,
            );
        }
        ensure!(
            weights[..rows * columns]
                .iter()
                .all(|value| value.is_finite()),
            "non-finite merged tensor {}",
            tensor.name
        );
        let converted = unsafe {
            qwen_quantize_rows(
                tensor.kind,
                weights.as_ptr(),
                block.as_mut_ptr().cast(),
                rows as i64,
                columns as i64,
            )
        };
        ensure!(
            converted,
            "cannot requantize {} type {}",
            tensor.name,
            tensor.kind
        );
        writer.write_all(block)?;
    }
    Ok(())
}

fn bake_inner(base: &Path, lora: &Path, output: &Path) -> Result<()> {
    ensure!(
        !output.exists(),
        "output already exists: {}",
        output.display()
    );
    let file = File::open(base)?;
    let model = gguf::parse(&file)?;
    let adapter = Adapter::open(lora)?;
    let patches = map_patches(&adapter, &model.tensors)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
    let base_len = file.metadata()?.len();
    {
        let mut writer = BufWriter::with_capacity(512 * 1024, temporary.as_file_mut());
        let mut cursor = 0;
        for (index, patches) in &patches {
            let tensor = &model.tensors[*index];
            let (_, rows) = matrix(&model.tensors, *index)?;
            let row_bytes = usize::try_from(tensor.bytes / rows as u64)?;
            let start = model.data_start + tensor.offset;
            for patch in patches {
                let patch_start = start + (patch.target_start * row_bytes) as u64;
                copy_range(&file, cursor, patch_start - cursor, &mut writer)?;
                apply_patch(
                    &file,
                    &mut writer,
                    &adapter,
                    tensor,
                    start,
                    row_bytes,
                    patch,
                )?;
                cursor = patch_start + (patch.rows * row_bytes) as u64;
            }
        }
        copy_range(&file, cursor, base_len - cursor, &mut writer)?;
        writer.flush()?;
    }
    temporary.as_file().sync_all()?;
    gguf::parse(temporary.as_file()).context("verify baked GGUF")?;
    temporary
        .persist_noclobber(output)
        .with_context(|| format!("publish {}", output.display()))?;
    println!(
        "Baked {} LoRA tensors into {} GGUF tensors | unmatched_lora_keys=0 | {}",
        adapter.metadata.offset_keys().len(),
        patches.len(),
        output.display()
    );
    Ok(())
}

pub fn bake(base: &Path, lora: &Path, output: &Path) -> Result<()> {
    memory::with_metal_pool("bake-lora", || bake_inner(base, lora, output))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_gguf(path: &Path, targets: &[(&str, u64)]) -> Result<()> {
        let mut header = Vec::new();
        header.extend(b"GGUF");
        header.extend(3u32.to_le_bytes());
        header.extend((targets.len() as u64).to_le_bytes());
        header.extend(0u64.to_le_bytes());
        for (index, (name, rows)) in targets.iter().enumerate() {
            header.extend((name.len() as u64).to_le_bytes());
            header.extend(name.as_bytes());
            header.extend(2u32.to_le_bytes());
            header.extend(2u64.to_le_bytes());
            header.extend(rows.to_le_bytes());
            header.extend(0u32.to_le_bytes());
            header.extend((index as u64 * 32).to_le_bytes());
        }
        header.resize(header.len().next_multiple_of(32), 0);
        for (name, _) in targets {
            header.extend(if *name == "kept" { [0x43; 32] } else { [0; 32] });
        }
        fs::write(path, header)?;
        Ok(())
    }

    fn write_lora(path: &Path, layers: &[(&str, &[f32])], alpha: Option<&str>) -> Result<()> {
        let mut tensors = Vec::new();
        let mut data = Vec::<u8>::new();
        for (name, up) in layers {
            for (suffix, shape, values) in [
                ("A", vec![1, 2], &[1.0f32, 2.0][..]),
                ("B", vec![up.len(), 1], *up),
            ] {
                let start = data.len();
                data.extend(values.iter().flat_map(|value| value.to_le_bytes()));
                tensors.push((
                    format!("{name}.lora_{suffix}.weight"),
                    SafeTensorInfo {
                        dtype: Dtype::F32,
                        shape,
                        data_offsets: (start, data.len()),
                    },
                ));
            }
        }
        let metadata = alpha.map(|value| HashMap::from([("alpha".into(), value.into())]));
        let mut header = serde_json::to_vec(&Metadata::new(metadata, tensors)?)?;
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = File::create(path)?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        file.write_all(&data)?;
        Ok(())
    }

    #[test]
    fn gate_layouts_merge_in_both_directions() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let gate = "transformer_blocks.0.img_mlp.gate_layer";
        let up = "transformer_blocks.0.img_mlp.proj";
        let fused = "transformer_blocks.0.img_mlp.gate_up";
        let gate_weight = format!("{gate}.weight");
        let up_weight = format!("{up}.weight");
        let fused_weight = format!("{fused}.weight");
        for fused_target in [false, true] {
            let base = dir.path().join(format!("{fused_target}.gguf"));
            let lora = dir.path().join(format!("{fused_target}.safetensors"));
            let out = dir.path().join(format!("{fused_target}-merged.gguf"));
            if fused_target {
                write_gguf(&base, &[(&fused_weight, 4), ("kept", 2)])?;
                write_lora(&lora, &[(gate, &[3.0, 4.0]), (up, &[5.0, 6.0])], None)?;
            } else {
                write_gguf(&base, &[(&gate_weight, 2), (&up_weight, 2), ("kept", 2)])?;
                write_lora(&lora, &[(fused, &[6.0, 8.0, 10.0, 12.0])], Some("0.5"))?;
            }
            bake_inner(&base, &lora, &out)?;
            let mut file = File::open(out)?;
            let parsed = gguf::parse(&file)?;
            file.seek(SeekFrom::Start(parsed.data_start))?;
            let mut merged = Vec::new();
            file.read_to_end(&mut merged)?;
            let expected: Vec<_> = [3.0f32, 6.0, 4.0, 8.0, 5.0, 10.0, 6.0, 12.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            if fused_target {
                assert_eq!(merged[..32], expected);
            } else {
                assert_eq!(merged[..16], expected[..16]);
                assert_eq!(merged[32..48], expected[16..]);
            }
            assert_eq!(merged[merged.len() - 32..], [0x43; 32]);
        }
        Ok(())
    }

    #[test]
    fn rejects_an_unmatched_adapter_before_publishing() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base = dir.path().join("base.gguf");
        let lora = dir.path().join("adapter.safetensors");
        let out = dir.path().join("merged.gguf");
        write_gguf(&base, &[("matched.weight", 2)])?;
        write_lora(
            &lora,
            &[("matched", &[1.0, 2.0]), ("missing", &[3.0, 4.0])],
            None,
        )?;
        let error = bake_inner(&base, &lora, &out).unwrap_err();
        assert!(error.to_string().contains("unmatched LoRA matrix missing"));
        assert!(!out.exists());
        Ok(())
    }
}
