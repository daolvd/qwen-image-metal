use anyhow::{Context, Result, bail, ensure};
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

unsafe extern "C" {
    fn qwen_row_size(kind: u32, columns: i64) -> usize;
}

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_BF16: u32 = 30;

/// Pure-Rust row byte size for all tensor types used by Qwen-Image-2.1 DiT.
pub fn row_size_native(kind: u32, columns: u64) -> Option<u64> {
    let (block_elems, block_bytes): (u64, u64) = match kind {
        GGML_TYPE_F32 => (1, 4),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => (1, 2),
        GGML_TYPE_Q4_K => (256, 144),
        GGML_TYPE_Q6_K => (256, 210),
        _ => return None,
    };
    if columns == 0 || !columns.is_multiple_of(block_elems) {
        return None;
    }
    (columns / block_elems).checked_mul(block_bytes)
}

#[derive(Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug)]
pub struct Gguf {
    pub version: u32,
    pub architecture: Option<String>,
    pub alignment: u64,
    pub data_start: u64,
    pub tensors: Vec<TensorInfo>,
}

const MAX_HEADER: u64 = 128 * 1024 * 1024;

struct Header {
    reader: BufReader<File>,
    len: u64,
}

impl Header {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.reader.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn end(&mut self, bytes: u64) -> Result<u64> {
        let end = self
            .reader
            .stream_position()?
            .checked_add(bytes)
            .context("GGUF header overflow")?;
        ensure!(
            end <= self.len && end <= MAX_HEADER,
            "truncated or oversized GGUF header"
        );
        Ok(end)
    }

    fn skip(&mut self, bytes: u64) -> Result<()> {
        let end = self.end(bytes)?;
        self.reader.seek(SeekFrom::Start(end))?;
        Ok(())
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        ensure!(len <= 1024 * 1024, "GGUF string too long");
        self.end(len)?;
        let mut buf = vec![0; len as usize];
        self.reader.read_exact(&mut buf)?;
        Ok(String::from_utf8(buf)?)
    }

    fn skip_string(&mut self) -> Result<()> {
        let size = self.u64()?;
        self.skip(size)
    }

    fn skip_value(&mut self, kind: u32) -> Result<()> {
        if kind == 8 {
            self.skip_string()
        } else if kind == 9 {
            let inner = self.u32()?;
            let count = self.u64()?;
            if inner == 8 {
                ensure!(count <= MAX_HEADER / 8, "oversized GGUF string array");
                for _ in 0..count {
                    self.skip_string()?;
                }
                Ok(())
            } else {
                self.skip(
                    count
                        .checked_mul(scalar_size(inner)?)
                        .context("GGUF array overflow")?,
                )
            }
        } else {
            self.skip(scalar_size(kind)?)
        }
    }
}

fn scalar_size(kind: u32) -> Result<u64> {
    Ok(match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => bail!("unsupported GGUF metadata type {kind}"),
    })
}

pub fn parse(file: &File) -> Result<Gguf> {
    let mut header = Header {
        reader: BufReader::new(file.try_clone()?),
        len: file.metadata()?.len(),
    };
    header.reader.seek(SeekFrom::Start(0))?;
    ensure!(&header.bytes::<4>()? == b"GGUF", "invalid GGUF signature");
    let version = header.u32()?;
    ensure!(
        (2..=3).contains(&version),
        "unsupported GGUF version {version}"
    );
    let tensor_count = header.u64()?;
    let metadata_count = header.u64()?;
    ensure!(
        tensor_count <= 100_000 && metadata_count <= 100_000,
        "oversized GGUF table"
    );
    let mut architecture = None;
    let mut alignment = 32;
    for _ in 0..metadata_count {
        let key = header.string()?;
        let kind = header.u32()?;
        match key.as_str() {
            "general.architecture" if kind == 8 => architecture = Some(header.string()?),
            "general.alignment" if kind == 4 => alignment = u64::from(header.u32()?),
            _ => header.skip_value(kind)?,
        }
    }
    ensure!(
        alignment.is_power_of_two() && alignment <= 1024 * 1024,
        "invalid GGUF alignment {alignment}"
    );

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    let mut names = HashSet::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = header.string()?;
        ensure!(names.insert(name.clone()), "duplicate tensor {name}");
        let rank = header.u32()?;
        ensure!(
            (1..=4).contains(&rank),
            "invalid dimension count for {name}"
        );
        let dimensions = (0..rank)
            .map(|_| header.u64())
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            dimensions.iter().all(|&d| d > 0 && d <= i64::MAX as u64),
            "invalid dimensions for {name}"
        );
        let kind = header.u32()?;
        let offset = header.u64()?;
        let row = row_size_native(kind, dimensions[0])
            .unwrap_or_else(|| unsafe { qwen_row_size(kind, dimensions[0] as i64) } as u64);
        ensure!(
            row > 0 && offset.is_multiple_of(alignment),
            "invalid tensor type, columns or offset for {name}"
        );
        let bytes = dimensions[1..]
            .iter()
            .try_fold(row, |size, &dim| size.checked_mul(dim))
            .context("GGUF tensor byte count overflow")?;
        tensors.push(TensorInfo {
            name,
            dimensions,
            kind,
            offset,
            bytes,
        });
    }

    let header_end = header.reader.stream_position()?;
    let data_start = header_end
        .checked_add(alignment - 1)
        .context("GGUF alignment overflow")?
        & !(alignment - 1);
    ensure!(data_start <= header.len, "truncated GGUF data");
    tensors.sort_unstable_by_key(|tensor| tensor.offset);
    let mut end = 0;
    for tensor in &tensors {
        ensure!(
            tensor.offset >= end,
            "overlapping GGUF tensor {}",
            tensor.name
        );
        end = tensor
            .offset
            .checked_add(tensor.bytes)
            .context("GGUF tensor offset overflow")?;
        ensure!(
            end <= header.len - data_start,
            "truncated GGUF tensor {}",
            tensor.name
        );
    }

    Ok(Gguf {
        version,
        architecture,
        alignment,
        data_start,
        tensors,
    })
}

pub fn key_name(name: &str) -> &str {
    name.strip_prefix("model.diffusion_model.")
        .or_else(|| name.strip_prefix("diffusion_model."))
        .or_else(|| name.strip_prefix("model.transformer."))
        .or_else(|| name.strip_prefix("transformer."))
        .unwrap_or(name)
}

pub fn inspect(path: &Path, print_tensors: bool) -> Result<()> {
    let file = File::open(path)?;
    let model = parse(&file)?;
    let mut types = BTreeMap::<u32, usize>::new();
    let (mut fused, mut gates, mut projections) = (0, 0, 0);
    for tensor in &model.tensors {
        *types.entry(tensor.kind).or_default() += 1;
        let name = key_name(&tensor.name);
        fused += usize::from(name.ends_with(".img_mlp.gate_up.weight"));
        gates += usize::from(name.ends_with(".img_mlp.gate_layer.weight"));
        projections += usize::from(name.ends_with(".img_mlp.proj.weight"));
        if print_tensors {
            println!(
                "{:>3} {:>12} {:?} {}",
                tensor.kind, tensor.offset, tensor.dimensions, tensor.name
            );
        }
    }
    let layout = match (fused, gates, projections) {
        (32, 0, 0) => "265 (fused)",
        (0, 32, 32) => "297 (split)",
        _ => "other",
    };
    println!(
        "GGUF v{} architecture={} tensors={} alignment={} layout={layout}",
        model.version,
        model.architecture.as_deref().unwrap_or("unknown"),
        model.tensors.len(),
        model.alignment
    );
    println!("gate_up={fused} gate_layer={gates} proj={projections} ggml_types={types:?}");
    Ok(())
}
