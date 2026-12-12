use crate::ffi::{F32, I32, Tensor, U8, element_count};
use anyhow::{Context, Result, ensure};
use half::f16;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    os::unix::fs::MetadataExt,
    path::Path,
};

const MAGIC: &[u8; 8] = b"QOMBLB02";
const MAX_BLOB: u64 = 128 * 1024 * 1024;

pub fn identity(path: &Path) -> Result<[u8; 32]> {
    let canonical = path.canonicalize()?;
    let stat = canonical.metadata()?;
    let mut hash = blake3::Hasher::new();
    hash.update(canonical.as_os_str().as_encoded_bytes());
    for number in [
        stat.dev(),
        stat.ino(),
        stat.size(),
        stat.mtime() as u64,
        stat.mtime_nsec() as u64,
        stat.ctime() as u64,
        stat.ctime_nsec() as u64,
    ] {
        hash.update(&number.to_le_bytes());
    }
    Ok(*hash.finalize().as_bytes())
}

pub fn reference_hash(path: &Path) -> Result<[u8; 32]> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut hash = Sha256::new();
    std::io::copy(&mut reader, &mut hash)?;
    Ok(hash.finalize().into())
}

pub fn key(fields: &[&[u8]]) -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(b"qwen-omni-metal conditioning v2");
    for field in fields {
        hash.update(&(field.len() as u64).to_le_bytes());
        hash.update(field);
    }
    hash.finalize().to_hex().to_string()
}

pub fn write(path: &Path, tensors: &[Tensor], compact: bool) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut writer = BufWriter::new(temp.as_file_mut());
        writer.write_all(MAGIC)?;
        writer.write_all(&[u8::try_from(tensors.len())?])?;
        for tensor in tensors {
            tensor.validate()?;
            let encode_half = compact && tensor.kind == F32;
            writer.write_all(&[
                if encode_half { 16 } else { tensor.kind as u8 },
                tensor.shape.len() as u8,
            ])?;
            for dim in &tensor.shape {
                writer.write_all(&dim.to_le_bytes())?;
            }
            if encode_half {
                for value in tensor.f32_values()? {
                    let half = f16::from_f32(value);
                    ensure!(
                        half.is_finite(),
                        "conditioning value cannot be represented as FP16"
                    );
                    writer.write_all(&half.to_le_bytes())?;
                }
            } else {
                writer.write_all(&tensor.data)?;
            }
        }
        writer.flush()?;
    }
    temp.persist(path)
        .with_context(|| format!("publish {}", path.display()))?;
    Ok(())
}

fn fixed<const N: usize>(reader: &mut impl Read) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}

pub fn read(path: &Path, expected: usize) -> Result<Vec<Tensor>> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    ensure!(len <= MAX_BLOB, "phase blob exceeds size limit");
    let mut reader = BufReader::new(file);
    ensure!(
        &fixed::<8>(&mut reader)? == MAGIC,
        "invalid phase blob signature"
    );
    let [count] = fixed(&mut reader)?;
    ensure!(
        usize::from(count) == expected,
        "unexpected phase tensor count"
    );
    let mut remaining = len.checked_sub(9).context("truncated phase blob")?;
    let mut tensors = Vec::with_capacity(expected);
    for _ in 0..count {
        let [kind, rank] = fixed(&mut reader)?;
        ensure!((1..=8).contains(&rank), "invalid phase tensor rank");
        let shape = (0..rank)
            .map(|_| Ok(i64::from_le_bytes(fixed(&mut reader)?)))
            .collect::<Result<Vec<_>>>()?;
        let item_size = match i32::from(kind) {
            U8 => 1,
            F32 | I32 => 4,
            16 => 2,
            kind => anyhow::bail!("unsupported phase tensor type {kind}"),
        };
        let size = element_count(&shape)?
            .checked_mul(item_size)
            .context("phase tensor size overflow")?;
        remaining = remaining
            .checked_sub(2 + 8 * u64::from(rank) + size as u64)
            .context("truncated phase tensor")?;
        let mut data = vec![0; size];
        reader.read_exact(&mut data)?;
        let tensor = if kind == 16 {
            Tensor::from_f32(
                shape,
                data.chunks_exact(2)
                    .map(|v| f16::from_le_bytes(v.try_into().unwrap()).to_f32()),
            )
        } else {
            Tensor {
                kind: kind.into(),
                shape,
                data,
            }
        };
        tensors.push(tensor);
    }
    ensure!(remaining == 0, "unexpected trailing phase data");
    Ok(tensors)
}
