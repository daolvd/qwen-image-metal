use super::{Job, one, path_literal};
use crate::ffi::{self, Component, Input, Tensor};
use anyhow::{Context, Result, ensure};
use image::{
    ImageEncoder,
    codecs::png::{CompressionType, FilterType, PngEncoder},
};
use std::{
    io::{BufWriter, Write},
    path::Path,
};

pub fn decode(job: &Job, latent: &Tensor) -> Result<Tensor> {
    let native_attention = job.models.tiny_vae.is_none()
        && std::env::var_os("QWEN_VAE_ATTENTION").is_some_and(|v| v == "on");
    let flash = if native_attention { "on" } else { "auto" };
    let load = match &job.models.tiny_vae {
        Some(weights) => format!(
            "load_tae({}, family = \"qwen_image_2_1\", decode_only = true)",
            path_literal(weights)?
        ),
        None => format!(
            "load_vae({}, family = \"qwen_image_2_1\", flash_attn_mode = \"{flash}\")",
            path_literal(&job.models.vae)?
        ),
    };
    let source = format!(
        r#"
fn main(latent) {{
    vae = {load}
    pixels = vae_decode(vae, dit_to_vae_latents(vae, latent), dtype = "f32")
    return {{pixels = pixels}}
}}
"#
    );
    one(ffi::run(
        Component::VaeDecode { native_attention },
        &source,
        &[("latent", Input::Tensor(latent))],
        &["pixels"],
    )?)
}

pub fn save(job: &Job, pixels: Tensor) -> Result<()> {
    let (width, height) = (job.width, job.height);
    ensure!(
        pixels.shape == [width.into(), height.into(), 4, 1],
        "expected {width}×{height} RGBA pixels, got {:?}",
        pixels.shape
    );
    let count = (width * height) as usize;
    let stride = if job.png16 { 2 } else { 1 };
    let mut data = vec![0u8; count * 4 * stride];
    let mut alpha_min = 1.0f32;
    let mut alpha_max = 0.0f32;
    for (index, value) in pixels.f32_values()?.enumerate() {
        ensure!(value.is_finite(), "VAE produced non-finite pixels");
        let value = value.clamp(0.0, 1.0);
        let channel = index / count;
        let offset = (index % count * 4 + channel) * stride;
        if channel == 3 {
            alpha_min = alpha_min.min(value);
            alpha_max = alpha_max.max(value);
        }
        if job.png16 {
            data[offset..offset + 2]
                .copy_from_slice(&((value * 65535.0).round() as u16).to_ne_bytes());
        } else {
            data[offset] = (value * 255.0).round() as u8;
        }
    }
    let parent = job
        .out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    let mut writer = BufWriter::new(temp.as_file_mut());
    let color = if job.png16 {
        image::ExtendedColorType::Rgba16
    } else {
        image::ExtendedColorType::Rgba8
    };
    PngEncoder::new_with_quality(&mut writer, CompressionType::Fast, FilterType::Adaptive)
        .write_image(&data, width, height, color)?;
    writer.flush()?;
    drop(writer);
    temp.persist(&job.out)
        .with_context(|| format!("save {}", job.out.display()))?;
    eprintln!(
        "PNG {}×{} RGBA{} alpha {:.4}–{:.4} {}",
        width,
        height,
        stride * 8,
        alpha_min,
        alpha_max,
        job.out.display()
    );
    Ok(())
}
