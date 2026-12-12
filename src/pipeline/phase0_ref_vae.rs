use super::{Job, one, path_literal};
use crate::ffi::{self, Component, Input, Tensor, U8};
use anyhow::{Context, Result, ensure};
use image::{ImageReader, RgbaImage, imageops::FilterType};

pub const VISION_CAP: u32 = 512;
const REFERENCE_ALIGNMENT: u32 = 32;

fn fitted(image: &RgbaImage, area: u64) -> Tensor {
    let factor = REFERENCE_ALIGNMENT;
    let (original_width, original_height) = image.dimensions();
    let original_area = u64::from(original_width) * u64::from(original_height);
    let scale = (area as f64 / original_area as f64).sqrt().min(1.0);
    let align =
        |dimension: u32| ((f64::from(dimension) * scale / f64::from(factor)).floor() as u32).max(1);
    let max_units = (area / u64::from(factor).pow(2)) as u32;
    let mut width = align(original_width);
    let mut height = align(original_height);
    if width >= height {
        width = width.min(max_units / height);
    } else {
        height = height.min(max_units / width);
    }
    let (width, height) = (width * factor, height * factor);
    let resized = image::imageops::resize(image, width, height, FilterType::Triangle);
    Tensor {
        kind: U8,
        shape: vec![4, width.into(), height.into()],
        data: resized.into_raw(),
    }
}

pub fn reference(job: &Job) -> Result<Tensor> {
    let path = job
        .reference
        .as_ref()
        .context("edit requires a reference image")?;
    let mut reader = ImageReader::open(path)?.with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    let image = reader.decode()?.into_rgba8();
    ensure!(
        image.width() > 0 && image.height() > 0,
        "reference image is empty"
    );
    // Qwen Image 2.1 aligns vision tokens with patches in the VAE latent.
    // Fit both inputs on the same 32-pixel grid before either runner sees them.
    let area = (u64::from(job.width) * u64::from(job.height)).min(u64::from(VISION_CAP).pow(2));
    Ok(fitted(&image, area))
}

pub fn run(job: &Job) -> Result<Tensor> {
    let pixels = reference(job)?;
    let source = format!(
        r#"
fn main(pixels) {{
    vae = load_vae({vae}, family = "qwen_image_2_1")
    rng = make_rng("cuda", seed = {seed})
    latent = vae_encode(vae, image::to_f32(pixels, channels = 4), rng = rng)
    return {{latent = vae_to_dit_latents(vae, latent)}}
}}
"#,
        seed = job.seed,
        vae = path_literal(&job.models.vae)?
    );
    one(ffi::run(
        Component::Vae,
        &source,
        &[("pixels", Input::Tensor(&pixels))],
        &["latent"],
    )?)
}
