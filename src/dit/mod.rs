pub mod bench;
pub mod loader;
pub mod lora;
pub mod params;
pub mod rope;
pub mod runner;
pub mod sampler;

use crate::{
    ffi::Tensor,
    pipeline::Job,
};
use anyhow::Result;

pub fn run_native_dit(
    job: &Job,
    conditioning: &[Tensor],
    reference: Option<&Tensor>,
) -> Result<Tensor> {
    let engine = runner::QwenDitEngine::load(&job.models.dit, job.models.lora.as_deref())?;
    engine.run(job, conditioning, reference)
}
