mod phase0_ref_vae;
mod phase1_encode;
mod phase2_denoise;
mod phase3_vae;

use crate::{
    cache,
    ffi::{self, Tensor},
    lora_baker,
    memory::{self, PhaseMemory},
};
use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::{
    cell::Cell,
    fs::File,
    io::BufReader,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize, ValueEnum)]
pub enum Preset {
    #[default]
    Turbo4,
    Turbo8,
    Quality35,
}

impl Preset {
    pub fn steps(self) -> u32 {
        match self {
            Self::Turbo4 => 4,
            Self::Turbo8 => 8,
            Self::Quality35 => 35,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize, ValueEnum)]
pub enum Isolation {
    Auto,
    InProcess,
    #[default]
    Workers,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Models {
    pub dit: PathBuf,
    pub llm: PathBuf,
    pub mmproj: PathBuf,
    pub vae: PathBuf,
    pub tiny_vae: Option<PathBuf>,
    pub lora: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Job {
    pub models: Models,
    pub prompt: String,
    pub reference: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub seed: i64,
    pub preset: Preset,
    pub out: PathBuf,
    pub png16: bool,
    pub no_cache: bool,
    pub cache_dir: PathBuf,
    pub isolation: Isolation,
    pub verbose: bool,
}

impl Job {
    fn negative_prompt(&self) -> Option<&'static str> {
        (self.preset == Preset::Quality35).then_some(" ")
    }

    fn condition_count(&self) -> usize {
        if self.negative_prompt().is_some() {
            4
        } else {
            2
        }
    }

    fn cache_path(&self) -> Result<PathBuf> {
        let llm = cache::identity(&self.models.llm).context("identify text encoder")?;
        let vision = self
            .reference
            .as_ref()
            .map(|_| cache::identity(&self.models.mmproj))
            .transpose()?;
        let reference = self
            .reference
            .as_ref()
            .map(|path| cache::reference_hash(path))
            .transpose()?;
        let mode = if reference.is_some() {
            b"edit-aligned-v2".as_slice()
        } else {
            b"txt2img".as_slice()
        };
        let key = cache::key(&[
            &llm,
            vision.as_ref().map(|v| v.as_slice()).unwrap_or_default(),
            self.prompt.as_bytes(),
            self.negative_prompt().unwrap_or_default().as_bytes(),
            reference.as_ref().map(|v| v.as_slice()).unwrap_or_default(),
            mode,
            &self.width.to_le_bytes(),
            &self.height.to_le_bytes(),
            &phase0_ref_vae::VISION_CAP.to_le_bytes(),
        ]);
        Ok(self.cache_dir.join("embeds").join(format!("{key}.bin")))
    }

    fn validate(&self) -> Result<()> {
        for size in [self.width, self.height] {
            ensure!(
                (32..=2048).contains(&size) && size.is_multiple_of(32),
                "width and height must be multiples of 32 between 32 and 2048"
            );
        }
        ensure!(!self.prompt.trim().is_empty(), "prompt must not be empty");
        ensure!(self.seed >= 0, "seed must be nonnegative");
        let full_vae = (self.models.tiny_vae.is_none() || self.reference.is_some())
            .then_some(&self.models.vae);
        for path in [&self.models.dit, &self.models.llm]
            .into_iter()
            .chain(full_vae)
            .chain(self.models.tiny_vae.iter())
            .chain(self.models.lora.iter())
            .chain(self.reference.iter())
            .chain(self.reference.iter().map(|_| &self.models.mmproj))
        {
            ensure!(path.is_file(), "missing input {}", path.display());
            dgl_path(path)?;
            if self.out.exists() {
                let input = path.canonicalize()?;
                ensure!(
                    input != self.out.canonicalize()?,
                    "output would overwrite input {}",
                    path.display()
                );
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Phase {
    Phase0,
    Phase1,
    Phase2,
    Phase3,
}

impl Phase {
    fn name(self) -> &'static str {
        match self {
            Self::Phase0 => "phase0",
            Self::Phase1 => "phase1",
            Self::Phase2 => "phase2",
            Self::Phase3 => "phase3",
        }
    }

    fn output_count(self, job: &Job) -> usize {
        match self {
            Self::Phase1 => job.condition_count(),
            _ => 1,
        }
    }

    fn execute(self, job: &Job, inputs: &[Tensor]) -> Result<(Vec<Tensor>, PhaseMemory)> {
        memory::with_metal_pool(self.name(), || match self {
            Self::Phase0 => Ok(vec![phase0_ref_vae::run(job)?]),
            Self::Phase1 => phase1_encode::run(job),
            Self::Phase2 => Ok(vec![phase2_denoise::run(
                job,
                &inputs[..job.condition_count()],
                inputs.get(job.condition_count()),
            )?]),
            Self::Phase3 => Ok(vec![phase3_vae::decode(
                job,
                inputs.first().context("missing denoised latent")?,
            )?]),
        })
    }

    fn input_count(self, job: &Job) -> usize {
        match self {
            Self::Phase0 | Self::Phase1 => 0,
            Self::Phase2 => job.condition_count() + usize::from(job.reference.is_some()),
            Self::Phase3 => 1,
        }
    }
}

pub fn dgl_path(path: &Path) -> Result<&str> {
    path.to_str()
        .with_context(|| format!("path is not UTF-8: {}", path.display()))
}

fn path_literal(path: &Path) -> Result<String> {
    Ok(serde_json::to_string(dgl_path(path)?)?)
}

fn one(mut values: Vec<Tensor>) -> Result<Tensor> {
    ensure!(values.len() == 1, "expected one phase output");
    Ok(values.pop().unwrap())
}

struct Pipeline<'a> {
    job: &'a Job,
    worker_dir: Option<tempfile::TempDir>,
    peaks: Cell<(u64, u64)>,
}

#[derive(Debug)]
struct RetainedMemory;
impl std::fmt::Display for RetainedMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Metal footprint after dropping the phase exceeded 200 MiB"
        )
    }
}
impl std::error::Error for RetainedMemory {}

impl Pipeline<'_> {
    fn phase(&self, phase: Phase, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        ensure!(
            inputs.len() == phase.input_count(self.job),
            "incorrect {} input count",
            phase.name()
        );
        let (results, measured) = if let Some(directory) = &self.worker_dir {
            let request = directory.path().join(format!("{}.input", phase.name()));
            let output = directory.path().join(format!("{}.output", phase.name()));
            let report = directory.path().join(format!("{}.json", phase.name()));
            cache::write(&request, inputs, false)?;
            let status = Command::new(std::env::current_exe()?)
                .arg("__worker")
                .arg(phase.name())
                .arg(directory.path().join("job.json"))
                .arg(&request)
                .arg(&output)
                .arg(&report)
                .status()
                .with_context(|| format!("launch {} worker", phase.name()))?;
            ensure!(
                status.success(),
                "{} worker exited with {status}",
                phase.name()
            );
            eprintln!("[WORKER] {} exited", phase.name());
            let report: PhaseMemory = serde_json::from_reader(BufReader::new(File::open(report)?))?;
            (cache::read(&output, phase.output_count(self.job))?, report)
        } else {
            phase.execute(self.job, inputs)?
        };
        let (footprint, rss) = self.peaks.get();
        self.peaks.set((
            footprint.max(measured.peak_footprint),
            rss.max(measured.peak_rss),
        ));

        if measured.peak_footprint >= memory::MAX_FOOTPRINT || measured.peak_rss >= memory::MAX_RSS
        {
            eprintln!(
                "[MEM] {} exceeded its memory acceptance threshold",
                phase.name()
            );
        }
        if self.job.isolation == Isolation::Auto && measured.post_free >= memory::MAX_POST_FREE {
            return Err(RetainedMemory.into());
        }
        Ok(results)
    }
}

fn condition(pipeline: &Pipeline<'_>) -> Result<Vec<Tensor>> {
    let job = pipeline.job;
    let start = Instant::now();
    let path = if job.no_cache {
        None
    } else {
        Some(job.cache_path()?)
    };
    if let Some(path) = &path {
        match cache::read(path, job.condition_count()) {
            Ok(hit) => {
                eprintln!(
                    "[CACHE] hit {:.3} ms {}",
                    start.elapsed().as_secs_f64() * 1000.0,
                    path.display()
                );
                return Ok(hit);
            }
            Err(error) if path.exists() => eprintln!("[CACHE] rebuilding invalid entry: {error:#}"),
            Err(_) => {}
        }
    }
    let values = pipeline.phase(Phase::Phase1, &[])?;
    if let Some(path) = path {
        cache::write(&path, &values, true)?;
        // Use the same representation on hits and misses.
        return cache::read(&path, job.condition_count());
    }
    Ok(values)
}

fn run_job(job: &Job) -> Result<(u64, u64)> {
    let worker_dir = if job.isolation == Isolation::Workers {
        let directory = tempfile::Builder::new().prefix("qwen-phases-").tempdir()?;
        serde_json::to_writer(File::create(directory.path().join("job.json"))?, job)?;
        Some(directory)
    } else {
        None
    };
    let pipeline = Pipeline {
        job,
        worker_dir,
        peaks: Cell::default(),
    };
    let reference = if job.reference.is_some() {
        Some(one(pipeline.phase(Phase::Phase0, &[])?)?)
    } else {
        None
    };
    let mut conditioning = condition(&pipeline)?;
    conditioning.extend(reference);
    let denoised = pipeline.phase(Phase::Phase2, &conditioning)?;
    drop(conditioning);
    let output = one(pipeline.phase(Phase::Phase3, &denoised)?)?;
    phase3_vae::save(job, output)?;
    Ok(pipeline.peaks.get())
}

const FALLBACK: &str = "QWEN_OMNI_PHASE_WORKER_FALLBACK";

pub fn run(mut job: Job) -> Result<()> {
    let start = Instant::now();
    if job.isolation == Isolation::Auto && std::env::var_os(FALLBACK).is_some() {
        job.isolation = Isolation::Workers;
    }
    job.validate()?;
    ffi::configure_logging(job.verbose);
    if let Some(lora) = &job.models.lora {
        job.models.lora = Some(lora_baker::fp16(lora, &job.cache_dir)?);
    }
    let (footprint, rss) = match run_job(&job) {
        Err(error) if error.is::<RetainedMemory>() => {
            eprintln!("[MEM] {error}; restarting with independent phase workers");
            let error = Command::new(std::env::current_exe()?)
                .args(std::env::args_os().skip(1))
                .env(FALLBACK, "1")
                .exec();
            bail!("start worker supervisor: {error}");
        }
        other => other?,
    };
    let process = memory::snapshot()?;
    eprintln!(
        "[RUN] {:.3} s | max footprint {} B | max RSS {} B",
        start.elapsed().as_secs_f64(),
        footprint.max(process.peak_footprint),
        rss.max(process.peak_rss)
    );
    Ok(())
}

pub fn worker(
    phase: Phase,
    request: &Path,
    inputs: &Path,
    output: &Path,
    report: &Path,
) -> Result<()> {
    let job: Job = serde_json::from_reader(BufReader::new(File::open(request)?))?;
    ffi::configure_logging(job.verbose);
    let inputs = cache::read(inputs, phase.input_count(&job))?;
    let (values, stats) = phase.execute(&job, &inputs)?;
    cache::write(output, &values, false)?;
    serde_json::to_writer(File::create(report)?, &stats)?;
    Ok(())
}
