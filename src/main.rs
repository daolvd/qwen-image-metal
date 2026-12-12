mod cache;
mod dit;
mod ffi;
mod gguf;
mod lora_baker;
mod memory;
mod metal;
mod pipeline;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use pipeline::{Isolation, Job, Models, Phase, Preset};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    version,
    about = "Qwen Image 2.1 generation and editing on Apple Metal"
)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Generate an RGBA PNG from a text prompt
    Generate(Generate),
    /// Edit an image using Qwen's vision encoder
    Edit {
        #[arg(long, value_name = "IMAGE")]
        reference: PathBuf,
        #[command(flatten)]
        generate: Generate,
    },
    /// Stream a LoRA into a compatible base GGUF
    BakeLora {
        #[arg(long)]
        dit: PathBuf,
        #[arg(long)]
        lora: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Inspect tensor names, types, and Qwen gate layout
    InspectGguf {
        path: PathBuf,
        #[arg(long)]
        tensors: bool,
    },
    /// Compare Mach memory readings with a known allocation
    BenchMem,
    /// Verify accuracy and benchmark pure Rust + Metal DiT kernels
    BenchKernels {
        #[arg(long, default_value = "models/qwen-image-2.1-step90000-Q4_K_M.gguf")]
        dit: PathBuf,
    },
    #[command(name = "__worker", hide = true)]
    Worker {
        #[arg(value_enum)]
        phase: Phase,
        job: PathBuf,
        inputs: PathBuf,
        out: PathBuf,
        report: PathBuf,
    },
}

#[derive(Args)]
struct Generate {
    #[arg(short, long)]
    prompt: String,
    #[arg(long, default_value = "models")]
    model_dir: PathBuf,
    #[arg(long)]
    dit: Option<PathBuf>,
    #[arg(long)]
    llm: Option<PathBuf>,
    #[arg(long)]
    mmproj: Option<PathBuf>,
    #[arg(long)]
    vae: Option<PathBuf>,
    /// Decode output with TAEQI2.1 (RGBA); defaults to <model-dir>/vae/taeqi2_1.safetensors when present.
    /// Editing still uses --vae to encode the reference.
    #[arg(long, value_name = "WEIGHTS", conflicts_with = "full_vae")]
    tiny_vae: Option<PathBuf>,
    /// Stream DiT weights from the model file in layer groups so GPU-resident weights stay near
    /// this many GiB (e.g. 1.5). Lower values use less memory and run slower; unset keeps all weights resident.
    #[arg(long, value_name = "GIB")]
    max_vram: Option<f32>,
    /// Decode output with the full VAE instead of TAEQI2.1 (slower, more memory)
    #[arg(long)]
    full_vae: bool,
    #[arg(long, conflicts_with = "baked")]
    lora: Option<PathBuf>,
    /// Use the chosen GGUF without applying an additional LoRA
    #[arg(long, requires = "dit")]
    baked: bool,
    #[arg(long, value_enum, default_value = "turbo4")]
    preset: Preset,
    /// Square output size in pixels (e.g. 512 or 768); shorthand for --width N --height N.
    /// Smaller sizes are much faster: 512 takes about a quarter of the tokens of 1024.
    #[arg(long, value_name = "PX", conflicts_with_all = ["width", "height"])]
    size: Option<u32>,
    #[arg(long, default_value_t = 1024)]
    width: u32,
    #[arg(long, default_value_t = 1024)]
    height: u32,
    #[arg(long, default_value_t = 42)]
    seed: i64,
    #[arg(long, default_value = "output.png")]
    out: PathBuf,
    #[arg(long)]
    png16: bool,
    #[arg(long)]
    no_cache: bool,
    #[arg(long, default_value = ".cache")]
    cache_dir: PathBuf,
    #[arg(long, value_enum, default_value = "workers")]
    isolation: Isolation,
    #[arg(short, long)]
    verbose: bool,
}

impl Generate {
    fn job(self, reference: Option<PathBuf>) -> Job {
        let base = &self.model_dir;
        let default_lora = match self.preset {
            Preset::Turbo4 => Some("chatrlabs-omni-turbo-4step-fp32.safetensors"),
            Preset::Turbo8 => Some("chatrlabs-omni-turbo-8step-fp32.safetensors"),
            Preset::Quality35 => None,
        };
        let (width, height) = match self.size {
            Some(size) => (size, size),
            None => (self.width, self.height),
        };
        let models = Models {
            dit: self
                .dit
                .unwrap_or_else(|| base.join("qwen-image-2.1-step90000-Q4_K_M.gguf")),
            llm: self
                .llm
                .unwrap_or_else(|| base.join("Qwen3VL-8B-Instruct-Q4_K_M.gguf")),
            mmproj: self
                .mmproj
                .unwrap_or_else(|| base.join("mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf")),
            vae: self
                .vae
                .unwrap_or_else(|| base.join("vae/qwen_image_2.1_vae_bf16.safetensors")),
            tiny_vae: if self.full_vae {
                None
            } else {
                self.tiny_vae.or_else(|| {
                    Some(base.join("vae/taeqi2_1.safetensors")).filter(|path| path.is_file())
                })
            },
            lora: if self.baked {
                None
            } else {
                self.lora
                    .or_else(|| default_lora.map(|name| base.join(name)))
            },
        };
        Job {
            models,
            reference,
            prompt: self.prompt,
            width,
            height,
            seed: self.seed,
            preset: self.preset,
            out: self.out,
            png16: self.png16,
            no_cache: self.no_cache,
            cache_dir: self.cache_dir,
            isolation: self.isolation,
            verbose: self.verbose,
        }
    }
}

fn stream_weights(gib: Option<f32>) {
    if let Some(gib) = gib {
        // Set before any worker starts; children inherit the environment.
        unsafe {
            std::env::set_var("QWEN_DIT_STREAM_GIB", gib.to_string());
            // The ggml backend streams through the upstream residency manager instead.
            if matches!(
                std::env::var("QWEN_DIT_BACKEND").as_deref(),
                Ok("sdcpp" | "ggml")
            ) {
                std::env::set_var("QWEN_MAX_VRAM", gib.to_string());
                std::env::set_var("QWEN_AUTO_FIT", "on");
                std::env::set_var("QWEN_DIT_PARAMS", "disk");
            }
        }
    }
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Action::Generate(args) => {
            stream_weights(args.max_vram);
            pipeline::run(args.job(None))
        }
        Action::Edit {
            reference,
            generate,
        } => {
            stream_weights(generate.max_vram);
            pipeline::run(generate.job(Some(reference)))
        }
        Action::BakeLora { dit, lora, out } => lora_baker::bake(&dit, &lora, &out),
        Action::InspectGguf { path, tensors } => gguf::inspect(&path, tensors),
        Action::BenchMem => memory::bench(),
        Action::BenchKernels { dit } => dit::bench::run(&dit),
        Action::Worker {
            phase,
            job,
            inputs,
            out,
            report,
        } => pipeline::worker(phase, &job, &inputs, &out, &report),
    }
}
