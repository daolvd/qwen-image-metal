use super::{Job, Preset, one, path_literal};
use crate::ffi::{self, Component, Input, Tensor};
use anyhow::{Result, ensure};

struct Branch {
    name: &'static str,
    inputs: [&'static str; 2],
}

const POSITIVE: Branch = Branch {
    name: "positive",
    inputs: ["pos_cross", "pos_types"],
};
const NEGATIVE: Branch = Branch {
    name: "negative",
    inputs: ["neg_cross", "neg_types"],
};

fn turbo_sigmas(job: &Job, steps: u32) -> Tensor {
    let tokens = (job.width / 32) * (job.height / 32);
    let shift = 0.5 + (tokens as f32 - 256.0) * (0.9 - 0.5) / (8192.0 - 256.0);
    let exp_shift = shift.exp();
    let sigmas = (0..steps)
        .map(|i| {
            let t = 1.0 - i as f32 / steps as f32;
            exp_shift / (exp_shift + 1.0 / t - 1.0)
        })
        .chain([0.0]);
    Tensor::from_f32(vec![i64::from(steps + 1)], sigmas)
}

pub fn run(job: &Job, conditioning: &[Tensor], reference: Option<&Tensor>) -> Result<Tensor> {
    ensure!(
        conditioning.len() == job.condition_count(),
        "invalid conditioning tensor count"
    );
    if !matches!(
        std::env::var("QWEN_DIT_BACKEND").ok().as_deref(),
        Some("sdcpp" | "ggml")
    ) {
        return crate::dit::run_native_dit(job, conditioning, reference);
    }
    let mut inputs = Vec::new();
    let mut body = format!(
        "base_model = load_dit({}, family = \"qwen_image_2_1\", flash_attn_mode = \"on\"{})\n",
        path_literal(&job.models.dit)?,
        match std::env::var("QWEN_DIT_PARAMS").as_deref() {
            Ok("disk") => ", params_backend = \"disk\"",
            _ => "",
        }
    );
    let model = if let Some(lora) = &job.models.lora {
        body.push_str(&format!(
            "lora = load_lora({})\nmodel = apply_lora(base_model, lora, mode = \"forward\")\n",
            path_literal(lora)?
        ));
        "model"
    } else {
        "base_model"
    };

    let edit_args = if let Some(reference) = reference {
        inputs.push(("reference_latent", Input::Tensor(reference)));
        ", ref_latents = [reference_latent], ref_index_mode = \"increase\""
    } else {
        ""
    };
    for (branch, tensors) in [POSITIVE, NEGATIVE]
        .iter()
        .zip(conditioning.chunks_exact(2))
    {
        inputs.extend(
            branch
                .inputs
                .into_iter()
                .zip(tensors.iter().map(Input::Tensor)),
        );
        let [cross, types] = branch.inputs;
        let name = branch.name;
        body.push_str(&format!(
            "{name} = predictor({model}, {{crossattn = {cross}, token_types = {types}}}{edit_args})\n"
        ));
    }

    let debug_out = std::env::var("QWEN_DEBUG_ONESTEP").ok();
    let steps = if debug_out.is_some() { 1 } else { job.preset.steps() };
    let sigmas = if debug_out.is_some() {
        Tensor::from_f32(vec![2], [1.0f32, 0.0])
    } else {
        turbo_sigmas(job, steps)
    };
    let debug_noise = debug_out.as_ref().map(|_| {
        let numel = (job.width / 16 * (job.height / 16) * 64) as usize;
        Tensor::from_f32(
            vec![i64::from(job.width / 16), i64::from(job.height / 16), 64, 1],
            crate::dit::sampler::PhiloxRng::new(job.seed as u64).randn(numel),
        )
    });
    if let Some(noise) = &debug_noise {
        inputs.push(("debug_noise", Input::Tensor(noise)));
    }
    let (method, predictor) = if job.preset == Preset::Quality35 {
        body.push_str("guided = cfg(positive, negative, scale = 5.0)\n");
        ("er_sde", "guided")
    } else {
        inputs.push(("sigmas", Input::Tensor(&sigmas)));
        ("euler", "positive")
    };

    body.push_str(&format!(
        "base = tensor::zeros([{}, {}, 64, 1])\n",
        job.width / 16,
        job.height / 16
    ));
    if job.preset == Preset::Quality35 {
        body.push_str(&format!(
            "sigmas = make_sigmas(guided, latent = base, steps = {steps}, scheduler = \"flux\")\n"
        ));
    }
    body.push_str(&format!(
        r#"
rng = make_rng("cuda", seed = {})
start = {start}
latent = sample(start, sigmas, predict = {predictor}, method = "{method}", rng = rng)
return {{latent = latent}}
"#,
        job.seed,
        start = if debug_noise.is_some() {
            "debug_noise".to_string()
        } else {
            format!("add_noise({predictor}, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])")
        }
    ));
    let parameters = inputs
        .iter()
        .map(|(name, _)| *name)
        .collect::<Vec<_>>()
        .join(", ");
    let source = format!("fn main({parameters}) {{\n{body}}}");
    let latent = one(ffi::run(Component::Dit, &source, &inputs, &["latent"])?)?;
    if let Some(path) = debug_out {
        let bytes: Vec<u8> = latent.f32_values()?.flat_map(f32::to_le_bytes).collect();
        std::fs::write(format!("{path}.ggml.f32"), bytes)?;
    }
    Ok(latent)
}
