use super::{Job, path_literal, phase0_ref_vae};
use crate::ffi::{self, Component, Input, Tensor};
use anyhow::Result;

fn append_encoding(source: &mut String, name: &str, width: u32, height: u32, media: &str) {
    source.push_str(&format!(
        "{name} = encode_prompt(encoder, {name}_prompt, width = {width}, height = {height}{media})\n"
    ));
}

pub fn run(job: &Job) -> Result<Vec<Tensor>> {
    let vision = job
        .reference
        .as_ref()
        .map(|_| phase0_ref_vae::reference(job))
        .transpose()?;
    let mut parameters = vec!["positive_prompt"];
    let mut inputs = vec![("positive_prompt", Input::String(&job.prompt))];
    let negative = job.negative_prompt();
    if let Some(negative) = negative {
        parameters.push("negative_prompt");
        inputs.push(("negative_prompt", Input::String(negative)));
    }
    let (vision_path, media) = if let Some(ref pixels) = vision {
        parameters.push("reference");
        inputs.push(("reference", Input::Tensor(pixels)));
        (
            format!(", vision_path = {}", path_literal(&job.models.mmproj)?),
            ", media = [image::to_f32(reference, channels = 4)]",
        )
    } else {
        (String::new(), "")
    };
    let mut source = format!(
        "fn main({}) {{\nencoder = load_text_encoder({}, family = \"qwen_image_2_1\"{vision_path})\n",
        parameters.join(", "),
        path_literal(&job.models.llm)?
    );
    append_encoding(&mut source, "positive", job.width, job.height, media);
    if negative.is_some() {
        append_encoding(&mut source, "negative", job.width, job.height, media);
    }
    let mut fields = Vec::new();
    let mut outputs = Vec::new();
    for (name, enabled) in [("positive", true), ("negative", negative.is_some())] {
        if enabled {
            for field in ["crossattn", "token_types"] {
                let key = format!("{name}_{field}");
                fields.push(format!("{key} = {name}.{field}"));
                outputs.push(key);
            }
        }
    }
    source.push_str(&format!("return {{{}}}\n}}", fields.join(", ")));
    let outputs = outputs.iter().map(String::as_str).collect::<Vec<_>>();
    ffi::run(Component::Encoder, &source, &inputs, &outputs)
}
