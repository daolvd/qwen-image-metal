use image::{ColorType, ImageReader};
use std::{env, path::Path, process::Command};

const MAX_BYTES: u64 = 6_000_000_000;
const MAX_POST_FREE: u64 = 200 * 1024 * 1024;
const BIN: &str = env!("CARGO_BIN_EXE_qwen-omni-metal");

fn check_phases(log: &str, phases: &[&str]) {
    let samples: Vec<_> = log
        .lines()
        .filter(|line| line.starts_with("[MEM] phase") && line.contains(" peak footprint "))
        .collect();
    assert_eq!(samples.len(), phases.len(), "{log}");
    let mut offset = 0;
    for (sample, phase) in samples.into_iter().zip(phases) {
        let fields: Vec<_> = sample.split_whitespace().collect();
        assert_eq!(fields[1], *phase);
        let footprint: u64 = fields[4].parse().unwrap();
        let rss: u64 = fields[9].parse().unwrap();
        let post_free: u64 = fields[13].parse().unwrap();
        assert!(footprint < MAX_BYTES && rss < MAX_BYTES, "{sample}");

        let measured = log[offset..].find(sample).map(|pos| offset + pos).unwrap();
        let exit = format!("[WORKER] {phase} exited");
        if let Some(exited) = log[measured..].find(&exit) {
            offset = measured + exited + exit.len();
        } else {
            assert!(post_free < MAX_POST_FREE, "{sample}");
            offset = measured + sample.len();
        }
    }
    let run = log.lines().find(|line| line.starts_with("[RUN] ")).unwrap();
    let fields: Vec<_> = run.split_whitespace().collect();
    assert!(fields[6].parse::<u64>().unwrap() < MAX_BYTES, "{run}");
    assert!(fields[11].parse::<u64>().unwrap() < MAX_BYTES, "{run}");
}

fn check_render(
    root: &Path,
    models: &Path,
    work: &Path,
    reference: Option<&Path>,
    png: &Path,
    phases: &[&str],
) -> String {
    let mut cmd = Command::new(BIN);
    cmd.current_dir(root).arg(if reference.is_some() {
        "edit"
    } else {
        "generate"
    });
    if let Some(reference) = reference {
        cmd.arg("--reference").arg(reference);
    }
    let output = cmd
        .args([
            "--prompt",
            "A red sailboat sticker on a transparent background",
        ])
        .arg("--model-dir")
        .arg(models)
        .arg("--cache-dir")
        .arg(work.join("cache"))
        .args(["--width", "64", "--height", "64", "--seed", "42"])
        .arg("--out")
        .arg(png)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{log}");
    check_phases(&log, phases);
    for phase in phases {
        assert!(log.contains(&format!("[WORKER] {phase} exited")), "{log}");
    }
    let image = ImageReader::open(png).unwrap().decode().unwrap();
    assert_eq!(
        (image.width(), image.height(), image.color()),
        (64, 64, ColorType::Rgba8)
    );
    log.into_owned()
}

#[test]
fn real_metal_phase_workers_and_conditioning_cache() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let models = env::var_os("QWEN_MODEL_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.join("models"));
    let work = tempfile::tempdir().unwrap();
    let first = work.path().join("first.png");
    let cached = work.path().join("cached.png");
    check_render(
        root,
        &models,
        work.path(),
        None,
        &first,
        &["phase1", "phase2", "phase3"],
    );
    let hit = check_render(
        root,
        &models,
        work.path(),
        None,
        &cached,
        &["phase2", "phase3"],
    );
    assert!(hit.contains("[CACHE] hit "), "{hit}");
    assert_eq!(
        std::fs::read(&first).unwrap(),
        std::fs::read(cached).unwrap()
    );

    check_render(
        root,
        &models,
        work.path(),
        Some(&root.join("vendor/stable-diffusion.cpp/assets/qwen/qwen-image-2.1-alpha-in1.png")),
        &work.path().join("edit.png"),
        &["phase0", "phase1", "phase2", "phase3"],
    );
}
