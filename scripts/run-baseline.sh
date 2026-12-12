#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
model_dir=${1:-"$root/models"}
output_dir=${2:-"$root/benchmarks/baseline"}
cli=${QWEN_SD_CLI:-"$root/build/baseline/bin/sd-cli"}
preset=${QWEN_BASELINE_PRESET:-quality35}

if [[ ! -x "$cli" ]]; then
    printf 'Build sd-cli first with scripts/build-baseline.sh.\n' >&2
    exit 1
fi

dit="$model_dir/qwen-image-2.1-step90000-Q4_K_M.gguf"
llm="$model_dir/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
vae="$model_dir/vae/qwen_image_2.1_vae_bf16.safetensors"
prompt='This is an RGBA image with transparency. A red toy sailboat. The image has alpha channel and the background is transparent.'
case "$preset" in
    quality35)
        "$root/scripts/models.sh" verify-baseline "$model_dir"
        sampling=(--steps 35 --cfg-scale 5.0 --sampling-method er_sde --scheduler simple -n ' ')
        ;;
    turbo4)
        "$root/scripts/models.sh" verify "$model_dir"
        # Flux time shift at 1024 image tokens, without terminal stretching.
        sigmas=$(awk 'BEGIN {
            mu = 0.5 + (0.9 - 0.5) * (1024 - 256) / (8192 - 256)
            for (i = 0; i < 4; i++) {
                t = 1 - i / 4
                printf "%.9f,", exp(mu) / (exp(mu) + 1 / t - 1)
            }
            print "0"
        }')
        sampling=(--steps 4 --cfg-scale 1.0 --sampling-method euler --sigmas "$sigmas"
            --lora-model-dir "$model_dir" --lora-apply-mode forward)
        prompt="$prompt <lora:chatrlabs-omni-turbo-4step-fp32:1>"
        ;;
    *)
        printf 'QWEN_BASELINE_PRESET must be quality35 or turbo4.\n' >&2
        exit 2
        ;;
esac

mkdir -p "$output_dir"
run_dir=$(mktemp -d "$output_dir/run.XXXXXXXX")
printf 'Baseline output: %s\n' "$run_dir"
printf '%s\n' "$preset" > "$run_dir/preset.txt"
sysctl hw.memsize vm.swapusage > "$run_dir/system-before.txt"
vm_stat > "$run_dir/vm-before.txt"
status=0
/usr/bin/time -l "$cli" \
    --diffusion-model "$dit" --llm "$llm" --vae "$vae" \
    --mmap --batched-cfg off --width 1024 --height 1024 --seed 42 \
    "${sampling[@]}" -p "$prompt" -o "$run_dir/output.png" 2>&1 | tee "$run_dir/sd-cli.log" || status=$?
vm_stat > "$run_dir/vm-after.txt"
sysctl vm.swapusage > "$run_dir/system-after.txt"
awk '/^Swapouts:/ { if (FNR == NR) before = $2; else printf "Swapouts delta (pages): %.0f\n", $2 - before }' \
    "$run_dir/vm-before.txt" "$run_dir/vm-after.txt" | tee "$run_dir/swapouts.txt"
if [[ $status -ne 0 ]]; then
    exit "$status"
fi
test -s "$run_dir/output.png"
sips -g pixelWidth -g pixelHeight -g hasAlpha "$run_dir/output.png" | tee "$run_dir/image-info.txt"
awk '
    $1 == "pixelWidth:" { width = $2 }
    $1 == "pixelHeight:" { height = $2 }
    $1 == "hasAlpha:" { alpha = $2 }
    END { exit !(width == 1024 && height == 1024 && alpha == "yes") }
' "$run_dir/image-info.txt" || { printf 'Expected a 1024x1024 PNG with alpha.\n' >&2; exit 1; }
