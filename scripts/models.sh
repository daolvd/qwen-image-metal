#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
usage() { printf 'Usage: %s download|verify|verify-baseline [MODEL_DIR]\n' "$0" >&2; }
if [[ $# -lt 1 || $# -gt 2 ]]; then
    usage
    exit 2
fi

action=$1
model_dir=${2:-"$root/models"}
manifest="$root/scripts/models.tsv"

case "$action" in
    download)
        command -v hf >/dev/null || { printf 'Install hf with uv tool install huggingface_hub\n' >&2; exit 1; }
        mkdir -p "$model_dir"
        while IFS=$'\t' read -r repo revision path bytes sha256; do
            hf download "$repo" "$path" --revision "$revision" --local-dir "$model_dir"
        done < "$manifest"
        ;;
    verify|verify-baseline) ;;
    *) usage; exit 2 ;;
esac

status=0
while IFS=$'\t' read -r repo revision path bytes sha256; do
    if [[ $action == verify-baseline ]]; then
        case "$path" in
            qwen-image-2.1-step90000-Q4_K_M.gguf|Qwen3VL-8B-Instruct-Q4_K_M.gguf|vae/qwen_image_2.1_vae_bf16.safetensors) ;;
            *) continue ;;
        esac
    fi
    file="$model_dir/$path"
    if [[ ! -f "$file" ]]; then
        printf 'Missing: %s\n' "$file" >&2
        status=1
    elif [[ $(stat -f %z "$file") != "$bytes" ]]; then
        printf 'Size mismatch: %s\n' "$file" >&2
        status=1
    elif ! (cd "$model_dir" && printf '%s  %s\n' "$sha256" "$path" | shasum -a 256 -c); then
        status=1
    fi
done < "$manifest"
exit "$status"
