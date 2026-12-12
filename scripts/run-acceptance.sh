#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

binary=${QWEN_BINARY:-target/release/qwen-omni-metal}
models=${QWEN_MODEL_DIR:-models}
baked=${QWEN_BAKED_DIT:-"$models/qwen-image-2.1-turbo4-Q4_K_M.gguf"}
test -x "$binary"
test -f "$baked"
mkdir -p benchmarks/acceptance
run=$(mktemp -d benchmarks/acceptance/run.XXXXXXXX)
echo "$run"

prompt='This is an RGBA image with transparency. A single clean flat sticker of a red sailboat, centered, isolated cutout, no floor, no colored background, the surrounding empty area is fully transparent. The image has alpha channel and the background is transparent.'
edit_prompt='This is an RGBA image with transparency. Replace the text "BLOOM" with "Qwen Image 2.1", keeping the same font of the original text. The image has alpha channel and the background is transparent.'
reference=vendor/stable-diffusion.cpp/assets/qwen/qwen-image-2.1-alpha-in1.png
common=(--model-dir "$models" --width 1024 --height 1024 --preset turbo4 --seed 42 --cache-dir "$run/cache")

failed=0
run_case() {
  local label=$1
  shift
  vm_stat > "$run/$label.vm.before"
  if ! /usr/bin/time -l "$binary" "$@" "${common[@]}" --out "$run/$label.png" > "$run/$label.log" 2>&1; then
    failed=1
    tail -15 "$run/$label.log"
  fi
  vm_stat > "$run/$label.vm.after"
  local swapouts
  swapouts=$(awk '/^Swapouts/ { gsub(/\./, "", $2); swap = $2 - swap; reads++ } END { if (reads != 2) exit 1; print swap }' \
    "$run/$label.vm.before" "$run/$label.vm.after")
  local swap_count real footprint rss
  swap_count=$(awk '/swaps$/ { print $1 }' "$run/$label.log")
  real=$(awk '$2 == "real" { print $1 }' "$run/$label.log")
  footprint=$(awk '/^\[RUN\]/ { print $7 }' "$run/$label.log")
  rss=$(awk '/^\[RUN\]/ { print $12 }' "$run/$label.log")
  echo "$label real=${real:-missing}s footprint=${footprint:-missing}B RSS=${rss:-missing}B process_swaps=${swap_count:-missing} global_swapouts=${swapouts}" | tee -a "$run/summary.txt"
  if [[ -z $footprint || -z $rss || $footprint -ge 6000000000 || $rss -ge 6000000000 ]]; then
    echo "$label: FAIL memory threshold (<6 GB footprint and RSS)" | tee -a "$run/summary.txt" >&2
    failed=1
  fi
  if [[ $swapouts -ne 0 || $swap_count != 0 ]]; then
    echo "$label: FAIL zero swapouts threshold" | tee -a "$run/summary.txt" >&2
    failed=1
  fi
}

gate() {
  local description=$1
  shift
  if "$@"; then
    echo "PASS $description" | tee -a "$run/summary.txt"
  else
    echo "FAIL $description" | tee -a "$run/summary.txt" >&2
    failed=1
  fi
}

run_case cold generate --prompt "$prompt"
run_case cached generate --prompt "$prompt"
run_case edit edit --reference "$reference" --prompt "$edit_prompt"
run_case baked generate --prompt "$prompt" --baked --dit "$baked"
gate 'cold and cached PNGs match' cmp "$run/cold.png" "$run/cached.png"
gate 'cold latency <=25 s' awk '$2 == "real" { found=1; if ($1 > 25) exit 1 } END { if (!found) exit 1 }' "$run/cold.log"
gate 'cached latency <=18 s' awk '$2 == "real" { found=1; if ($1 > 18) exit 1 } END { if (!found) exit 1 }' "$run/cached.log"
gate 'conditioning cache hit <5 ms' awk '/^\[CACHE\] hit/ { found=1; if ($3 >= 5) exit 1 } END { if (!found) exit 1 }' "$run/cached.log"
exit "$failed"
