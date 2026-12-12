#!/bin/bash
# Part B: sanity gates, interleaved timing, memory at 512x512.
cd "$(dirname "$0")/.."
OUT=benchmarks/eval512; BIN=target/release/qwen-omni-metal; B=$OUT/b; mkdir -p $B
P1='A red sailboat crossing a calm turquoise bay'
wired(){ vm_stat | awk '/Pages wired/{printf "%.3f",$4*16384/1e9}'; }
: > $B/gates.txt
# --- gates: chunking bit-equality on 3 prompts (default group=2 images already exist in $OUT/turbo4)
for g in 32 4 1; do for pid in p01 p07 p10; do
  prompt=$(awk -F'\t' -v p=$pid '$1==p{print $2}' scripts/eval_prompts.tsv)
  QWEN_DIT_GROUP=$g $BIN generate -p "$prompt" --seed 42 --size 512 --out $B/g${g}_${pid}.png >/dev/null 2>&1
  if cmp -s $B/g${g}_${pid}.png $OUT/turbo4/${pid}_42.png; then r=IDENTICAL; else r=DIFFERENT; fi
  echo "group=$g $pid vs default(group=2): $r" >> $B/gates.txt
done; done
# --- gates: truncated-model Rust vs ggml
for k in 1 4; do bash /private/tmp/claude-501/s/145534398708/scratchpad/cmp.sh $k 2>&1 | tail -1 >> $B/gates.txt; done
# --- interleaved timing, 5 rounds, prompt p01 seed 42, 512
echo "round,cfg,total_s,gpu_s" > $B/interleaved.csv
for round in 1 2 3 4 5; do
  for cfg in dmd2 turbo4 turbo4_nopv turbo4_ggml; do
    case $cfg in dmd2) envs="X=1"; pre=dmd2;; turbo4) envs="X=1"; pre=turbo4;; turbo4_nopv) envs="QWEN_DIT_SKIP_PV=0"; pre=turbo4;; turbo4_ggml) envs="QWEN_DIT_BACKEND=sdcpp"; pre=turbo4;; esac
    env $envs $BIN generate -p "$P1" --seed 42 --size 512 --preset $pre --out $B/il.png > $B/il.log 2>&1
    t=$(grep -h '\[RUN\]' $B/il.log | sed -E 's/.*\[RUN\] ([0-9.]+) s.*/\1/'); g=$(grep -h 'done .* steps' $B/il.log | sed -E 's/.*GPU ([0-9.]+) s.*/\1/')
    echo "$round,$cfg,$t,$g" >> $B/interleaved.csv; sleep 6
  done
done
# --- memory: wired sampling per cfg, 3 idle baselines
echo "label,wired_before,wired_peak,wired_delta,total_s,footprint_gb" > $B/memory.csv
memrun(){ label=$1; envs=$2; shift 2
  w0=$(wired); : > $B/w.txt; ( while true; do wired >> $B/w.txt; echo >> $B/w.txt; sleep 1; done ) & SP=$!
  env $envs $BIN generate -p "$P1" --seed 42 --size 512 --out $B/mem.png "$@" > $B/mem.log 2>&1; kill $SP 2>/dev/null; wait $SP 2>/dev/null
  pk=$(sort -n $B/w.txt | tail -1); t=$(grep -h '\[RUN\]' $B/mem.log | sed -E 's/.*\[RUN\] ([0-9.]+) s.*/\1/'); fp=$(grep -h '\[RUN\]' $B/mem.log | sed -E 's/.*max footprint ([0-9]+) B.*/\1/' | awk '{printf "%.3f",$1/1e9}')
  echo "$label,$w0,$pk,$(echo "$pk $w0" | awk '{printf "%.2f",$1-$2}'),$t,$fp" >> $B/memory.csv; sleep 8; }
for i in 1 2 3; do echo "idle$i,$(wired),,,," >> $B/memory.csv; sleep 3; done
memrun turbo4_g32 "QWEN_DIT_GROUP=32" --preset turbo4
memrun turbo4_g2  "QWEN_DIT_GROUP=2"  --preset turbo4
memrun turbo4_g1  "QWEN_DIT_GROUP=1"  --preset turbo4
memrun dmd2_g2    "QWEN_DIT_GROUP=2"  --preset dmd2
memrun dmd2_g32   "QWEN_DIT_GROUP=32" --preset dmd2
memrun turbo4_ggml "QWEN_DIT_BACKEND=sdcpp" --preset turbo4
echo DONE > $B/done
