#!/bin/bash
# Full-flow evaluation at 512x512: 12 prompts x 2 seeds x configs. Output: $OUT/<cfg>/<pid>_<seed>.png and $OUT/times.csv
cd "$(dirname "$0")/.."
OUT=${OUT:-benchmarks/eval512}; BIN=target/release/qwen-omni-metal
mkdir -p $OUT; [ -f $OUT/times.csv ] || echo "cfg,pid,seed,rc,total_s,gpu_s,footprint_gb" > $OUT/times.csv
S3="1.0,0.7674,0.4519,0.0"
run_cfg(){ # name "ENV=.. ENV2=.." extra args...
  name=$1; envs=$2; shift 2; mkdir -p $OUT/$name
  while IFS=$'\t' read -r pid prompt; do
    for seed in 42 7; do
      f=$OUT/$name/${pid}_${seed}.png
      [ -s $f ] && continue
      env $envs $BIN generate -p "$prompt" --seed $seed --size 512 --out $f "$@" > $OUT/$name/${pid}_${seed}.log 2>&1; rc=$?
      tot=$(grep -h '\[RUN\]' $OUT/$name/${pid}_${seed}.log | sed -E 's/.*\[RUN\] ([0-9.]+) s.*/\1/')
      gpu=$(grep -h 'done .* steps' $OUT/$name/${pid}_${seed}.log | sed -E 's/.*GPU ([0-9.]+) s.*/\1/')
      fp=$(grep -h '\[RUN\]' $OUT/$name/${pid}_${seed}.log | sed -E 's/.*max footprint ([0-9]+) B.*/\1/' | awk '{printf "%.3f",$1/1e9}')
      echo "$name,$pid,$seed,$rc,$tot,$gpu,$fp" >> $OUT/times.csv
    done
  done < scripts/eval_prompts.tsv
}
# warm-up pass primes the conditioning cache for every prompt (not counted)
run_cfg warmup "X=1" --preset dmd2
run_cfg dmd2        "X=1" --preset dmd2
run_cfg turbo4      "X=1" --preset turbo4
run_cfg turbo4_3st  "QWEN_SIGMAS=$S3" --preset turbo4
run_cfg turbo4_nopv "QWEN_DIT_SKIP_PV=0" --preset turbo4
run_cfg turbo4_ggml "QWEN_DIT_BACKEND=sdcpp" --preset turbo4
echo DONE > $OUT/done
