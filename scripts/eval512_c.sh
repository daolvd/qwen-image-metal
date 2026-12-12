#!/bin/bash
cd "$(dirname "$0")/.."
OUT=benchmarks/eval512; BIN=target/release/qwen-omni-metal; C=$OUT/c; mkdir -p $C; : > $C/log.txt
P1='A red sailboat crossing a calm turquoise bay'
wired(){ vm_stat | awk '/Pages wired/{printf "%.3f",$4*16384/1e9}'; }
pageins(){ vm_stat | awk '/Pageins/{gsub("\\.","",$2);print $2}'; }
swapused(){ sysctl -n vm.swapusage | awk '{print $6}'; }
# 1. memory pressure: 5 GB ballast (a process I start and kill by PID)
python3 -c "
import time
b=bytearray(5*2**30)
for i in range(0,len(b),4096): b[i]=1
time.sleep(900)" & BP=$!
sleep 8
for g in 2 32; do
  p0=$(pageins); s0=$(swapused); t0=$(date +%s.%N)
  QWEN_DIT_GROUP=$g $BIN generate -p "$P1" --seed 42 --size 512 --out $C/press_g$g.png > $C/press_g$g.log 2>&1
  t=$(grep -h '\[RUN\]' $C/press_g$g.log | sed -E 's/.*\[RUN\] ([0-9.]+) s.*/\1/')
  echo "pressure ballast=5GB group=$g total_s=$t pageins_delta=$(( $(pageins) - p0 )) swap_before=$s0 swap_after=$(swapused)" >> $C/log.txt; sleep 8
done
kill $BP 2>/dev/null; wait $BP 2>/dev/null
sleep 5
# 2. edit at 512 (Rust vs ggml)
REF=$OUT/turbo4/p01_42.png
for be in native sdcpp; do
  for e in "e1:Make the sail yellow" "e2:Change the water to dark green"; do
    id=${e%%:*}; pr=${e#*:}
    QWEN_DIT_BACKEND=$be $BIN edit --reference $REF -p "$pr" --seed 42 --size 512 --out $C/edit_${id}_$be.png > $C/edit_${id}_$be.log 2>&1
    echo "edit $id $be total_s=$(grep -h '\[RUN\]' $C/edit_${id}_$be.log | sed -E 's/.*\[RUN\] ([0-9.]+) s.*/\1/') rc=$?" >> $C/log.txt
  done
done
# 3. non-square 768x512
for be in native sdcpp; do
  QWEN_DIT_BACKEND=$be $BIN generate -p "$P1" --seed 42 --width 768 --height 512 --out $C/ns_$be.png > $C/ns_$be.log 2>&1
  echo "nonsquare 768x512 $be total_s=$(grep -h '\[RUN\]' $C/ns_$be.log | sed -E 's/.*\[RUN\] ([0-9.]+) s.*/\1/')" >> $C/log.txt
done
# 4. quality35 512: Rust vs ggml, 2 seeds
for seed in 42 7; do for be in native sdcpp; do
  QWEN_DIT_BACKEND=$be $BIN generate -p "$P1" --seed $seed --preset quality35 --size 512 --out $C/q35_${seed}_$be.png > $C/q35_${seed}_$be.log 2>&1
  echo "q35 seed=$seed $be total_s=$(grep -h '\[RUN\]' $C/q35_${seed}_$be.log | sed -E 's/.*\[RUN\] ([0-9.]+) s.*/\1/')" >> $C/log.txt
done; done
echo DONE > $C/done
