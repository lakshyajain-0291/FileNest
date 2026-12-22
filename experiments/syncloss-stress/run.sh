#!/bin/bash
# usage: run.sh <binary> <procs> <runs-per-proc> <outdir>
B=$1; P=$2; N=$3; O=$4; mkdir -p $O
for i in $(seq 1 $P); do
  ( ./$B -test.run "${TEST:-^TestDiagSyncLoss$}" -test.count=$N -test.v > $O/p$i.log 2>&1 ) &
done
wait
grep -h "exact [0-9]" $O/*.log | sed 's/.*: //' | sort | uniq -c | sort -rn
echo "runs: $(grep -h 'exact [0-9]' $O/*.log | wc -l)  failing: $(grep -hc -- '--- FAIL' $O/*.log | paste -sd+ | bc)"
