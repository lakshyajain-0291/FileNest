#!/usr/bin/env bash
cd ~/fn-fix
for seed in 4 5; do
  for bin in old fixed; do
    topo=server.toml; [ $bin = old ] && topo=server-old.toml
    for sc in S2 S4; do
      echo "=== $bin $sc seed $seed start $(date +%T)" >> loss-more.log
      ./venv/bin/fnharness run --topology $topo --scenario $sc --seed $seed --data data --runs-dir runs-loss-$bin > runs/lossm-$bin-$sc-$seed.log 2>&1
      echo "=== exit $? $(date +%T)" >> loss-more.log
      P=$(ps -eo pid,args | awk "\$2 ~ /bin\/filenestd$/ {print \$1}"); [ -n "$P" ] && kill $P; sleep 3
    done
  done
done
echo LOSS-MORE-DONE >> loss-more.log
