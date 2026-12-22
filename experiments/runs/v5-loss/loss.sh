#!/usr/bin/env bash
# Message-loss A/B: old binary vs fixed, same seed, S2 and S4, under the iptables loss rule.
cd ~/fn-fix
if ! sudo -n iptables -C INPUT -i lo -p tcp --dport 4501:4545 -m statistic --mode random --probability 0.02 -j REJECT --reject-with tcp-reset 2>/dev/null \
   && ! iptables -S 2>/dev/null | grep -q "4501:4545"; then
  echo "NOTE: cannot verify the loss rule as non-root; proceeding" >> loss.log
fi
for bin in old fixed; do
  topo=server.toml; [ $bin = old ] && topo=server-old.toml
  for sc in S2 S4; do
    echo "=== $bin $sc start $(date +%T)" >> loss.log
    ./venv/bin/fnharness run --topology $topo --scenario $sc --seed 3 --data data --runs-dir runs-loss-$bin > runs/loss-$bin-$sc.log 2>&1
    echo "=== $bin $sc exit $? $(date +%T)" >> loss.log
    grep "scenarios: queries" runs/loss-$bin-$sc.log | sed "s/^.*scenarios: //" >> loss.log
    pkill -f "fn-fix/bin/filenestd|harness/bin/filenestd" 2>/dev/null; sleep 3
  done
done
echo LOSS-DONE >> loss.log
