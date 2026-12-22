#!/usr/bin/env bash
cd ~/fn-fix
for spec in "S1" "S2" "S3" "S4" "S6" "S7 data/genesis-kr1.json" "S7 data/genesis.json"; do
  set -- $spec; sc=$1; gen=${2:-}
  tag=$sc; [ -n "$gen" ] && tag="$sc-$(basename $gen .json)"
  echo "=== $tag start $(date +%T)" >> campaign.log
  ./venv/bin/fnharness run --topology server.toml --scenario $sc --seed 1 --data data --runs-dir runs ${gen:+--genesis $gen} > runs/$tag.log 2>&1
  echo "=== $tag exit $? $(date +%T)" >> campaign.log
  grep -E "scenarios:" runs/$tag.log | grep -v httpx >> campaign.log
  pkill -f "fn-fix/bin/filenestd" 2>/dev/null; sleep 3
done
echo CAMPAIGN-DONE >> campaign.log
