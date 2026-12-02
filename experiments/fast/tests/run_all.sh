#!/bin/sh
# Full mode on one unit (IC 0, n = 2000) of every system, Python and C side by side
# (one core each, same load), then the comparison of their predictions.   sh experiments/fast/tests/run_all.sh
cd "$(dirname "$0")/../../.."
for s in series3 series4 series5 series6 quadtent curvedtent bentlogistic lozi bcnf rossler; do
  if [ -f experiments/fast/tests/out/${s}_2000_full_py.json ] && [ -f experiments/fast/tests/out/${s}_2000_full_c.json ]; then continue; fi
  python3 experiments/fast/tests/e2e.py $s 2000 full py > experiments/fast/tests/out/${s}_py.log 2>&1 &
  python3 experiments/fast/tests/e2e.py $s 2000 full c > experiments/fast/tests/out/${s}_c.log 2>&1 &
  wait
  python3 experiments/fast/tests/e2e.py compare $s 2000 full
done
