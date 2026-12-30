#!/bin/zsh
# LichtFeld short budgets only (500-4000 steps), the remaining scenes, alone on the GPU.
# Same binary, settings, staged scenes and scorer as sweep_lf.sh. Past 4000 steps
# LichtFeld's stock settings lost quality on lego, drums and ficus (user's decision
# 2026-12-29: only its short budgets are used), so those rungs are not run.
S=/tmp
cd "$(git rev-parse --show-toplevel)"
OUT=$S/sweep_lf; mkdir -p $OUT/logs
PY=.venv/bin/python
D=data/nerf_synthetic
echo "metal-gauss-session sweep-lichtfeld-short $(date -v+150M +%H:%M)" > ~/.cache/gpu-bench.lock
echo "start short $(date '+%F %T') git $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l | tr -d ' ')"
for sc in lego drums ficus chair hotdog materials mic ship; do
  f=$OUT/${sc}_lichtfeld.json; [[ -e $f ]] && { echo "skip $sc"; continue; }
  t0=$(date +%s)
  PYTHONPATH=$PWD $PY bench/compare/run_lichtfeld.py --scene $D/$sc --data $S/cmp_data/${sc}_ns \
      --resolution 800 --iters 500 1000 2000 4000 --out $f.tmp > $OUT/logs/${sc}_lichtfeld.log 2>&1
  rc=$?; [[ $rc == 0 ]] && mv $f.tmp $f
  echo "$(date '+%F %T') $sc rc=$rc $(( $(date +%s) - t0 ))s"
done
echo "metal-gauss-session sweep-done-handing-over $(date +%H:%M)" > ~/.cache/gpu-bench.lock
echo "done $(date '+%F %T')"
