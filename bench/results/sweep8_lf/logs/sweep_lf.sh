#!/bin/zsh
# LichtFeld Studio (dev cdcaa3479) at every rung on all 8 scenes, alone on the GPU.
# Same staged scenes (cmp_data/<scene>_ns, same seed clouds), same scorer as sweep8_v2.
# Resumable: a scene whose JSON exists is skipped. Holds the GPU lock until done.
S=/tmp
cd "$(git rev-parse --show-toplevel)"
OUT=$S/sweep_lf; mkdir -p $OUT/logs
PY=.venv/bin/python
D=data/nerf_synthetic
echo "metal-gauss-session sweep-lichtfeld $(date -v+10H +%H:%M)" > ~/.cache/gpu-bench.lock
echo "start $(date '+%F %T') git $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l | tr -d ' ')"
for sc in lego drums ficus chair hotdog materials mic ship; do
  f=$OUT/${sc}_lichtfeld.json; [[ -e $f ]] && { echo "skip $sc"; continue; }
  t0=$(date +%s)
  PYTHONPATH=$PWD $PY bench/compare/run_lichtfeld.py --scene $D/$sc --data $S/cmp_data/${sc}_ns \
      --resolution 800 --out $f.tmp > $OUT/logs/${sc}_lichtfeld.log 2>&1
  rc=$?; [[ $rc == 0 ]] && mv $f.tmp $f
  echo "$(date '+%F %T') $sc rc=$rc $(( $(date +%s) - t0 ))s"
done
echo "metal-gauss-session sweep-done-handing-over $(date +%H:%M)" > ~/.cache/gpu-bench.lock
echo "done $(date '+%F %T')"
