#!/usr/bin/env bash
# Quick smoke of every experiment (tiny n, qwen0_5b, 1 seed) on one allowed GPU.
# Uses GPU 0 (allowed). Verifies end-to-end pipeline produces results JSONs.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
export PYTHONPATH="$HERE/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0

for e in E0_chance_floor E1_primary_mcnemar E2_confound_battery E3_scaling \
         E4_horizontal_delta E5_probe E6_replication; do
  echo "=== smoke $e ==="
  python "run_experiments/$e.py" --smoke || { echo "FAILED $e"; exit 1; }
done
python make_figures.py
echo "SMOKE ALL DONE"
