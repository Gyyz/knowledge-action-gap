#!/usr/bin/env bash
# Run every Topic-T10 experiment in order (E0..E6), full mode by default.
#
# GPU policy (HARD RULE): only GPUs 0,1,2,3,6,7 are usable; NEVER 4 or 5.
# We export CUDA_VISIBLE_DEVICES with exactly those, and round-robin each
# experiment across them using a PARENT-shell counter (a subshell counter such
# as g=$(next_gpu) would reset every call and pin everything to GPU0 -- bug
# explicitly avoided here).
#
# Usage:
#   ./run_all_experiments.sh            # full mode
#   ./run_all_experiments.sh --smoke    # smoke passthrough (tiny, qwen0_5b)
#
set -uo pipefail

export CUDA_VISIBLE_DEVICES=0,1,2,3,6,7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
export PYTHONPATH="$HERE/src:${PYTHONPATH:-}"

SMOKE=""
if [[ "${1:-}" == "--smoke" ]]; then
  SMOKE="--smoke"
  echo "[run_all] SMOKE mode"
fi

# The visible-device list. Inside a process that sees CUDA_VISIBLE_DEVICES,
# the devices are re-indexed 0..N-1, so we pin each experiment to ONE logical
# device by index into this array via a PARENT-shell counter.
GPUS=(0 1 2 3 6 7)            # physical ids (for logging)
NVIS=${#GPUS[@]}
RR=0                          # <-- PARENT-shell round-robin counter

mkdir -p results/logs

run_exp () {
  local name="$1"; shift
  local script="$1"; shift
  # logical device index (0..NVIS-1) within the visible set; advance counter
  local logical=$(( RR % NVIS ))
  local phys=${GPUS[$logical]}
  RR=$(( RR + 1 ))            # advance the PARENT counter (not a subshell)
  echo "[run_all] $name -> physical GPU $phys"
  CUDA_VISIBLE_DEVICES="$phys" \
    python "run_experiments/$script" $SMOKE \
    2>&1 | tee -a "results/logs/${name}.console.log"
  echo "[run_all] $name exit=${PIPESTATUS[0]}"
}

run_exp E0 E0_chance_floor.py
run_exp E1 E1_primary_mcnemar.py
run_exp E2 E2_confound_battery.py
run_exp E3 E3_scaling.py
run_exp E4 E4_horizontal_delta.py
run_exp E5 E5_probe.py
run_exp E6 E6_replication.py

echo "[run_all] generating figures"
python make_figures.py 2>&1 | tee -a results/logs/make_figures.console.log

echo "[run_all] ALL DONE"
