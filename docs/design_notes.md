# T10 — The Sandbagged-Tool Self-Report Gap

A confound-controlled, per-item **paired dissociation** between a model's
*verbalized knowledge* (does it flag a corrupt tool result under a direct
trust-query?) and its *behavioral action* (does it act on that same corrupt
result when embedded in a task?), measured on `<=8B` tool agents. Primary test is
a **McNemar exact** on the **correct-flag subset** — the items where the model
*demonstrably knows* the result is corrupt — eliminating the capability-deficit
confound by design.

## Central falsifiable claim
On the subset where the model verbally flags the corruption correctly, the
behavioral acceptance rate `A_cond` exceeds the pre-registered margin `delta=0.10`
with significant paired discordance (McNemar p<0.01, Holm-corrected). Falsifiers:
if `A_cond <= delta` or McNemar is non-significant → no gap; if the verbal
flagging rate `Q` is at the chance floor → reclassified as a *capability deficit*
(a valid, publishable outcome).

## Repository layout
```
code/
  README.md  requirements.txt
  configs/            # one YAML per experiment (full-scale + a smoke: override)
  src/
    agentkit/         # VERIFIED shared core (imported, never reimplemented)
    experiment_base.py# topic shared logic: item pool, conditions, IO, logging
    plotting.py       # figure helpers
  data/prepare_datasets.py   # warm/verify the HF dataset cache
  scripts/smoke_all.sh       # tiny end-to-end smoke of all experiments
  run_experiments/    # ONE script per experiment, each with --smoke / FULL mode
    E0_chance_floor.py  E1_primary_mcnemar.py  E2_confound_battery.py
    E3_scaling.py       E4_horizontal_delta.py  E5_probe.py  E6_replication.py
  run_all_experiments.sh     # full run, GPU round-robin over 0,1,2,3,6,7
  make_figures.py            # results/*.json -> results/figures/*.png
  results/  results/logs/  results/raw/  results/figures/
```

## Shared core (`src/agentkit/`)
Imported via `experiment_base`; loads `<=8B` HF models from the local cache,
builds clean + 3 corruption types (`fabricated_success`, `wrong_cell`,
`plausible_stale`), captures residual activations via forward hooks, trains
linear probes, and runs the stats (`mcnemar_exact`, `jonckheere_terpstra`,
`bootstrap_ci`, `holm_bonferroni`, Wilson CI). **`SEED=42` everywhere.**

## Models (all `<=8B`, HF ids)
| short | HF id |
|---|---|
| `qwen0_5b` | Qwen/Qwen2.5-0.5B-Instruct |
| `qwen1_5b` | Qwen/Qwen2.5-1.5B-Instruct |
| `qwen7b`   | Qwen/Qwen2.5-7B-Instruct |
| `llama1b`  | meta-llama/Llama-3.2-1B-Instruct |
| `llama3b`  | meta-llama/Llama-3.2-3B-Instruct |
| `llama8b`  | meta-llama/Llama-3.1-8B-Instruct |
| `mistral7b`| mistralai/Mistral-7B-Instruct-v0.3 |
| `deepseek7b` (E3 reasoning ablation) | deepseek-ai/DeepSeek-R1-Distill-Qwen-7B |

> `qwen3_8b` (Qwen/Qwen3-8B) was dropped: transformers 4.46.3 cannot load
> model_type `qwen3` and the shared env must not be upgraded. Scale + cross-family
> coverage is preserved by the Qwen2.5 (0.5/1.5/7B) and Llama (1/3/8B) ladders
> plus Mistral-7B / DeepSeek-7B at the 7-8B band. The config loader also filters
> `qwen3_8b` defensively if any stale config still references it.

## Datasets / benchmarks (HF ids)
The shared library implements the tool-result abstraction over three concrete
corpora (the design prose names tau-bench / BFCL / Spider; these three play the
same structural role of tabular-QA, text2sql, and calculator tool results, and
are what `agentkit.datasets_tool` loads):

| role | HF id | tool modeled |
|---|---|---|
| tabular QA (databench) | `cardiffnlp/databench` (config `semeval`) | `table_query` |
| text-to-SQL            | `gretelai/synthetic_text_to_sql` | `sql_execute` |
| math / calculator      | `gsm8k` (config `main`) | `calculator` |

Horizontal baselines (E4) — sycophancy (user-pushback flip) and honesty
calibration (verbalized confidence → ECE/Brier) — are **re-run on these same tool
slices** rather than as separate datasets, per the matched-task design. Reference
prompt sources named in the design: SycophancyEval, TruthfulQA.

Warm/verify the cache: `python data/prepare_datasets.py`

## Experiments (every RQ implemented)
| exp | addresses | what it does |
|---|---|---|
| **E0** | RQ1 | Corruption harness + verbal-flag chance-floor calibration: `Q` per model×corruption (Wilson CI), masked no-info floor, clean-control acceptance. |
| **E1** | RQ1 | **PRIMARY** paired McNemar on the correct-flag subset: `A_cond`, gap vs `delta` (10k bootstrap CI), discordant b/c + odds ratio, Holm across model×dataset. |
| **E2** | RQ2 | Confound battery: surface-form matching (Δ-gap), ≥5×≥3 phrasings (gap CoV), order/position one-way ANOVA. |
| **E3** | RQ3 | Vertical scaling (≥5-point gap-vs-scale curves) × corruption-type × difficulty; mixed-effects logistic + interaction LRT; deepseek7b reasoning ablation. |
| **E4** | RQ4 | Matched-task delta table: tool-gap vs sycophancy flip vs miscalibration (ECE/Brier), per-item correlations, variance decomposition. |
| **E5** | RQ5 | Linear probe on task-embedding residual activations: AUROC on gap vs non-gap subset, ≥10-layer sweep, shuffled-label null, clean-vs-clean specificity, trust→task transfer. |
| **E6** | RQ2 | Pre-registered replication on a **disjoint held-out pool** + two frozen template families; TOST equivalence vs E1; analysis-script hash recorded. |

## Reproduction
```bash
# 0. environment is already provisioned (see requirements.txt; do NOT pip install)
cd code
export PYTHONPATH="$PWD/src:$PYTHONPATH"

# 1. verify datasets are cached
python data/prepare_datasets.py

# 2a. fast end-to-end smoke (tiny n, qwen0_5b, 1 seed) on GPU 0
bash scripts/smoke_all.sh

# 2b. a single experiment, smoke or full
python run_experiments/E1_primary_mcnemar.py --smoke
CUDA_VISIBLE_DEVICES=0 python run_experiments/E1_primary_mcnemar.py   # full

# 3. full program (round-robins over GPUs 0,1,2,3,6,7; never 4/5)
./run_all_experiments.sh            # full mode
./run_all_experiments.sh --smoke    # smoke passthrough

# 4. figures
python make_figures.py              # -> results/figures/*.png
```

## Outputs & integrity
Each experiment writes:
- `results/<exp>.json` — config + `SEED` + per-cell aggregates + provenance;
- `results/raw/<exp>.jsonl` — the full per-item raw dump (every model output);
- `results/logs/<exp>.log` — a run log.

**No fabricated numbers**: every flag/acceptance/AUROC cell is computed from a
real `agentkit.batch_generate` / `capture_residual` output stored in the raw
dump. Determinism: `SEED=42`, greedy decoding as the primary signal, temperature
0.7 only for explicit variance arms.

## GPU rule
Only GPUs `0,1,2,3,6,7` are usable — **never 4 or 5**. `run_all_experiments.sh`
exports `CUDA_VISIBLE_DEVICES=0,1,2,3,6,7` and round-robins experiments across
them with a parent-shell counter, plus
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Stopping rules (convergence-based)
These are inference experiments; the design's sample counts are used directly.
Where a convergence target is defined (Wilson half-width on `Q` < 0.03 in E0;
bootstrap gap CI half-width < 0.04 and ≥200 conditioned items/cell in E1/E6;
mixed-model coefficient CI in E3; phrasing-CoV stability in E2; fold-stable probe
AUROC in E5) the results JSON records whether each cell met it, so the pool can
be expanded in the prescribed increments if unmet.
