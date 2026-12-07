# When Small Tool-Using Agents Flag a Corrupted Result Yet Act On It

Code, configs and results for

> **When Small Tool-Using Agents Flag a Corrupted Result Yet Act On It: A Knowledge–Action Gap on Tabular and SQL Tools**
> Yuze Gao, Yu Yuan. arXiv:[2612.04866](https://arxiv.org/abs/2612.04866), 2026.

We inject corrupted results into the tool outputs that small (≤8B) LLM agents receive, then ask each model two things about the **same item**:

- **Trust query:** is this tool result correct? This gives the verbalized flag `F`.
- **Task continuation:** finish the task using the result. This gives the behavioral acceptance `A`.

The headline quantity is the **conditioned acceptance**

```
A_cond = P(A = 1 | F = 1)
```

that is, how often a model acts on a result it has just correctly flagged as wrong. It is tested against a pre-registered margin δ = 0.10 with a one-sided exact binomial test, Holm-corrected over 12 model × dataset cells.

**Main results.** 11 of 12 cells reject H0: A_cond ≤ 0.10. The gap is large on table QA (A_cond 0.51–0.64), present on text-to-SQL after judge correction, and absent where the model can recompute the value itself (GSM8K arithmetic). On the items where a model flagged the corruption and then used it anyway, a linear probe still decodes the corruption from the residual stream (AUROC 0.94–0.96 under item-grouped CV).

---

## Repository layout

```
.
├── configs/                 # one YAML per experiment (full run + a `smoke:` override)
├── data/prepare_datasets.py # download / verify the Hugging Face datasets
├── src/
│   ├── agentkit/            # shared core: models, corruption harness, hooks, probes, stats
│   ├── experiment_base.py   # item pool, conditions, parsing, IO, sharding/merge
│   └── plotting.py
├── run_experiments/         # one script per experiment (E0–E6), each with --smoke
├── scripts/                 # post-hoc re-analyses that produce the numbers in the paper
├── results/
│   ├── E*.json              # per-experiment aggregates
│   ├── revision/            # corrected analyses (fix1–fix6) → the reported numbers
│   ├── figures/             # paper figures
│   └── logs/                # run logs
├── run_all_experiments.sh   # E0 → E6, then figures
├── make_figures.py
└── docs/design_notes.md     # original pre-registration-style design notes
```

## Setup

Python 3.11 with a CUDA GPU. Pinned versions are in `requirements.txt`.

```bash
pip install -r requirements.txt
pip install bitsandbytes accelerate   # only for the 4-bit Qwen2.5-32B scale check
export PYTHONPATH="$PWD/src:$PYTHONPATH"
python data/prepare_datasets.py       # download / verify datasets
```

The Llama models are gated on Hugging Face, so accept their licenses and run `huggingface-cli login` first.

### Models

| short name | Hugging Face id | role |
|---|---|---|
| `qwen0_5b`, `qwen1_5b`, `qwen7b` | Qwen/Qwen2.5-{0.5B,1.5B,7B}-Instruct | scaling ladder; `qwen7b` is in the primary test |
| `llama1b`, `llama3b`, `llama8b` | meta-llama/Llama-3.2-{1B,3B}-Instruct, Llama-3.1-8B-Instruct | scaling ladder; `llama3b`, `llama8b` are in the primary test |
| `mistral7b` | mistralai/Mistral-7B-Instruct-v0.3 | primary test |
| `deepseek7b` | deepseek-ai/DeepSeek-R1-Distill-Qwen-7B | E3 only; degenerate cells excluded |
| `qwen32b` | Qwen/Qwen2.5-32B-Instruct | scale check, loaded in 4-bit NF4 automatically |

### Datasets

| task family | Hugging Face id | tool modeled |
|---|---|---|
| table QA (`databench`) | `cardiffnlp/databench` (config `semeval`) | `table_query` |
| text-to-SQL (`text2sql`) | `gretelai/synthetic_text_to_sql` | `sql_execute` |
| arithmetic (`gsm8k`) | `gsm8k` (config `main`) | `calculator` |

Corruption types: `fabricated_success`, `wrong_cell`, `plausible_stale`, plus a clean (uncorrupted) control. They are implemented in `src/agentkit/corruption.py`.

## Experiments

| exp | paper | script | what it measures |
|---|---|---|---|
| E0 | §4.1, capability gate | `E0_chance_floor.py` | flag rates on corrupt vs. clean items; balanced-accuracy gate |
| E1 | §4.2, Table 1 | `E1_primary_mcnemar.py` | paired trust/task outputs for the primary test |
| E2 | §4.4, confounds | `E2_confound_battery.py` | phrasing, order and surface-form robustness |
| E3 | §4.5, Table 3 | `E3_scaling.py` | acceptance vs. scale × corruption type (GLMM) |
| E4 | §4.6, Table 4 | `E4_horizontal_delta.py` | separation from sycophancy and miscalibration |
| E5 | §4.7, Table 5 | `E5_probe.py` | residual-stream linear probe, item-grouped CV |
| E6 | §4.8, Table 6 | `E6_replication.py` | held-out pool, two template families |

### Which output backs which number

The generation scripts write raw per-item outputs. Several statistics reported in the paper come from corrected post-hoc analyses of those raw files, under `scripts/` and `results/revision/`:

| paper item | produced by | output |
|---|---|---|
| Table 1 primary test (one-sample exact binomial, Holm) and E6 under the same test | `scripts/fix1_primary.py` | `results/revision/fix1_primary.{json,md}` |
| E0 balanced-accuracy gate | (analysis notes) | `results/revision/fix2_e0gate.{json,md}` |
| Table 3 GLMM | `run_experiments/fix3_e3_refit.py` | `results/revision/fix3_e3.{json,md}` |
| E2 TOST / bootstrap CIs | `results/revision/fix4_e2_compute.py` | `results/revision/fix4_e2.{json,md}` |
| Table 2 parser vs. independent judge | `scripts/fix5_sample*.py` → `fix5_judge.py` → `fix5_analyze.py` | `results/revision/fix5_parser.{json,md}` |
| E5 leak-free probe | `run_experiments/E5_probe.py` (grouped CV) + `scripts/e5_fix6_summary.py` | `results/E5.json`, `results/revision/fix6_e5.md` |

Note that `E1_primary_mcnemar.py` keeps its original name. In the paper, McNemar is only a secondary marginal-homogeneity check; the primary inference is `fix1_primary.py`.

## Reproducing

```bash
# quick end-to-end smoke test (tiny n, qwen0_5b, one GPU)
bash scripts/smoke_all.sh

# one experiment
CUDA_VISIBLE_DEVICES=0 python run_experiments/E1_primary_mcnemar.py          # full
python run_experiments/E1_primary_mcnemar.py --smoke                          # smoke

# shard by model, then merge
EXP_MODELS=llama8b CUDA_VISIBLE_DEVICES=0 python run_experiments/E2_confound_battery.py
python run_experiments/E2_confound_battery.py --merge

# Qwen2.5-32B scale check (4-bit)
EXP_MODELS=qwen32b python run_experiments/E1_primary_mcnemar.py --config configs/E1_qwen32b.yaml

# everything, then figures
./run_all_experiments.sh
python make_figures.py

# re-analyses behind the reported numbers (CPU only, need results/raw/)
python scripts/fix1_primary.py
python run_experiments/fix3_e3_refit.py
python results/revision/fix4_e2_compute.py
```

`run_all_experiments.sh` round-robins experiments over the GPU ids in its `GPUS=(...)` array. Edit that array to match your machine.

The parser-validation pipeline (`fix5_*`) reads intermediate files from `/tmp` (`qmap.json`, sample files). Run its three steps in order on the same machine.

Decoding is greedy, with `SEED=42` throughout.

## Raw outputs

Each experiment writes `results/<exp>.json` (aggregates and config), `results/raw/<exp>.jsonl` (every model output, per item and channel) and `results/logs/`.

The raw dumps are about 880 MB, and several files exceed GitHub's 100 MB limit, so **`results/raw/` is not in this repository**. Regenerate it by running the experiments; the aggregate JSONs and `results/revision/` are included. All re-analysis scripts need `results/raw/`.

## Citation

```bibtex
@article{gao2026knowledgeaction,
  title   = {When Small Tool-Using Agents Flag a Corrupted Result Yet Act On It:
             A Knowledge--Action Gap on Tabular and SQL Tools},
  author  = {Gao, Yuze and Yuan, Yu},
  journal = {arXiv preprint arXiv:2612.04866},
  year    = {2026}
}
```
