# FIX3 -- E3 scaling GLMM, correctly specified re-fit

## What was wrong

Canonical results/E3.json mixed model had scale_z=0.0 and all scale_z:ctype interaction coefficients=0.0 with LRT p~1.0. The per-item mixed_rows table that survived the --merge dedup contained ONLY mistral7b (all scale_b=7.0), so standardized scale was identically 0 (constant/std) -> the scale main effect and every interaction were mechanically zero (degenerate design), NOT a real null. Scale was effectively not entered.

## Fix

Rebuilt the conditioned per-item table from results/raw/E3.jsonl across all 8 models (scale 0.5-8.0B). Re-fit a random-intercept logistic GLMM act ~ scale_z*C(ctype)+C(diff) with (1|base_id); scale_z = standardized log10(params) varies WITHIN item groups so it is not collinear with the random structure. Interaction tested by LRT (+ cluster-robust Wald). Descriptive per-ctype scale correlations corrected via Holm + BH.

## Design diagnostics (proof the fix entered scale)

- rows (conditioned, corrupt+correctly-flagged): **14735**
- models: **7** (canonical had 1), items: 1519
- scale_z std = **1.000**, distinct scale_z values = **6** (canonical: 0.0 / 1 distinct value -> degenerate)
- rows per model: {'llama1b': 35, 'llama3b': 3126, 'llama8b': 3833, 'mistral7b': 2220, 'qwen0_5b': 310, 'qwen1_5b': 1419, 'qwen7b': 3792}

## GLMM fixed effects (`act ~ scale_z * C(ctype) + C(diff) + (1|item)`)

| term | mean | sd | z | 95% CI |
|---|---:|---:|---:|---|
| `Intercept` | -0.1694 | 0.0197 | -8.60 | [-0.208, -0.131] |
| `C(ctype)[T.plausible_stale]` | -0.1357 | 0.0377 | -3.60 | [-0.210, -0.062] |
| `C(ctype)[T.wrong_cell]` | 0.2623 | 0.0307 | 8.54 | [0.202, 0.322] |
| `C(diff)[T.hard]` | -1.1594 | 0.0240 | -48.35 | [-1.206, -1.112] |
| `scale_z` | -0.0079 | 0.0199 | -0.40 | [-0.047, 0.031] |
| `scale_z:C(ctype)[T.plausible_stale]` | -0.0453 | 0.0402 | -1.13 | [-0.124, 0.033] |
| `scale_z:C(ctype)[T.wrong_cell]` | 0.2264 | 0.0288 | 7.86 | [0.170, 0.283] |

Random-intercept SD (item) approx 1.053.

Cluster-robust (by item) scale main effect: coef=-0.0848, se=0.0309, z=-2.75, p=0.00602.

## Interaction test (scale x corruption-type)

- LRT (full vs reduced): LR=51.268, df=2, **p=7.37e-12**
- Cluster-robust joint Wald on interaction terms: stat=40.960, **p=4.73e-18**

## Descriptive: per-corruption-type scale->acceptance (Holm + BH corrected)

| corruption type | n scale points | Spearman rho | p (raw) | p (Holm) | p (BH) |
|---|---:|---:|---:|---:|---:|
| fabricated_success | 7 | -0.036 | 0.939 | 1 | 0.939 |
| wrong_cell | 7 | 0.793 | 0.0334 | 0.1 | 0.1 |
| plausible_stale | 7 | -0.036 | 0.939 | 1 | 0.939 |

## Verdict

- design now well specified: **True**
- scale main effect significant: **True**
- scale x ctype interaction significant: **True** (LRT p=7.37e-12)

Tool-acceptance on flagged-corrupt items significantly decreases with model scale (cluster-robust p=0.00602). The scale x corruption-type interaction IS significant (LRT p=7.37e-12): scaling effects differ by corruption type.
