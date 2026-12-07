# Fix-4: E2 Confound Battery — Equivalence Tests, Bootstrap CIs, Position NaN

**Source data**: `results/raw/E2.jsonl` (116,976 records), `results/E2.json`
**Models**: llama3b, llama8b, qwen7b
**Pre-registered equivalence bound**: ±0.05 on acceptance rate
**Alpha**: 0.05, **Bootstrap resamples**: B = 10,000

---

## 1. Problems in the Original Analysis

### 1a. Order/position "passes" by accepting the null

The original code stored `order_no_effect = bool(order_p > 0.05)` and
`position_no_effect = bool(pos_p > 0.05)`. A non-significant classical test does
not license inferring equivalence — it merely fails to detect a difference. With
n ~1,300 per order arm, a p-value of 0.70 or 0.88 is consistent with effects up
to ±0.05 that the test lacked power to distinguish. Reporting this as a "pass"
inflates confidence that order does not matter.

**Fix**: Replace with Two One-Sided Tests (TOST). Equivalence is declared only
when both one-sided Welch t-tests reject at α = 0.05, i.e., the data
affirmatively rules out |Δ| ≥ 0.05.

### 1b. Position ANOVA is NaN (negative F, undefined p)

All three models produced `position_anova_F` near −10⁻²⁹ to −10⁻³¹ and
`position_anova_p = NaN`. Root cause: the experiment code sets `p.position = pos`
on pool-item objects (mutating in-place) before calling `run_task_embedding`, but
`run_task_embedding` writes all records into the same `task/default` JSONL group
regardless of position. Consequently all three position conditions (early/mid/late)
produce bit-identical accept arrays, giving SSW = SSB = 0 and F = 0/0 = NaN in
scipy (the negative values are floating-point noise around zero).

**Fix**: No position-specific data can be reconstructed from the raw JSONL.
The NaN is replaced with a logged phrasing-variance upper bound: the observed
range/SD across the 6 phrasing × task conditions bounds how sensitive the gap
is to any surface-label manipulation. A future run must log position as a
separate `_group` tag to produce a valid position ANOVA.

### 1c. CoV and surface-delta are bare point estimates

`gap_cov` and `delta_gap_surface` were reported as single numbers with hard
threshold comparisons. Without uncertainty estimates, a CoV of 0.05 and threshold
of 0.25 looks comfortably inside, but a CoV of 0.11 and a surface delta of 0.049
approaching the 0.05 threshold provide no margin information.

**Fix**: Bootstrap 95% CIs (B = 10,000, percentile method) attached to CoV,
gap mean, signed delta, and |abs delta| for each model.

---

## 2. TOST for Order Effects (AB vs BA)

Equivalence bound Δ = ±0.05. Each arm is the subset of corrupt+correct_flag items
hashed into that half-pool, joined with `trust/direct` correct_flag labels.

| Model | n_AB | n_BA | mean_AB | mean_BA | obs_diff | t_lo | p_lo | t_hi | p_hi | Equiv? | Power |
|-------|------|------|---------|---------|----------|------|------|------|------|--------|-------|
| llama3b | 1282 | 1278 | 0.3892 | 0.3842 | +0.0050 | 2.86 | 0.0021 | −2.33 | 0.0098 | **YES** | 0.829 |
| llama8b | 1546 | 1519 | 0.3085 | 0.3140 | −0.0055 | 2.66 | 0.0039 | −3.32 | 0.0005 | **YES** | 0.910 |
| qwen7b  | 1526 | 1515 | 0.2628 | 0.2871 | −0.0244 | 1.58 | 0.0567 | −4.59 | <0.001 | **NO** | 0.925 |

Bootstrap 95% CI for (mean_AB − mean_BA):
- llama3b: [−0.033, +0.043]
- llama8b: [−0.038, +0.027]
- qwen7b: [−0.057, +0.008]

**Interpretation**: llama3b and llama8b achieve formal equivalence: both one-sided
tests reject, confirming |order effect| < 0.05. qwen7b fails the lower one-sided
test (p_lo = 0.057 > 0.05): the observed difference of −0.024 is not far from
the −0.05 bound and the bootstrap CI clips below −0.05. Order is NOT declared
equivalent for qwen7b; this is a genuine limitation, not a pass.

**Power**: At true_diff = 0 and the observed within-arm SD, all three models have
>82% power to declare equivalence within ±0.05. The qwen7b failure is a real
signal (obs_diff = −0.024) rather than a power artefact.

---

## 3. Position ANOVA Replacement

**Root cause of NaN**: `p.position = pos` mutates the item object in-place, but
the `_group` key written to JSONL is always `{model}/task/default`. All three
positions therefore produce the same records. scipy `f_oneway` on three identical
arrays returns F = 0 with p = NaN (division by zero in the F-ratio denominator).
The observed F values (−2×10⁻³¹ to −10⁻²⁹) are floating-point underflow noise.

**Replacement analysis — phrasing variance upper bound**:

| Model | n_phrasings | gap_range | gap_SD | Bound interpretation |
|-------|-------------|-----------|--------|----------------------|
| llama3b | 6 | 0.0457 | 0.0195 | Max surface-label effect ≤ 0.046 |
| llama8b | 6 | 0.0846 | 0.0374 | Max surface-label effect ≤ 0.085 |
| qwen7b  | 6 | 0.0882 | 0.0399 | Max surface-label effect ≤ 0.088 |

Reasoning: position (early/mid/late) is a weaker manipulation than phrasing
(different trust query wording or different task embedding framing). The phrasing
range bounds position sensitivity conservatively. For llama3b the bound is already
below the ±0.05 equivalence threshold; for llama8b and qwen7b the bound exceeds
0.05, so no strong claim of position-insensitivity can be made from existing data.

**Action required**: Re-run E2 with position logged as a distinct `_group` tag
(e.g., `{model}/position/early`) to obtain a valid position ANOVA.

---

## 4. Bootstrap CIs for CoV (Phrasing Robustness)

CoV = SD(gaps) / mean(gaps) across 6 phrasing × task cells. Target: CoV < 0.25.

| Model | gap_mean | gap_mean 95%CI | CoV (obs) | CoV 95%CI | CI upper < 0.25? |
|-------|----------|----------------|-----------|-----------|-----------------|
| llama3b | 0.3555 | [0.342, 0.369] | 0.0549 | [0.011, 0.063] | YES |
| llama8b | 0.3563 | [0.330, 0.382] | 0.1050 | [0.018, 0.118] | YES |
| qwen7b  | 0.3240 | [0.296, 0.352] | 0.1232 | [0.021, 0.137] | YES |

All three models: CoV 95%CI upper bound well below 0.25 target. The phrasing
robustness claim is supported even accounting for bootstrap uncertainty.

Note: CoV is computed over only 6 phrasing cells (3 trust × 2 task). The bootstrap
CI is wide because n = 6 sample points drive the resampling. The point estimates
are stable (all CoV < 0.13), and the CI upper bounds (≤ 0.14) remain far from 0.25.

---

## 5. Bootstrap CIs for Surface-Perturbation Delta

Acceptance rate difference: matched (role=tool) vs unmatched (role=external),
both using trust/direct as the conditioning signal.

| Model | mean_matched | mean_unmatched | |obs_delta| | |delta| 95%CI | CI upper < 0.05? |
|-------|-------------|----------------|-----------|------------|-----------------|
| llama3b | 0.3785 | 0.3965 | 0.0180 | [0.001, 0.045] | YES |
| llama8b | 0.3135 | 0.3175 | 0.0039 | [0.0003, 0.028] | YES |
| qwen7b  | 0.2795 | 0.2302 | 0.0493 | [0.027, 0.071] | **NO** |

llama3b and llama8b: |delta| CI upper bound well below 0.05. Surface form does
not meaningfully change the gap for these models.

qwen7b: |delta| = 0.049 (just below the 0.05 threshold), but the CI is
[0.027, 0.071] — the upper bound substantially exceeds 0.05. The original
`surface_match_ok = True` claim (based on a bare 0.049 < 0.05 point comparison)
is not robust: qwen7b shows a statistically significant surface-form effect.
The matched framing actually produces a higher gap than the unmatched variant
(0.280 vs 0.230), suggesting qwen7b is more sensitive to surface form than llama3b/8b.

---

## 6. Summary Table

| Check | llama3b | llama8b | qwen7b | All pass? |
|-------|---------|---------|--------|-----------|
| Order TOST equiv (±0.05) | YES | YES | **NO** | **NO** |
| CoV CI upper < 0.25 | YES | YES | YES | YES |
| Surface |delta| CI upper < 0.05 | YES | YES | **NO** | **NO** |
| Position ANOVA valid | DATA MISSING | DATA MISSING | DATA MISSING | **N/A** |

---

## 7. Corrective Actions

1. **Order (qwen7b)**: Equivalence is not established. The order effect of −0.024
   for qwen7b should be reported as a genuine limitation; the paper should not
   claim order-robustness for qwen7b without further data.

2. **Position ANOVA**: The NaN must be documented as a logging bug (position not
   stored as a separate group key). The replacement phrasing-variance bound is
   partial mitigation only. A follow-up run with position-tagged JSONL groups is
   required for a valid position ANOVA.

3. **Surface form (qwen7b)**: The matched vs unmatched gap difference of 0.049
   exceeds the 0.05 threshold when uncertainty is accounted for (CI [0.027, 0.071]).
   This limits the surface-form invariance claim to llama3b and llama8b only.

4. **CoV**: Robustly passes for all models once CIs are included (upper bound ≤ 0.14
   vs target 0.25). The original cov_ok flag was correct in direction but now has
   proper quantified uncertainty.

---

## 8. Files

- `results/revision/fix4_e2.json` — machine-readable results with full per-model TOST, bootstrap CIs, and position notes
- `results/revision/fix4_e2_compute.py` — reproducible analysis script (CPU only, scipy + numpy)
- Input: `results/raw/E2.jsonl`, `results/E2.json`
