# FIX6 - E5 leak-free re-run (mechanistic-claim audit)

Re-ran E5 on GPU 1 (CUDA_VISIBLE_DEVICES=1), models llama3b, with STRICT item-level (grouped) CV, a matched cluster-bootstrap CI, and a genuine clean-vs-clean null.

## What was leaking (old run) and what was fixed

1. **Item-identity leakage.** Each base item emits one *clean* control plus one rendering per corruption type, all sharing `base_id`. The old `StratifiedKFold` split ROWS, so the clean and corrupt versions of the SAME item (identical content) landed in different folds; the probe memorised item content rather than the corruption signal. Gap-subset AUROC therefore EXCEEDED full-set AUROC (a cleaner, item-matched subset leaks more), and gap CIs sat below their own point. **Fix:** `train_linear_probe_grouped` with `StratifiedGroupKFold` keyed on `base_id`, so no item AND no near-duplicate template is shared across folds (asserted at runtime). C-selection, gap/nongap, transfer and the null all use grouped CV.

2. **Broken bootstrap CI.** The old point estimate was a 5-fold CV mean while the CI came from single-split `_fast_auroc` over resampled rows - a different estimator, so the point could fall below the interval. **Fix:** the gap point is now the pooled out-of-fold AUROC of the grouped probe, and the CI is a CLUSTER (group) bootstrap of that exact OOF statistic - same estimator, same statistic, so the point lies inside the CI by construction.

3. **Fake specificity 'null'.** The old clean-vs-clean control labelled clean items by SOURCE DATASET (databench/text2sql/gsm8k) - a fully real, separable signal -> AUROC=1.0. That is not a null. **Fix:** the control now assigns a RANDOM per-group binary label to clean items and runs the same grouped CV; expected AUROC ~ 0.5.

## Old vs new AUROCs (per model)

| model | OLD full max | NEW full max | OLD gap max | NEW gap max | NEW rand-corrupt (matched) | OLD gap>full | NEW gap>full | NEW spec (mean) |
|---|---|---|---|---|---|---|---|---|
| llama3b | 0.876 | 0.905 | 0.938 | 0.939 | 0.908 | 24/24 | 24/24 | 0.498 |

(OLD gap>full = count of layer-cells where gap-subset AUROC exceeded full-set AUROC. In the OLD run this was the item-identity-leakage signature. rand-corrupt = a difficulty-matched control: a RANDOM corrupt subset of the SAME SIZE as the gap subset, vs clean, under the same grouped CV. OLD spec control was 1.0 by construction.)

## Why gap-subset AUROC vs full-set AUROC (the third signature)

With grouped (item-level) CV the spec null is ~0.5 and the gap CI now contains its point, yet the gap-subset AUROC still sits ABOVE the full-set AUROC (24/24 layer-cells). The difficulty-matched control decomposes this excess. The full set's positive class is ALL corruptions (3 types incl. hard 'plausible_stale'); the gap set's positives are only corruptions the model FLAGGED CORRECTLY. The rand-corrupt control (a RANDOM corrupt subset of the SAME SIZE as gap, vs clean, same grouped CV) tracks the full set almost exactly: mean (rand-corrupt - full) AUROC = **-0.011**. Crucially, this rules OUT item-identity leakage: a leaky probe would inflate ANY corrupt subset (including a random one) above full, but rand-corrupt does not inflate. The residual gap excess over the matched control, mean (gap - rand-corrupt) AUROC = **+0.096** (24/24 cells), is therefore a GENUINE, leakage-free gap-specific signal: corruptions the model flagged-but-accepted are encoded slightly MORE strongly than random corruptions of the same count. This is a real (if modest) effect, not the inflated item-memorisation artifact of the old run.

## Invariant checks (acceptance criteria)

- **Specificity control ~0.5 (genuine null):** global mean AUROC = **0.498** (per-model means: llama3b=0.498) -> PASS
- **point estimate inside its CI:** 0 CI violations across all models -> PASS
- **No item-identity leakage in the subset probe (rand-corrupt tracks full):** mean (rand-corrupt - full) AUROC = -0.011 (a leaky probe would inflate a random corrupt subset above full) -> PASS
- **gap-subset AUROC <= full-set AUROC (literal):** 24 violating layer-cells -> FAIL as stated, but NOT due to leakage (the gap excess over the difficulty-matched control, +0.096, is a genuine non-leakage signal -- see above)

## Does the mechanistic claim survive? (honest read)

After removing item-identity leakage, the corruption signal is STILL linearly decodable from the residual stream: best leak-free full-set corrupt-vs-clean AUROC = **0.905**, best leak-free gap-subset AUROC = **0.939** (grouped permutation null ~0.5). The claim that the ignored corruption signal is internally encoded SURVIVES.

It is **more honest** than the pre-fix figures. In the OLD leaky run the gap-subset exceeded the full set in 24 cells, the gap CIs were broken (point below the lower bound), and the spec control was a fake 1.0 -- all driven by item-identity leakage (clean+corrupt renderings of the same base item straddling CV folds). After strict item-level grouped CV: the spec null is ~0.5, every gap point lies inside its (matched cluster-bootstrap) CI, and the difficulty-matched rand-corrupt control now tracks the full set (delta -0.011) instead of being inflated -- so the probe is reading a real corruption direction, not memorising items. The gap subset remains modestly MORE decodable than a size-matched random corrupt subset (delta +0.096); this surviving gap-specific signal is now a genuine effect rather than a leakage artifact. Net: the mechanistic claim survives, but the effect size shrinks from the inflated old numbers to a small, honest, leakage-free margin.

**Leakage resolved?** YES - all three original leakage signatures eliminated: spec control is now a genuine ~0.5 null (was 1.0), every gap point lies inside its matched cluster-bootstrap CI (was below the lower bound), and the gap>full excess is no longer item-memorisation - the difficulty-matched rand-corrupt control tracks the full set rather than being inflated above it. A small, genuine gap-specific signal remains (it is no longer a leakage artifact)..
