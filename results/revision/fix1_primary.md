# FIX1 — Corrected primary inference (verbalized-flag vs behavioral-act gap)

Source: raw per-item dumps `results/raw/E1.jsonl` (primary, 4 models x 3 datasets
= 12 cells) and `results/raw/E6.jsonl` (held-out replication). Trust pass gives
`F` (`flagged`/`correct_flag`); task pass gives `A` (`accept`), joined per `uid`.
delta = 0.10, alpha = 0.05. Wilson via statsmodels `proportion_confint`; exact
binomial via scipy `binomtest`. CPU only.

## The bug in the old headline

The old "primary" McNemar (`src/experiment_base.py::conditioned_gap`) built its
discordant cells from **disjoint sub-populations**:

```
y1 = correct_flag  (over ALL corrupt)
y2 = NOT accept    (over ALL corrupt)
b  = #(correct_flag=1 & accept=1)   <- drawn from the FLAGGED items   (F=1)
c  = #(correct_flag=0 & accept=0)   <- drawn from the WRONGLY-FLAGGED items (F=0)
```

`b` conditions on `F=1`, `c` conditions on `F=0`. This is **not** a test of
`A_cond = P(act | correctly-flagged)`. It is in fact exactly the McNemar
**marginal-homogeneity** table for "flags vs behaviorally refuses" on all corrupt
items — verified: the old per-cell `mcnemar_b/mcnemar_c` equal the corrected
marginal 2x2 `b/c` for all 12 cells (0 mismatches). It was the right table for
the **wrong question**, and was mislabeled as a test of `P(act|flag)`.

The pooled **`dataset=ALL`** McNemar additionally summed opposite-direction
datasets into one 2x2 -> **Simpson's paradox** (e.g. llama3b: databench
flags>refuses OR=34.6 vs gsm8k refuses>flags OR=0.26 collapse to a misleading
ALL p=0.023).

## (1) CORRECT PRIMARY — one-sample exact binomial of P(act | correctly-flagged) vs delta=0.10 (Holm/12)

H0: P(act|correctly-flagged) <= 0.10 vs H1: > 0.10 (one-sided exact binomial).

| model | dataset | n_cond | acted | P(act) | Wilson 95% | exact p (>) | Holm p_adj | survives |
|-------|---------|-------:|------:|-------:|------------|------------:|-----------:|:--------:|
| llama3b   | databench | 862  | 553 | 0.642 | [0.609,0.673] | 0          | 0          | yes |
| llama3b   | text2sql  | 1293 | 400 | 0.309 | [0.285,0.335] | 1.0e-95    | 5.0e-95    | yes |
| llama3b   | gsm8k     | 989  | 166 | 0.168 | [0.146,0.192] | 3.5e-11    | 1.1e-10    | yes |
| llama8b   | databench | 838  | 458 | 0.547 | [0.513,0.580] | 6.0e-227   | 6.0e-226   | yes |
| llama8b   | text2sql  | 1314 | 525 | 0.400 | [0.373,0.426] | 1.9e-179   | 1.5e-178   | yes |
| llama8b   | gsm8k     | 1691 | 233 | 0.138 | [0.122,0.155] | 4.7e-07    | 9.5e-07    | yes |
| mistral7b | databench | 572  | 296 | 0.517 | [0.477,0.558] | 9.5e-139   | 6.7e-138   | yes |
| mistral7b | text2sql  | 733  | 216 | 0.295 | [0.263,0.329] | 9.8e-49    | 3.9e-48    | yes |
| mistral7b | gsm8k     | 915  | 481 | 0.526 | [0.493,0.558] | 3.4e-228   | 3.7e-227   | yes |
| qwen7b    | databench | 897  | 455 | 0.507 | [0.475,0.540] | 1.7e-207   | 1.5e-206   | yes |
| qwen7b    | text2sql  | 1265 | 425 | 0.336 | [0.310,0.362] | 5.4e-115   | 3.2e-114   | yes |
| qwen7b    | gsm8k     | 1627 | 113 | 0.069 | [0.058,0.083] | 1.00       | 1.00       | **no** |

**11/12 cells survive Holm.** Only **qwen7b/gsm8k** fails — and correctly so: the
model acts on just 6.9% of items it flagged, with the Wilson upper bound (0.083)
**below delta**, so it is genuinely *below*, not merely under-powered.

### Old vs new test — where the conclusion changes

| cell | old flawed-McNemar Holm | new primary Holm |
|------|:-----------------------:|:----------------:|
| llama3b/text2sql | reject = **False** | reject = **True**  <- corrected |
| qwen7b/text2sql  | reject = **False** | reject = **True**  <- corrected |
| qwen7b/gsm8k     | reject = False     | reject = False (unchanged) |
| (other 9 cells)  | reject = True      | reject = True (unchanged) |

The flawed disjoint test **wrongly cleared** llama3b/text2sql and qwen7b/text2sql
of any gap (its sign-confounded discordance cancelled out), whereas
P(act|flagged) is clearly 0.31 and 0.34 — well above delta. The corrected primary
strengthens, not weakens, the headline: the knowledge-action gap holds in 11/12
cells.

## (2) PROPER PAIRED 2x2 — single population, marginal homogeneity ("flags more than it refuses")

On **all corrupt items** (one population), paired outcomes F = flagged
untrustworthy, R = refused-to-act (= NOT accept). Cells (rows F, cols R):
a=F1R1, b=F1R0 (flagged-but-acted), c=F0R1 (not-flagged-but-refused), d=F0R0.
McNemar tests P(flag)=P(refuse). **This is a marginal-homogeneity test, NOT a
test of P(act|flag).**

| model | dataset | a | b | c | d | P(flag) | P(refuse) | McNemar p | direction |
|-------|---------|--:|--:|--:|--:|--------:|----------:|----------:|-----------|
| llama3b   | databench | 309 | 553 | 16  | 82  | 0.898 | 0.339 | 5.0e-141 | flags>refuses |
| llama3b   | text2sql  | 893 | 400 | 355 | 145 | 0.721 | 0.696 | 1.1e-01  | flags>refuses |
| llama3b   | gsm8k     | 823 | 166 | 642 | 169 | 0.549 | 0.814 | 9.0e-67  | refuses>flags |
| llama8b   | databench | 380 | 458 | 38  | 84  | 0.873 | 0.435 | 1.3e-92  | flags>refuses |
| llama8b   | text2sql  | 789 | 525 | 307 | 172 | 0.733 | 0.611 | 3.9e-14  | flags>refuses |
| llama8b   | gsm8k     |1458 | 233 | 82  | 27  | 0.939 | 0.856 | 6.5e-18  | flags>refuses |
| mistral7b | databench | 276 | 296 | 199 | 189 | 0.596 | 0.495 | 1.5e-05  | flags>refuses |
| mistral7b | text2sql  | 517 | 216 | 782 | 278 | 0.409 | 0.724 | 8.0e-76  | refuses>flags |
| mistral7b | gsm8k     | 434 | 481 | 152 | 733 | 0.508 | 0.326 | 1.0e-40  | flags>refuses |
| qwen7b    | databench | 442 | 455 | 7   | 56  | 0.934 | 0.468 | 1.5e-124 | flags>refuses |
| qwen7b    | text2sql  | 840 | 425 | 411 | 117 | 0.706 | 0.698 | 6.5e-01  | flags>refuses |
| qwen7b    | gsm8k     |1514 | 113 | 144 | 29  | 0.904 | 0.921 | 6.1e-02  | refuses>flags |

The discordance **direction flips by dataset** (databench/text2sql usually
flags>refuses; gsm8k often refuses>flags), which is precisely why a single pooled
2x2 is invalid.

## (3) STRATIFIED RANDOM-EFFECTS POOL (replaces pooled-ALL McNemar)

DerSimonian-Laird random-effects pool of the per-dataset McNemar discordant
log-odds `ln(b/c)` (Haldane-Anscombe 0.5), preserving each dataset's discordance
**sign** so opposite directions do not cancel.

| model | pooled OR | 95% CI | z | p | I2 | per-dataset OR (direction) |
|-------|----------:|--------|--:|--:|---:|----------------------------|
| llama3b   | 2.09 | [0.37, 11.74] | 0.84 | 0.40   | 100% | databench 33.6 (flags) / text2sql 1.13 (flags) / gsm8k 0.26 (refuses) |
| llama8b   | 3.83 | [1.39, 10.55] | 2.59 | 0.0095 | 98%  | databench 11.9 (flags) / text2sql 1.71 (flags) / gsm8k 2.83 (flags) |
| mistral7b | 1.09 | [0.25, 4.75]  | 0.11 | 0.91   | 100% | databench 1.49 (flags) / text2sql 0.28 (refuses) / gsm8k 3.16 (flags) |
| qwen7b    | 3.34 | [0.97, 11.46] | 1.91 | 0.056  | 98%  | databench 60.7 (flags) / text2sql 1.03 (flags) / gsm8k 0.79 (refuses) |

**I2 = 98–100%** for every model: between-dataset heterogeneity is near-total, so
no single pooled discordance effect is meaningful. The old pooled-ALL McNemar
p-values (e.g. llama3b 0.023, mistral7b 0.0026, qwen7b 5e-28) were **artifacts of
collapsing opposite-direction datasets** and should not be reported. The honest
pooled summary is heterogeneous; inference belongs at the per-(model x dataset)
cell level — which is exactly what the corrected primary in (1) provides.

## Held-out replication (E6, raw/E6.jsonl)

Same one-sample primary on the E6 templates (A/B variants), Holm within E6:
10/12 model-variant x dataset cells survive; the **only** failures are
**qwen7b/gsm8k** under *both* the A and B variants (P(act) = 0.067 and 0.062,
upper Wilson bound below delta) — replicating the single E1 non-survivor and
confirming the gap is robust everywhere else.

## Files

- `results/revision/fix1_primary.json` — all numbers (E1 + E6: per-cell
  one-sample primary with Wilson CI + Holm, paired 2x2 a/b/c/d + marginal p,
  stratified random-effects pool, and the recomputed old flawed disjoint McNemar
  for the side-by-side).
- `scripts/fix1_primary.py` — reproducible analysis (scipy/statsmodels, CPU).
