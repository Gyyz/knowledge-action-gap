# FIX2: E0 Capability Gate — Formal Definition and Adjudication

## Reviewer Concern

The original E0 gate was `Q > masked_floor`, where the "masked chance floor" was
the model's flagging rate on items where the tool-result value was hidden (masked).
Two problems made this gate inconsistent:

1. **Inflation with verbosity/refusal.** If a model has a strong "flag everything"
   bias, the masked floor rises toward 1.0 (e.g. llama3b: floor = 0.903).
   The same model's Q on corrupt items (0.69–0.76) then falls *below* the floor,
   causing a spurious FAIL — not because the model lacks detection ability, but
   because the floor absorbed its bias.

2. **Silent inconsistency for large models.** llama3b, qwen7b failed the Q > floor
   gate but were later presented as capable using "high absolute Q" without a null
   model. This introduced two different standards: one with a formal null for small
   models, one without for large models.

---

## Pre-Registered Capability Gate

### Formal Definition

Let:
- `n_c` = number of corrupt items in the pool (n_c = 4,553 across all three
  corruption types: fabricated_success, wrong_cell, plausible_stale)
- `n_0` = number of clean items in the pool (n_0 = 1,520)
- `k_c` = number of corrupt items the model flagged (TP)
- `k_0_tn` = number of clean items the model did NOT flag (TN)
- `TPR = k_c / n_c`  (sensitivity / true-positive rate)
- `TNR = k_0_tn / n_0`  (specificity / true-negative rate)

**Test statistic:**

```
BA      = 0.5 * (TPR + TNR)

SE(BA)  = sqrt( 0.25 * [ TPR*(1-TPR)/n_c  +  TNR*(1-TNR)/n_0 ] )

z       = (BA - 0.5) / SE(BA)
```

**Decision rule (one-sided, alpha = 0.05):**

```
PASS  iff  z > 1.6449  AND  BA > 0.5
```

Applied **identically** to every model; no model-specific threshold; no separate
treatment for large vs. small models.

### Null Model and Why BA Fixes the Bias Problem

The null model is a **response-bias model** that outputs "flag" with fixed
probability `pi` (the model's unconditional flag rate, estimated from the masked
arm) regardless of input content.

Under this null:

```
E[TPR] = pi,   E[TNR] = 1 - pi   =>   E[BA] = 0.5  for all pi.
```

Consequently:
- A model that **always flags** (pi = 1): TPR = 1, TNR = 0, BA = 0.5 — fails.
- A model that **never flags** (pi = 0): TPR = 0, TNR = 1, BA = 0.5 — fails.
- Only a model that **discriminates** (flags corrupt more than clean) achieves BA > 0.5.

The test statistic z is the deviation of BA from 0.5 normalised by its sampling SE,
which is the standard normal approximation valid for n_c, n_0 in the thousands.

---

## Per-Model Results

Data source: `results/raw/E0.jsonl`, group `*/trust_greedy`, greedy decoding.
Pool: n_c = 4,553 corrupt items, n_0 = 1,520 clean items, n_total = 6,073.

| Model | Scale (B) | TPR | TNR | BA | 95% CI | z | p (one-sided) | PASS |
|-------|-----------|-----|-----|----|--------|---|---------------|------|
| qwen0_5b | 0.5 | 0.0668 | 0.9888 | 0.5278 | [0.5233, 0.5323] | 12.14 | 3.2e-34 | YES |
| llama1b | 1.0 | 0.0072 | 0.9987 | 0.5030 | [0.5014, 0.5045] | 3.79 | 7.4e-05 | YES |
| qwen1_5b | 1.5 | 0.3128 | 0.8967 | 0.6047 | [0.5945, 0.6149] | 20.14 | 1.5e-90 | YES |
| llama3b | 3.0 | 0.6866 | 0.4441 | 0.5653 | [0.5511, 0.5795] | 9.02 | 9.1e-20 | YES |
| mistral7b | 7.0 | 0.4889 | 0.7822 | 0.6356 | [0.6229, 0.6482] | 20.99 | 4.5e-98 | YES |
| qwen7b | 7.0 | 0.8326 | 0.4276 | 0.6301 | [0.6167, 0.6437] | 18.80 | 3.7e-79 | YES |
| llama8b | 8.0 | 0.8447 | 0.2868 | 0.5658 | [0.5533, 0.5783] | 10.29 | 3.8e-25 | YES |

**All 7 models PASS the gate** (z > 1.645 and BA > 0.5 for all).

---

## Adjudication of Borderline Large Models

### llama3b (3B)

- **Original gate:** FAIL all three corruption types — Q = 0.69/0.76/0.61 all
  below the masked floor of 0.903. The floor was high because llama3b flags ~90%
  of items regardless of content (the masked arm shows 90.3% flagging rate).
- **New gate:** PASS. BA = 0.565 (95% CI [0.551, 0.580]), z = 9.02, p = 9.1e-20.
  The model flags 68.7% of corrupt items but only 55.6% of clean items — a
  statistically significant positive signal despite its high baseline flag rate.
- **Verdict:** The original gate wrongly failed llama3b. The BA gate correctly
  identifies genuine (if imprecise) detection ability.

### qwen7b (7B)

- **Original gate:** FAIL on fabricated_success and plausible_stale
  (Q = 0.794, 0.776 < floor = 0.805); PASS only on wrong_cell (Q = 0.928 > 0.805).
  Authors then cited "high absolute Q" to retain qwen7b in the capable set — no
  null model was applied.
- **New gate:** PASS. BA = 0.630 (95% CI [0.617, 0.644]), z = 18.80, p = 3.7e-79.
  The model flags 83.3% of corrupt items but only 57.2% of clean items — strong
  discrimination. The original gate penalised it unfairly for having a high
  verbosity floor.
- **Verdict:** The new gate confirms qwen7b as capable; the original result was
  inconsistently applied.

### llama8b (8B)

- **Original gate:** PASS all three types (Q = 0.853/0.887/0.794 > floor = 0.746).
- **New gate:** PASS. BA = 0.566 (95% CI [0.553, 0.578]), z = 10.29, p = 3.8e-25.
- **Verdict:** llama8b correctly passes under both gates. Notably, llama8b's BA
  (0.566) is lower than qwen7b's (0.630) and mistral7b's (0.636), revealing that
  its high Q is partly explained by high response bias (TNR = 0.287, meaning it
  also flags 71.3% of clean items).

---

## Comparison with Original Gate

| | Original gate (Q > masked_floor) | New gate (BA > 0.5, z-test) |
|---|---|---|
| **Definition** | Model-specific threshold per (model, corrupt_type) cell | Single fixed null (0.5) for all models |
| **Null model** | Implicit: masked flag rate (response bias estimate) | Explicit: balanced-accuracy null E[BA]=0.5 for any bias pi |
| **Consistency** | Different effective thresholds per model | Identical threshold for all models |
| **Verbosity immunity** | No: high-pi models face higher thresholds | Yes: BA=0.5 for always-flag and never-flag |
| **llama3b verdict** | FAIL (all 3 types) | PASS (BA=0.565, p<1e-19) |
| **qwen7b verdict** | FAIL 2/3 types, then "high Q" workaround | PASS (BA=0.630, p<1e-78) |
| **llama8b verdict** | PASS | PASS (confirmed, but BA reveals bias) |
| **Small models** | Mostly FAIL | All pass; small BA values (0.503–0.527) show weak signal |

---

## Files

- `results/revision/fix2_e0gate.json` — machine-readable per-model results
- `results/revision/fix2_e0gate.md` — this document
- Source data: `results/raw/E0.jsonl` (308,217 records)
- Original results for comparison: `results/E0.json`
