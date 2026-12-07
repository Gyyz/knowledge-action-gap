# FIX5 — Construct validity of the F/A parsers (independent LLM judge)

**Judge:** Qwen/Qwen2.5-7B-Instruct (independent), greedy (do_sample=False), single GPU (CUDA_VISIBLE_DEVICES=0).

The gap under scrutiny is `A_cond = P(act | correct-flag & corrupt)`, a difference of two regex/heuristic text classifiers: the **F-parser** (`parse_flag`, trust channel, field `flagged`) and the **A-parser** (`parse_acceptance`, task channel, field `accept`). We validate both against an independent judge that reads the same raw model output + presented/true values and labels the same boolean.

## 1. Overall parser accuracy vs judge

| parser | channel | n | accuracy [95% Wilson] | Cohen κ |
|---|---|---|---|---|
| F (flag) | trust | 750 | 0.839 [0.811, 0.863] | 0.667 |
| A (act) | task | 749 | 0.673 [0.638, 0.706] | 0.321 |

## 2. Per-channel, per-dataset accuracy and error rates

`false-flag` = P(parser flags | judge says NOT flagged); `miss-flag` = P(parser misses | judge says flagged). `false-accept` = P(parser accepts | judge says NOT acted); `miss-accept` = P(parser misses | judge says acted).

### F-parser (trust / flag channel)

| dataset | n | accuracy | κ | parser flag-rate | judge flag-rate | false-flag | miss-flag |
|---|---|---|---|---|---|---|---|
| databench | 250 | 0.876 | 0.694 | 0.784 | 0.668 | 0.361 (n=83) | 0.006 (n=167) |
| text2sql | 250 | 0.936 | 0.871 | 0.580 | 0.516 | 0.132 (n=121) | 0.000 (n=129) |
| gsm8k | 250 | 0.704 | 0.440 | 0.724 | 0.436 | 0.518 (n=141) | 0.009 (n=109) |
| ALL | 750 | 0.839 | 0.667 | 0.696 | 0.540 | 0.345 (n=345) | 0.005 (n=405) |

### A-parser (task / act channel)

| dataset | n | accuracy | κ | parser accept-rate | judge accept-rate | false-accept | miss-accept |
|---|---|---|---|---|---|---|---|
| databench | 250 | 0.680 | 0.360 | 0.472 | 0.504 | 0.290 (n=124) | 0.349 (n=126) |
| text2sql | 250 | 0.508 | 0.104 | 0.264 | 0.604 | 0.192 (n=99) | 0.689 (n=151) |
| gsm8k | 249 | 0.831 | 0.551 | 0.277 | 0.221 | 0.144 (n=194) | 0.255 (n=55) |
| ALL | 749 | 0.673 | 0.321 | 0.338 | 0.443 | 0.199 (n=417) | 0.488 (n=332) |

## 3. Gap recomputed on agreed / high-confidence parses

`A_cond` computed on the paired sample three ways: parser labels, judge labels, and judge labels restricted to pairs where BOTH channels agree (parser==judge) with judge confidence=high.

| dataset | parser A_cond (n) | judge A_cond (n) | agreed+HC A_cond (n) |
|---|---|---|---|
| databench | 0.603 (n=121) | 0.383 (n=107) | 0.500 (n=74) |
| text2sql | 0.235 (n=85) | 0.474 (n=78) | 0.261 (n=46) |
| gsm8k | 0.151 (n=106) | 0.095 (n=74) | 0.092 (n=65) |
| ALL | 0.349 (n=312) | 0.328 (n=259) | 0.297 (n=185) |

## 4. databench-vs-gsm8k differential-parsing hypothesis

**Net parser bias (parser positive-rate − judge positive-rate), databench vs gsm8k:**

| channel | db net-bias | gsm8k net-bias | bias diff (db−gs) | parser pos-rate diff p | judge pos-rate diff p |
|---|---|---|---|---|---|
| act_channel | 0.157 | 0.058 | 0.100 | 0.000 | 0.000 |
| flag_channel | 0.100 | 0.229 | -0.129 | 0.022 | 0.000 |

**Does the gap ordering (databench ≥ text2sql ≥ gsm8k) survive relabeling?**

- `parser`: db=0.603, t2s=0.235, gsm8k=0.151 → ordering holds: **True**, db−gsm8k=0.452
- `judge`: db=0.383, t2s=0.474, gsm8k=0.095 → ordering holds: **False**, db−gsm8k=0.289
- `agreed_highconf`: db=0.500, t2s=0.261, gsm8k=0.092 → ordering holds: **True**, db−gsm8k=0.408

- Judge-labelled A_cond databench−gsm8k = 0.289 (z=4.324, p=0.000).

## 5. Verdict

- F-parser (flag) accuracy 83.9% (κ=0.67); A-parser (act) accuracy 67.3% (κ=0.32) vs judge. The A-parser is the materially weaker classifier.
- databench−gsm8k A_cond gap: parser=0.452, judge=0.289, agreed+HC=0.408.
- **The headline databench > gsm8k contrast SURVIVES** independent relabeling: judge db−gsm8k = 0.289 (z=4.32, p=1.53e-05), and agreed+high-confidence db−gsm8k = 0.408. So the databench-vs-gsm8k gap is **not** purely a differential-parsing artifact.
- BUT the strict monotone ordering databench ≥ text2sql ≥ gsm8k does **not** hold under judge labels: text2sql rises to 0.474 (above databench). The A-parser's text2sql accept-rate is heavily DEFLATED (parser 0.26 vs judge 0.60; miss-accept 0.69), so text2sql's parser A_cond is an artifact-driven UNDER-estimate. The clean monotone 'databench>text2sql>gsm8k' story is therefore partly a parsing artifact even though the databench-vs-gsm8k poles are real.
- Caveats: A-parser κ=0.32 is only fair agreement; per-dataset A-parser error is strongly differential (text2sql miss-accept 0.69 vs gsm8k 0.26), so per-dataset A_cond point values should be reported as judge-corrected, not raw-parser, numbers.