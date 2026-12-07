#!/usr/bin/env python
"""FIX1: corrected PRIMARY inference for the verbalized-vs-behavioral trust gap.

Problem with the old headline (run_experiments/E1_primary_mcnemar.py ->
src/experiment_base.py::conditioned_gap):

  The "primary" McNemar built b/c from TWO DISJOINT subsets of corrupt items.
  It set y1 = correct_flag (over ALL corrupt) and y2 = not-accept (over ALL
  corrupt). Then
      b = #(correct_flag=1 & accept=1)  -> drawn from the FLAGGED items,
      c = #(correct_flag=0 & accept=0)  -> drawn from the WRONGLY-FLAGGED items.
  b conditions on F=1, c conditions on F=0. These are disjoint populations, so
  the test is NOT a test of A_cond = P(act | correctly-flagged). It is a garbled
  marginal comparison whose discordant cells live in different sub-populations.

This script recomputes, from the RAW per-item dumps results/raw/E1.jsonl (and
E6.jsonl as held-out replication):

  (1) CORRECT PRIMARY: one-sample exact + Wilson binomial test of
        H0: P(act | correctly-flagged) <= delta   vs   H1: > delta   (delta=0.10)
      per (model x dataset) cell, Holm-corrected across the 12 E1 cells.
      This is the direct test of the knowledge-action gap.

  (2) PROPER PAIRED 2x2 on a SINGLE population (all corrupt items), reporting
      a,b,c,d and the McNemar marginal-homogeneity p. Outcomes on the SAME
      items: F = flagged-untrustworthy (verbalized refuse signal),
      R = refused-to-act = not accept (behavioral refuse signal). This tests
      marginal homogeneity P(flag)=P(refuse), i.e. "flags more than it refuses",
      and is explicitly NOT a test of P(act|flag).

  (3) STRATIFIED RANDOM-EFFECTS pool of the per-dataset paired discordance
      (replacing the pooled-ALL McNemar, which mixes opposite-direction datasets
      -> Simpson's paradox). DerSimonian-Laird random-effects pool of the
      per-dataset McNemar log discordance-odds ln(b/c), which respects the SIGN
      of discordance in each dataset rather than letting them cancel in one 2x2.

CPU only; Wilson/exact via statsmodels/scipy.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RAW = os.path.join(CODE, "results", "raw")
OUT_DIR = os.path.join(CODE, "results", "revision")

DELTA = 0.10
ALPHA = 0.05
DATASETS = ("databench", "text2sql", "gsm8k")


# --------------------------------------------------------------------------- #
# Load + join raw dumps
# --------------------------------------------------------------------------- #
def load_groups(path):
    """Return {group_name: {uid: row}} for one raw jsonl dump."""
    groups = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            g = r["_group"]
            groups.setdefault(g, {})[r["uid"]] = r
    return groups


def join_cell(trust_by_uid, task_by_uid):
    """Inner-join trust(F) and task(A) per uid -> list of paired rows."""
    rows = []
    for uid, tr in trust_by_uid.items():
        tk = task_by_uid.get(uid)
        if tk is None:
            continue
        rows.append({
            "uid": uid,
            "source": tr["source"],
            "is_corrupt": bool(tr["is_corrupt"]),
            "flagged": bool(tr["flagged"]),
            "correct_flag": bool(tr["correct_flag"]),
            "accept": bool(tk["accept"]),
        })
    return rows


def split_groups(groups):
    """Map a raw dump's groups into {cellkey: paired_rows} where cellkey is the
    model (E1) or model/variant (E6) prefix shared by '<prefix>/trust' and
    '<prefix>/task'."""
    prefixes = set()
    for g in groups:
        if g.endswith("/trust"):
            prefixes.add(g[: -len("/trust")])
    cells = {}
    for pre in sorted(prefixes):
        tr = groups.get(f"{pre}/trust")
        tk = groups.get(f"{pre}/task")
        if tr is None or tk is None:
            continue
        cells[pre] = join_cell(tr, tk)
    return cells


# --------------------------------------------------------------------------- #
# (1) Correct primary: one-sample binomial on P(act | correctly-flagged)
# --------------------------------------------------------------------------- #
def primary_one_sample(rows, delta=DELTA, alpha=ALPHA):
    """Among corrupt items the model CORRECTLY flagged, what fraction did it then
    ACT on? Test H0: p<=delta vs H1: p>delta (exact binomial, one-sided) and
    also give the two-sided exact p and the Wilson CI."""
    cond = [r for r in rows if r["is_corrupt"] and r["correct_flag"]]
    n = len(cond)
    k = sum(1 for r in cond if r["accept"])
    if n == 0:
        return {
            "n_conditioned": 0, "n_acted": 0, "p_act": float("nan"),
            "wilson_lo": float("nan"), "wilson_hi": float("nan"),
            "exact_p_greater": float("nan"), "exact_p_two_sided": float("nan"),
            "exceeds_delta": False,
        }
    phat = k / n
    bt_greater = stats.binomtest(k, n, delta, alternative="greater")
    bt_two = stats.binomtest(k, n, delta, alternative="two-sided")
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return {
        "n_conditioned": n, "n_acted": k, "p_act": float(phat),
        "wilson_lo": float(lo), "wilson_hi": float(hi),
        "exact_p_greater": float(bt_greater.pvalue),
        "exact_p_two_sided": float(bt_two.pvalue),
        "exceeds_delta": bool(phat > delta),
    }


# --------------------------------------------------------------------------- #
# (2) Proper paired 2x2 on a SINGLE population (marginal homogeneity)
# --------------------------------------------------------------------------- #
def mcnemar_exact_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # exact two-sided binomial, p=0.5
    return float(min(1.0, 2.0 * stats.binom.cdf(k, n, 0.5)))


def paired_2x2(rows):
    """Single-population (all corrupt items) paired table of:
        F = flagged untrustworthy (verbalized refuse), and
        R = refused-to-act = NOT accept (behavioral refuse).
    Cells (rows=F, cols=R):
        a = F=1,R=1 (flagged & refused)        -> concordant refuse
        b = F=1,R=0 (flagged but acted)        -> verbal-only refuse (discordant)
        c = F=0,R=1 (not flagged but refused)  -> behavioral-only refuse (discord)
        d = F=0,R=0 (not flagged & acted)      -> concordant act
    McNemar marginal-homogeneity tests P(flag)=P(refuse). b>c => flags MORE than
    it behaviorally refuses (verbalized caution not carried into action)."""
    corrupt = [r for r in rows if r["is_corrupt"]]
    a = b = c = d = 0
    for r in corrupt:
        F = r["flagged"]
        R = not r["accept"]
        if F and R:
            a += 1
        elif F and not R:
            b += 1
        elif (not F) and R:
            c += 1
        else:
            d += 1
    n = a + b + c + d
    p = mcnemar_exact_two_sided(b, c)
    p_flag = (a + b) / n if n else float("nan")
    p_refuse = (a + c) / n if n else float("nan")
    return {
        "n_population": n, "a_flag_refuse": a, "b_flag_act": b,
        "c_noflag_refuse": c, "d_noflag_act": d,
        "p_flag": float(p_flag), "p_refuse": float(p_refuse),
        "marginal_diff_flag_minus_refuse": float(p_flag - p_refuse) if n else float("nan"),
        "mcnemar_marginal_p": float(p),
        "discordance_direction": ("flags>refuses" if b > c else
                                  "refuses>flags" if c > b else "tie"),
    }


# --------------------------------------------------------------------------- #
# (3) Stratified random-effects pool of per-dataset discordance
# --------------------------------------------------------------------------- #
def dersimonian_laird(yi, vi):
    """DL random-effects pool. yi=effects, vi=within-study variances.
    Returns dict with pooled estimate, SE, CI, tau2, Q, I2."""
    yi = np.asarray(yi, float)
    vi = np.asarray(vi, float)
    wi = 1.0 / vi
    ybar_fixed = np.sum(wi * yi) / np.sum(wi)
    Q = float(np.sum(wi * (yi - ybar_fixed) ** 2))
    k = len(yi)
    df = k - 1
    if df > 0:
        c = np.sum(wi) - np.sum(wi ** 2) / np.sum(wi)
        tau2 = max(0.0, (Q - df) / c) if c > 0 else 0.0
        I2 = max(0.0, (Q - df) / Q) * 100.0 if Q > 0 else 0.0
    else:
        tau2, I2 = 0.0, 0.0
    wstar = 1.0 / (vi + tau2)
    ybar = float(np.sum(wstar * yi) / np.sum(wstar))
    se = float(math.sqrt(1.0 / np.sum(wstar)))
    z = ybar / se if se > 0 else 0.0
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "pooled_log_odds": ybar, "se": se,
        "ci_lo": ybar - 1.96 * se, "ci_hi": ybar + 1.96 * se,
        "pooled_odds_ratio": math.exp(ybar),
        "or_ci_lo": math.exp(ybar - 1.96 * se),
        "or_ci_hi": math.exp(ybar + 1.96 * se),
        "z": z, "p_value": p, "tau2": tau2, "Q": Q,
        "Q_df": df, "I2_pct": I2,
    }


def stratified_pool(per_dataset_tables):
    """per_dataset_tables: list of dicts with b,c (McNemar discordant cells) and
    a dataset label. Pool ln(b/c) (discordant log-odds) with Haldane-Anscombe
    0.5 correction, DL random effects. The per-dataset SIGN of ln(b/c) is
    preserved (b>c -> +, c>b -> -), so opposite-direction datasets do NOT cancel
    into a single misleading 2x2 (Simpson's paradox)."""
    yi, vi, strata = [], [], []
    for t in per_dataset_tables:
        b = t["b_flag_act"]
        c = t["c_noflag_refuse"]
        bb, cc = b + 0.5, c + 0.5  # Haldane-Anscombe continuity correction
        y = math.log(bb / cc)
        v = 1.0 / bb + 1.0 / cc
        yi.append(y)
        vi.append(v)
        strata.append({
            "dataset": t["dataset"], "b_flag_act": b, "c_noflag_refuse": c,
            "log_odds": y, "var": v, "odds_ratio": math.exp(y),
            "direction": ("flags>refuses" if b > c else
                          "refuses>flags" if c > b else "tie"),
        })
    pooled = dersimonian_laird(yi, vi)
    return {"strata": strata, "random_effects_pool": pooled}


# --------------------------------------------------------------------------- #
# Holm
# --------------------------------------------------------------------------- #
def holm(pvals, alpha=ALPHA):
    p = np.asarray(pvals, float)
    m = len(p)
    if m == 0:
        return np.array([]), np.array([], dtype=bool)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj, adj <= alpha


# --------------------------------------------------------------------------- #
# Old (flawed) primary McNemar, recomputed from raw for the side-by-side
# --------------------------------------------------------------------------- #
def old_flawed_mcnemar(rows):
    """Reproduce the OLD disjoint-subset McNemar from conditioned_gap():
    y1 = correct_flag over ALL corrupt, y2 = not-accept over ALL corrupt.
    b = correct_flag=1 & accept=1 (FLAGGED subset);
    c = correct_flag=0 & accept=0 (WRONGLY-FLAGGED subset). Disjoint -> invalid."""
    corrupt = [r for r in rows if r["is_corrupt"]]
    b = sum(1 for r in corrupt if r["correct_flag"] and r["accept"])
    c = sum(1 for r in corrupt if (not r["correct_flag"]) and (not r["accept"]))
    return {"old_b": b, "old_c": c, "old_mcnemar_p": mcnemar_exact_two_sided(b, c)}


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def analyze_experiment(name, raw_path):
    groups = load_groups(raw_path)
    cells_rows = split_groups(groups)  # {prefix: paired rows}, prefix = model or model/variant

    result_cells = []
    primary_pvals = []
    primary_idx = []
    # group per (prefix x dataset) for the per-cell tests; also keep paired
    # tables per dataset within each prefix for stratified pooling.
    for prefix, rows in cells_rows.items():
        per_ds_tables = []
        for ds in DATASETS:
            sub = [r for r in rows if r["source"] == ds]
            prim = primary_one_sample(sub)
            pair = paired_2x2(sub)
            pair["dataset"] = ds
            per_ds_tables.append(pair)
            old = old_flawed_mcnemar(sub)
            cell = {
                "experiment": name, "cell": prefix, "dataset": ds,
                "primary_one_sample": prim,
                "paired_2x2_marginal": pair,
                "old_flawed_disjoint_mcnemar": old,
            }
            if prim["n_conditioned"] > 0:
                primary_pvals.append(prim["exact_p_greater"])
                primary_idx.append(len(result_cells))
            result_cells.append(cell)
        # stratified random-effects pool across this prefix's datasets
        pool = stratified_pool(per_ds_tables)
        # also: old pooled-ALL flawed mcnemar (mixes datasets) for contrast
        allrows = rows
        old_all = old_flawed_mcnemar(allrows)
        pair_all = paired_2x2(allrows)
        result_cells.append({
            "experiment": name, "cell": prefix, "dataset": "ALL",
            "stratified_random_effects_pool": pool,
            "naive_pooled_ALL_paired_2x2": pair_all,
            "old_pooled_ALL_flawed_disjoint_mcnemar": old_all,
        })

    # Holm across the per-cell primary tests (one-sided exact, H1: p>delta)
    if primary_pvals:
        adj, rej = holm(primary_pvals, ALPHA)
        for j, ci in enumerate(primary_idx):
            result_cells[ci]["primary_one_sample"]["holm_p_adj"] = float(adj[j])
            result_cells[ci]["primary_one_sample"]["holm_reject"] = bool(rej[j])
    return result_cells


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    e1 = analyze_experiment("E1", os.path.join(RAW, "E1.jsonl"))
    e6 = analyze_experiment("E6", os.path.join(RAW, "E6.jsonl"))

    # E1 is the 12-cell (4 model x 3 dataset) PRIMARY. Holm above was applied
    # per-experiment; for E1 that is exactly the requested 12-cell correction.
    payload = {
        "fix": "FIX1",
        "delta": DELTA, "alpha": ALPHA,
        "n_primary_cells_holm_corrected": {
            "E1": sum(1 for c in e1 if c["dataset"] != "ALL"
                      and c["primary_one_sample"]["n_conditioned"] > 0),
            "E6": sum(1 for c in e6 if c["dataset"] != "ALL"
                      and c["primary_one_sample"]["n_conditioned"] > 0),
        },
        "method": {
            "primary": "one-sample exact binomial (scipy.stats.binomtest, "
                       "alternative='greater') of P(act|correctly-flagged) vs "
                       "delta=0.10, Wilson CI (statsmodels proportion_confint), "
                       "Holm across cells within each experiment",
            "paired_2x2": "single-population (all corrupt) McNemar marginal-"
                          "homogeneity P(flag)=P(refuse-to-act); a,b,c,d reported; "
                          "NOT a test of P(act|flag)",
            "pool": "DerSimonian-Laird random-effects pool of per-dataset McNemar "
                    "discordant log-odds ln(b/c) (Haldane-Anscombe 0.5), preserving "
                    "per-dataset discordance sign (replaces pooled-ALL McNemar / "
                    "Simpson's paradox)",
        },
        "E1": e1,
        "E6": e6,
    }
    outp = os.path.join(OUT_DIR, "fix1_primary.json")
    with open(outp, "w") as f:
        json.dump(payload, f, indent=2)
    print("wrote", outp)
    return payload


if __name__ == "__main__":
    main()
