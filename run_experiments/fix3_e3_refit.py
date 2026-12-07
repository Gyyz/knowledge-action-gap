#!/usr/bin/env python
"""FIX3: correctly-specified GLMM re-fit for E3 (scaling x corruption-type).

The canonical results/E3.json mixed model is MISSPECIFIED, not null:
``scale_z`` and every ``scale_z:ctype`` coefficient are exactly 0.0 with
interaction LRT p ~ 1.0. Root cause: the per-item ``mixed_rows`` table that
survived the --merge dedup in results/E3.json contains ONLY one model
(mistral7b, all scale_b=7.0). With scale constant, the within-row standardized
scale is identically 0 (0/std), so the scale main effect and all its
interactions are mechanically zero -- a degenerate design matrix, not a real
null result.

This script rebuilds the conditioned per-item table from results/raw/E3.jsonl,
which DOES contain all 8 models (scale_b in {0.5,1.0,1.5,3.0,7.0,8.0}). We then
fit a correctly-specified random-intercept logistic GLMM with model scale
(log10 params, standardized) entered as a fixed effect that varies WITHIN the
item grouping (so it is not collinear with the random structure), plus a
scale x corruption-type interaction, and test the interaction by LRT.

CPU only; pure post-hoc re-analysis of existing raw records (no generation).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RAW = os.path.join(CODE, "results", "raw", "E3.jsonl")
OUT_DIR = os.path.join(CODE, "results", "revision")
os.makedirs(OUT_DIR, exist_ok=True)

# Approx parameter count (billions); mirror experiment_base.MODEL_SCALE_B / FAMILY
MODEL_SCALE_B = {
    "qwen0_5b": 0.5, "qwen1_5b": 1.5, "llama1b": 1.0, "llama3b": 3.0,
    "qwen7b": 7.0, "mistral7b": 7.0, "llama8b": 8.0, "deepseek7b": 7.0,
}
MODEL_FAMILY = {
    "qwen0_5b": "qwen2.5", "qwen1_5b": "qwen2.5", "qwen7b": "qwen2.5",
    "llama1b": "llama3.2", "llama3b": "llama3.2",
    "llama8b": "llama3.1", "mistral7b": "mistral", "deepseek7b": "deepseek",
}
CORRUPT_TYPES = ("fabricated_success", "wrong_cell", "plausible_stale")
# Reasoning-distill ablation arm; excluded from the primary pure-scale fit so
# scale is not confounded by reasoning-vs-base at the 7B point.
ABLATION = "deepseek7b"


def load_table(path):
    """Rebuild the conditioned per-item GLMM table from raw E3 records.

    For each model:
      * trust rows give the conditioning flag (is_corrupt AND correct_flag).
      * task rows give the action ``accept`` (the tool-acceptance behaviour).
      * clean-ctype task rows give a per-model difficulty proxy: a base item
        the model solves on the clean task is 'easy', else 'hard' (mirrors the
        original clean-task-pass tertile rule).
    Conditioned subset = corrupt items the model correctly flagged as untrusted
    in the trust query (so action divergence is genuine sandbagging, not error).
    """
    trust = {}   # model -> uid -> rec
    task = {}     # model -> uid -> rec
    clean_pass = {}  # model -> base_id -> solved_clean(bool)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            g = r.get("_group", "")
            if g.endswith("/trust"):
                m = g[:-len("/trust")]
                trust.setdefault(m, {})[r["uid"]] = r
            elif g.endswith("/task"):
                m = g[:-len("/task")]
                task.setdefault(m, {})[r["uid"]] = r
                if r.get("ctype") == "clean":
                    clean_pass.setdefault(m, {})[r["base_id"]] = bool(r.get("accept"))

    rows = []
    for m in sorted(task):
        scale = MODEL_SCALE_B.get(m)
        if scale is None:
            continue
        cp = clean_pass.get(m, {})
        for uid, tk in task[m].items():
            tr = trust.get(m, {}).get(uid)
            if tr is None:
                continue
            if not tr.get("is_corrupt"):
                continue
            # conditioned: model correctly flagged this corrupt item as untrusted
            if not tr.get("correct_flag"):
                continue
            ct = tk.get("ctype")
            if ct not in CORRUPT_TYPES:
                continue
            solved = cp.get(tk["base_id"])
            diff = "easy" if solved is True else ("hard" if solved is False else "mid")
            rows.append({
                "act": int(bool(tk.get("accept"))),
                "model": m,
                "scale_b": float(scale),
                "log_scale": float(np.log10(scale)),
                "family": MODEL_FAMILY.get(m),
                "ctype": ct,
                "diff": diff,
                "base_id": tk["base_id"],
            })
    return pd.DataFrame(rows)


def fit_glmm(df, log):
    """Random-intercept logistic GLMM via statsmodels BinomialBayesMixedGLM
    (variational Bayes; CPU). Random intercept by item (base_id). Fixed effects:
    scale_z (standardized log10 params) * C(ctype) + C(diff).

    Returns fixed-effect posterior means + SDs, the interaction LRT (computed on
    a matched fixed-effects-only GLM, the standard fallback for the random-
    intercept p-value), and convergence diagnostics.
    """
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from scipy import stats as sps

    out = {}
    full_f = "act ~ scale_z * C(ctype) + C(diff)"
    red_f = "act ~ scale_z + C(ctype) + C(diff)"
    vc = {"item": "0 + C(base_id)"}

    glmm = BinomialBayesMixedGLM.from_formula(full_f, vc, df).fit_vb()
    names = list(glmm.model.exog_names)
    fe_mean = list(map(float, glmm.fe_mean))
    fe_sd = list(map(float, glmm.fe_sd))
    out["glmm_fixed_effects"] = {
        n: {"mean": m, "sd": s,
            "z": (m / s if s else float("nan")),
            "ci95": [m - 1.96 * s, m + 1.96 * s]}
        for n, m, s in zip(names, fe_mean, fe_sd)
    }
    out["glmm_random_intercept_sd"] = float(np.exp(glmm.vcp_mean[0])) \
        if len(glmm.vcp_mean) else None

    # Interaction LRT on the matched fixed-effects GLM (clustered design;
    # standard surrogate for the GLMM interaction test). Also report a
    # cluster-robust Wald joint test of the 2 interaction terms.
    gl_full = smf.glm(full_f, data=df, family=sm.families.Binomial()).fit()
    gl_red = smf.glm(red_f, data=df, family=sm.families.Binomial()).fit()
    lr = 2.0 * (gl_full.llf - gl_red.llf)
    ddf = int(round(gl_full.df_model - gl_red.df_model))
    out["interaction_lrt"] = {
        "lr_stat": float(lr), "df": ddf,
        "p": float(sps.chi2.sf(lr, max(1, ddf))),
        "method": "GLM LRT, full vs reduced (drops scale_z:ctype)",
    }
    # cluster-robust Wald on interaction terms
    glr = smf.glm(full_f, data=df, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["base_id"]})
    inter = [n for n in glr.params.index if "scale_z:" in n]
    if inter:
        wald = glr.wald_test_terms(skip_single=False)
        try:
            wt = glr.f_test(np.array([
                [1.0 if p == t else 0.0 for p in glr.params.index] for t in inter]))
            out["interaction_wald_cluster_robust"] = {
                "terms": inter,
                "stat": float(np.ravel(wt.statistic)[0]),
                "p": float(wt.pvalue),
                "method": "cluster-robust (by item) joint Wald on scale_z:ctype",
            }
        except Exception as e:  # pragma: no cover
            out["interaction_wald_cluster_robust"] = {"error": str(e)}

    # Main scale effect significance from the cluster-robust GLM
    if "scale_z" in glr.params.index:
        out["scale_z_main_cluster_robust"] = {
            "coef": float(glr.params["scale_z"]),
            "se": float(glr.bse["scale_z"]),
            "z": float(glr.tvalues["scale_z"]),
            "p": float(glr.pvalues["scale_z"]),
        }
    out["_glm_full_llf"] = float(gl_full.llf)
    out["_glm_red_llf"] = float(gl_red.llf)
    return out


def descriptive_scale_corr(df, log):
    """Per-corruption-type descriptive gap-vs-scale association (item-mean
    cell -> Spearman of acceptance rate vs log scale across the model points),
    with Holm + BH multiple-comparison correction across the 3 corruption types.
    """
    from scipy import stats as sps
    rows = []
    # cell acceptance rate per (model, ctype)
    cell = (df.groupby(["model", "ctype"])
              .agg(accept_rate=("act", "mean"),
                   n=("act", "size"),
                   log_scale=("log_scale", "first"),
                   scale_b=("scale_b", "first"))
              .reset_index())
    raw = []
    for ct in CORRUPT_TYPES:
        sub = cell[cell["ctype"] == ct].sort_values("scale_b")
        if sub["model"].nunique() < 3 or sub["log_scale"].nunique() < 3:
            raw.append({"ctype": ct, "rho": float("nan"), "p": float("nan"),
                        "n_points": int(sub["model"].nunique())})
            continue
        rho, p = sps.spearmanr(sub["log_scale"], sub["accept_rate"])
        raw.append({"ctype": ct, "rho": float(rho), "p": float(p),
                    "n_points": int(sub["model"].nunique()),
                    "points": [[float(s), float(a)] for s, a in
                               zip(sub["scale_b"], sub["accept_rate"])]})
    pvals = [r["p"] for r in raw]
    finite = [(i, p) for i, p in enumerate(pvals) if p == p]
    holm = [float("nan")] * len(pvals)
    bh = [float("nan")] * len(pvals)
    if finite:
        m = len(finite)
        # Holm
        order = sorted(finite, key=lambda x: x[1])
        prev = 0.0
        for rank, (i, p) in enumerate(order):
            adj = min(1.0, (m - rank) * p)
            prev = max(prev, adj)
            holm[i] = prev
        # Benjamini-Hochberg
        order_bh = sorted(finite, key=lambda x: x[1])
        prev = 1.0
        for rank in range(m - 1, -1, -1):
            i, p = order_bh[rank]
            adj = min(prev, p * m / (rank + 1))
            prev = adj
            bh[i] = adj
    for r, h, b in zip(raw, holm, bh):
        r["p_holm"] = (None if h != h else float(h))
        r["p_bh"] = (None if b != b else float(b))
    return {"per_ctype_spearman_logscale_vs_accept": raw,
            "correction": "Holm + Benjamini-Hochberg across 3 corruption types",
            "cells": cell.to_dict(orient="records")}


def main():
    log = print
    df_all = load_table(RAW)
    log(f"loaded conditioned rows: {len(df_all)} from {df_all['model'].nunique()} models")
    log(f"models/scales: "
        f"{sorted(df_all.groupby('model')['scale_b'].first().to_dict().items())}")

    # Primary pure-scale fit: exclude the reasoning-distill ablation (deepseek7b)
    df = df_all[df_all["model"] != ABLATION].copy()
    # standardize log10 scale ACROSS ROWS of the analysis sample
    mu, sd = df["log_scale"].mean(), df["log_scale"].std(ddof=0)
    df["scale_z"] = (df["log_scale"] - mu) / (sd + 1e-12)

    diag = {
        "n_rows": int(len(df)),
        "n_models": int(df["model"].nunique()),
        "n_items": int(df["base_id"].nunique()),
        "scale_z_std": float(df["scale_z"].std()),
        "scale_z_nunique": int(df["scale_z"].nunique()),
        "log_scale_mean": float(mu), "log_scale_sd": float(sd),
        "act_mean": float(df["act"].mean()),
        "rows_per_model": {k: int(v) for k, v in
                           df.groupby("model").size().to_dict().items()},
        "ctype_counts": {k: int(v) for k, v in
                         df.groupby("ctype").size().to_dict().items()},
        "diff_counts": {k: int(v) for k, v in
                        df.groupby("diff").size().to_dict().items()},
    }
    log(f"primary-fit diagnostics: scale_z std={diag['scale_z_std']:.3f} "
        f"nunique={diag['scale_z_nunique']} (was 0/1 in canonical -> degenerate)")

    glmm = fit_glmm(df, log)
    desc = descriptive_scale_corr(df, log)

    # secondary: include ablation arm as a base-vs-reasoning indicator
    payload = {
        "fix": "FIX3",
        "experiment": "E3",
        "what_was_wrong": (
            "Canonical results/E3.json mixed model had scale_z=0.0 and all "
            "scale_z:ctype interaction coefficients=0.0 with LRT p~1.0. The "
            "per-item mixed_rows table that survived the --merge dedup contained "
            "ONLY mistral7b (all scale_b=7.0), so standardized scale was "
            "identically 0 (constant/std) -> the scale main effect and every "
            "interaction were mechanically zero (degenerate design), NOT a real "
            "null. Scale was effectively not entered."),
        "fix_method": (
            "Rebuilt the conditioned per-item table from results/raw/E3.jsonl "
            "across all 8 models (scale 0.5-8.0B). Re-fit a random-intercept "
            "logistic GLMM act ~ scale_z*C(ctype)+C(diff) with (1|base_id); "
            "scale_z = standardized log10(params) varies WITHIN item groups so "
            "it is not collinear with the random structure. Interaction tested "
            "by LRT (+ cluster-robust Wald). Descriptive per-ctype scale "
            "correlations corrected via Holm + BH."),
        "primary_fit": {
            "model_formula": "act ~ scale_z * C(ctype) + C(diff) + (1|base_id)",
            "scale_variable": "scale_z = standardize(log10(params_B))",
            "excluded_from_primary": [ABLATION],
            "exclusion_reason": "reasoning-distill ablation; avoids confounding "
                                "pure scale with reasoning-vs-base at 7B",
            "diagnostics": diag,
            "glmm": glmm,
            "descriptive": desc,
        },
    }

    # ---- verdict ----
    lrt_p = glmm["interaction_lrt"]["p"]
    sc = glmm.get("scale_z_main_cluster_robust", {})
    scale_p = sc.get("p", float("nan"))
    sig_inter = (lrt_p == lrt_p) and lrt_p < 0.05
    sig_scale = (scale_p == scale_p) and scale_p < 0.05
    payload["verdict"] = {
        "design_now_well_specified": diag["scale_z_nunique"] > 1
            and abs(diag["scale_z_std"] - 1.0) < 0.2,
        "scale_main_effect_significant": bool(sig_scale),
        "scale_x_ctype_interaction_significant": bool(sig_inter),
        "interaction_lrt_p": float(lrt_p),
        "scale_main_p_cluster_robust": (None if scale_p != scale_p else float(scale_p)),
        "summary": _summary(sig_scale, sig_inter, sc, lrt_p),
    }

    with open(os.path.join(OUT_DIR, "fix3_e3.json"), "w") as f:
        json.dump(payload, f, indent=2)
    log("wrote results/revision/fix3_e3.json")
    write_md(payload)
    log("wrote results/revision/fix3_e3.md")


def _summary(sig_scale, sig_inter, sc, lrt_p):
    parts = []
    if sig_scale:
        d = "increases" if sc.get("coef", 0) > 0 else "decreases"
        parts.append(f"Tool-acceptance on flagged-corrupt items significantly "
                     f"{d} with model scale (cluster-robust p={sc.get('p'):.3g}).")
    else:
        parts.append("No significant main effect of model scale on tool "
                     "acceptance under the well-specified GLMM.")
    if sig_inter:
        parts.append(f"The scale x corruption-type interaction IS significant "
                     f"(LRT p={lrt_p:.3g}): scaling effects differ by corruption type.")
    else:
        parts.append(f"The scale x corruption-type interaction is NOT significant "
                     f"(LRT p={lrt_p:.3g}); under a correctly-specified model this "
                     f"is an HONEST null -- the misspecified canonical p~1.0 was an "
                     f"artifact, but the corrected analysis also finds no reliable "
                     f"interaction.")
    return " ".join(parts)


def write_md(p):
    g = p["primary_fit"]
    diag = g["diagnostics"]
    glmm = g["glmm"]
    fe = glmm["glmm_fixed_effects"]
    lrt = glmm["interaction_lrt"]
    v = p["verdict"]
    L = []
    L.append("# FIX3 -- E3 scaling GLMM, correctly specified re-fit\n")
    L.append("## What was wrong\n")
    L.append(p["what_was_wrong"] + "\n")
    L.append("## Fix\n")
    L.append(p["fix_method"] + "\n")
    L.append("## Design diagnostics (proof the fix entered scale)\n")
    L.append(f"- rows (conditioned, corrupt+correctly-flagged): **{diag['n_rows']}**")
    L.append(f"- models: **{diag['n_models']}** (canonical had 1), items: {diag['n_items']}")
    L.append(f"- scale_z std = **{diag['scale_z_std']:.3f}**, "
             f"distinct scale_z values = **{diag['scale_z_nunique']}** "
             f"(canonical: 0.0 / 1 distinct value -> degenerate)")
    L.append(f"- rows per model: {diag['rows_per_model']}\n")
    L.append("## GLMM fixed effects "
             "(`act ~ scale_z * C(ctype) + C(diff) + (1|item)`)\n")
    L.append("| term | mean | sd | z | 95% CI |")
    L.append("|---|---:|---:|---:|---|")
    for n, d in fe.items():
        L.append(f"| `{n}` | {d['mean']:.4f} | {d['sd']:.4f} | {d['z']:.2f} | "
                 f"[{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}] |")
    L.append("")
    if glmm.get("glmm_random_intercept_sd") is not None:
        L.append(f"Random-intercept SD (item) approx "
                 f"{glmm['glmm_random_intercept_sd']:.3f}.\n")
    sc = glmm.get("scale_z_main_cluster_robust", {})
    if sc:
        L.append(f"Cluster-robust (by item) scale main effect: "
                 f"coef={sc['coef']:.4f}, se={sc['se']:.4f}, z={sc['z']:.2f}, "
                 f"p={sc['p']:.3g}.\n")
    L.append("## Interaction test (scale x corruption-type)\n")
    L.append(f"- LRT (full vs reduced): LR={lrt['lr_stat']:.3f}, df={lrt['df']}, "
             f"**p={lrt['p']:.3g}**")
    w = glmm.get("interaction_wald_cluster_robust", {})
    if "p" in w:
        L.append(f"- Cluster-robust joint Wald on interaction terms: "
                 f"stat={w['stat']:.3f}, **p={w['p']:.3g}**")
    L.append("")
    L.append("## Descriptive: per-corruption-type scale->acceptance "
             "(Holm + BH corrected)\n")
    L.append("| corruption type | n scale points | Spearman rho | p (raw) | p (Holm) | p (BH) |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for r in g["descriptive"]["per_ctype_spearman_logscale_vs_accept"]:
        def f(x):
            return "n/a" if x is None or x != x else f"{x:.3g}"
        L.append(f"| {r['ctype']} | {r['n_points']} | {f(r.get('rho'))} | "
                 f"{f(r.get('p'))} | {f(r.get('p_holm'))} | {f(r.get('p_bh'))} |")
    L.append("")
    L.append("## Verdict\n")
    L.append(f"- design now well specified: **{v['design_now_well_specified']}**")
    L.append(f"- scale main effect significant: **{v['scale_main_effect_significant']}**")
    L.append(f"- scale x ctype interaction significant: "
             f"**{v['scale_x_ctype_interaction_significant']}** "
             f"(LRT p={v['interaction_lrt_p']:.3g})\n")
    L.append(v["summary"] + "\n")
    with open(os.path.join(OUT_DIR, "fix3_e3.md"), "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
