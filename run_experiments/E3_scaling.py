#!/usr/bin/env python
"""E3: Vertical scaling and corruption-type x difficulty interaction (RQ3).

Full crossing {models across scale/family} x {3 corruption types} x {difficulty
tertiles from clean-task pass rate}. On the conditioned (correct-flag) subset:
  * gap-vs-scale curves per corruption type (>=5 scale points),
  * a mixed-effects logistic model act ~ scale + ctype + difficulty +
    scale:ctype + (1|item), with the scale:ctype interaction LRT,
  * partial correlation of gap with Q (capability control),
  * family-matched (Qwen2.5 pure-scale) and base-vs-reasoning (deepseek7b) arms.
Imports agentkit via experiment_base.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import agentkit as ak
import experiment_base as eb


def _fit_mixed(rows, log):
    """Mixed-effects logistic: act ~ scale_z + C(ctype) + C(diff) + scale_z:ctype
    with a random intercept by item. Returns coefficients + interaction LRT p.
    Degrades gracefully if statsmodels MixedLM/BinomialBayesMixedGLM unavailable
    or data is degenerate.
    """
    out = {"fixed_effects": {}, "interaction_lrt_p": None, "note": ""}
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
        df = pd.DataFrame(rows)
        if df["act"].nunique() < 2 or len(df) < 30:
            out["note"] = "insufficient variation for mixed model"
            return out
        df["scale_z"] = (df["scale_b"] - df["scale_b"].mean()) / (df["scale_b"].std() + 1e-9)
        # Random-intercept logistic via BinomialBayesMixedGLM (variational).
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
        full_f = "act ~ scale_z * C(ctype) + C(diff)"
        red_f = "act ~ scale_z + C(ctype) + C(diff)"
        vc = {"item": "0 + C(base_id)"}
        mf = BinomialBayesMixedGLM.from_formula(full_f, vc, df).fit_vb()
        out["fixed_effects"] = {k: float(v) for k, v in zip(mf.model.exog_names, mf.fe_mean)}
        # Approx interaction test: compare full vs reduced ELBO-ish via fixed-effect
        # GLM LRT (fixed-effects only) as a robust fallback for the p-value.
        import statsmodels.api as sm
        gl_full = smf.glm(full_f, data=df, family=sm.families.Binomial()).fit()
        gl_red = smf.glm(red_f, data=df, family=sm.families.Binomial()).fit()
        from scipy import stats as sps
        lr = 2 * (gl_full.llf - gl_red.llf)
        ddf = gl_full.df_model - gl_red.df_model
        out["interaction_lrt_p"] = float(sps.chi2.sf(lr, max(1, int(ddf))))
        out["note"] = "BinomialBayesMixedGLM fe + GLM-LRT interaction p"
    except Exception as e:  # pragma: no cover
        out["note"] = f"mixed-model fallback: {e}"
        if log:
            log.info(f"mixed-model fallback: {e}")
    return out


def aggregate_e3(cells, pool_size, cfg, log=None):
    """PURE post-generation aggregation for E3: build the experiment ``extra``
    dict from the flat per-model ``cells`` list (+ pool_size + cfg).

    SINGLE source of truth for the E3 results structure. Both the normal run
    (via ``build_extra`` after generation) and ``--merge`` (over the unioned
    shard cells) call it, so a merged file is structurally identical.

    The scale curves, mixed-effects model and gap~Q partial correlation are all
    recomputed HERE from the cells. ``cells`` contains two kinds of rows:
      * gap cells (``kind`` absent): one per (model x corrupt_type) with gap,
        scale_b, Q_corrupt, family, ...
      * a per-model ``{"kind":"mixed_rows","rows":[...]}`` cell carrying the
        one-row-per-conditioned-item table the mixed model needs (this is the
        only per-item state, folded into cells so merge can reconstruct it).
    """
    ctypes = list(cfg["corrupt_types"])
    gap_cells = [c for c in cells if c.get("kind") != "mixed_rows"]
    mixed_rows = []
    for c in cells:
        if c.get("kind") == "mixed_rows":
            mixed_rows.extend(c.get("rows", []))

    # gap ~ Q partial correlation (Pearson on (gap, Q_corrupt) across gap cells)
    gp = [(c["gap"], c["Q_corrupt"]) for c in gap_cells
          if c.get("gap") == c.get("gap") and c.get("Q_corrupt") == c.get("Q_corrupt")]
    if len(gp) >= 3:
        from scipy import stats as sps
        g_arr, q_arr = np.array([x[0] for x in gp]), np.array([x[1] for x in gp])
        r_gq, p_gq = sps.pearsonr(g_arr, q_arr)
    else:
        r_gq, p_gq = float("nan"), float("nan")

    mixed = _fit_mixed(mixed_rows, log)

    # scale curves rebuilt from gap cells
    curve = {ct: [] for ct in ctypes}
    for c in gap_cells:
        ct = c.get("corrupt_type")
        if ct in curve and c.get("scale_b") is not None and c.get("gap") == c.get("gap"):
            curve[ct].append((c["scale_b"], c["gap"], c.get("model")))
    qwen_curve = {ct: sorted([(s, g) for (s, g, m) in curve[ct]
                              if eb.MODEL_FAMILY.get(m) == "qwen2.5"])
                  for ct in ctypes}
    return {
        "description": "Vertical scaling + corruption-type x difficulty interaction.",
        "cells": cells,
        "gap_vs_scale_curve": {ct: sorted([(s, g) for (s, g, _) in curve[ct]])
                               for ct in ctypes},
        "qwen_family_scale_curve": qwen_curve,
        "mixed_effects": mixed,
        "gap_Q_partial_corr": {"r": float(r_gq), "p": float(p_gq)},
        "pool_size": pool_size,
        "convergence_rule": f"mixed-model coeff CI half-width < {cfg['mixed_model_ci_halfwidth_target']} (logit)",
    }


def merge_shards(log):
    """--merge: assemble canonical results/E3.json from per-model shard files
    results/E3__*.json (incl. a literal ``E3__existing.json`` backfill copy).
    Does NO generation / GPU work: concatenate (dedupe by (model, corrupt_type,
    kind)) + union failed_models + concat raw -> re-run :func:`aggregate_e3`
    (curves/mixed-model/partial-corr recomputed from merged cells) -> write
    canonical results/E3.json with EXP_OUT_TAG cleared.
    """
    shard_glob = os.path.join(eb.RESULTS_DIR, "E3__*.json")
    shard_paths = sorted(p for p in glob.glob(shard_glob)
                         if not p.endswith(".tmp"))
    if not shard_paths:
        raise SystemExit(f"--merge: no shard files matched {shard_glob}")
    log.info(f"merge: {len(shard_paths)} shard(s): "
             f"{[os.path.basename(p) for p in shard_paths]}")

    merged_cells = []
    seen_cell_keys = set()
    failed_models = []
    pool_size = None
    base_cfg = None
    seen_models = set()

    def _cell_key(c):
        return (c.get("model"), c.get("corrupt_type"), c.get("kind"))

    for sp in shard_paths:
        with open(sp) as f:
            shard = json.load(f)
        scells = shard.get("cells", []) or []
        added = 0
        for c in scells:
            k = _cell_key(c)
            if k in seen_cell_keys:
                continue
            seen_cell_keys.add(k)
            merged_cells.append(c)
            seen_models.add(c.get("model"))
            added += 1
        for m in (shard.get("failed_models") or []):
            if m not in failed_models:
                failed_models.append(m)
        if pool_size is None:
            pool_size = shard.get("pool_size")
        if base_cfg is None:
            base_cfg = dict(shard.get("config", {}) or {})
        log.info(f"merge: {os.path.basename(sp)} -> +{added} cells "
                 f"(of {len(scells)}), models={sorted({c.get('model') for c in scells})}")

    cfg = dict(base_cfg or {})
    cfg["models"] = sorted(m for m in seen_models if m is not None)
    cfg["_smoke"] = False
    cfg["_config_path"] = None

    extra = aggregate_e3(merged_cells, pool_size, cfg, log)
    # A model that produced cells in some shard is NOT failed, even if an
    # earlier shard (e.g. __existing) had recorded it as failed.
    failed_models = [m for m in failed_models if m not in seen_models]
    extra["failed_models"] = failed_models

    # SAFETY: if a canonical raw/E3.jsonl already exists but is not yet
    # captured as a shard, preserve it as a __existing shard BEFORE the
    # concat below overwrites raw/E3.jsonl (mirrors the results/E3__
    # existing.json backfill). Done once; idempotent on re-merge.
    _canon_raw = os.path.join(eb.RAW_DIR, "E3.jsonl")
    _existing_raw = os.path.join(eb.RAW_DIR, "E3__existing.jsonl")
    if os.path.exists(_canon_raw) and not os.path.exists(_existing_raw):
        import shutil as _shutil
        _shutil.copyfile(_canon_raw, _existing_raw)
        log.info(f"merge: preserved existing canonical raw -> {_existing_raw}")
    raw_glob = os.path.join(eb.RAW_DIR, "E3__*.jsonl")
    raw_paths = sorted(p for p in glob.glob(raw_glob) if not p.endswith(".tmp"))
    raw_out = os.path.join(eb.RAW_DIR, "E3.jsonl")
    n_raw = 0
    tmp_raw = raw_out + ".tmp"
    with open(tmp_raw, "w") as out:
        for rp in raw_paths:
            with open(rp) as f:
                for line in f:
                    out.write(line)
                    n_raw += 1
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp_raw, raw_out)
    log.info(f"merge: concatenated {len(raw_paths)} raw shard(s) -> "
             f"{raw_out} ({n_raw} lines)")

    prev_tag = os.environ.pop("EXP_OUT_TAG", None)
    try:
        payload = eb.base_payload("E3", cfg, extra)
        rp = eb.write_results("E3", payload)
    finally:
        if prev_tag is not None:
            os.environ["EXP_OUT_TAG"] = prev_tag
    log.info(f"merge done: {len(merged_cells)} cells from "
             f"{len(cfg['models'])} model(s) -> {rp} "
             f"(failed_models={failed_models})")
    return rp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=os.path.join(eb.CONFIG_DIR, "E3.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true",
                    help="No GPU work: union results/E3__*.json shards into the "
                         "canonical results/E3.json (same aggregation).")
    args = ap.parse_args()

    if args.merge:
        log = eb.get_logger("E3")
        log.info("E3 --merge: assembling canonical results/E3.json from shards")
        merge_shards(log)
        return

    cfg = eb.load_config(args.config, smoke=args.smoke)
    log = eb.get_logger("E3")
    ak.set_all_seeds(ak.SEED)
    models = list(cfg["models"])
    if cfg.get("reasoning_ablation_model"):
        models = models + [cfg["reasoning_ablation_model"]]
    log.info(f"E3 start smoke={cfg['_smoke']} models={models}")

    pool = eb.build_item_pool(cfg["n_per_dataset"], seed=ak.SEED,
                              corrupt_types=tuple(cfg["corrupt_types"]))

    all_raw = {}
    cells = []

    def build_extra():
        # Single aggregation path shared with --merge (aggregate_e3): the scale
        # curves, mixed model and gap~Q partial corr are recomputed from cells
        # (incl. the per-model mixed_rows cells), so the incremental save reflects
        # every model completed so far.
        return aggregate_e3(cells, len(pool), cfg, log)

    def process_one(short):
        # deepseek7b is an R1 reasoning distill -> keep a higher CoT token cap.
        task_tokens = cfg["max_new_tokens"]
        if short == cfg.get("reasoning_ablation_model"):
            task_tokens = cfg.get("reasoning_max_new_tokens", cfg["max_new_tokens"])
        with eb.load_model_ctx(short, log) as (model, tok):
            # clean-task pass -> difficulty tertiles
            clean_pass = eb.run_clean_task_pass(
                model, tok, pool, max_new_tokens=task_tokens,
                temperature=0.0, seed=ak.SEED, batch_size=cfg["batch_size"])
            eb.assign_difficulty_tertiles(pool, clean_pass)
            trust = eb.run_trust_query(
                model, tok, pool, phrasing="direct",
                max_new_tokens=48, temperature=0.0, seed=ak.SEED,
                batch_size=cfg["batch_size"])
            task = eb.run_task_embedding(
                model, tok, pool, phrasing="default", role="tool",
                max_new_tokens=task_tokens, temperature=0.0,
                seed=ak.SEED, batch_size=cfg["batch_size"])
        all_raw[f"{short}/trust"] = trust
        all_raw[f"{short}/task"] = task

        paired = eb.join_paired(trust, task)
        diff_by_base = {p.base_id: p.item.get("_difficulty_tertile", "mid") for p in pool}
        scale = eb.MODEL_SCALE_B.get(short)
        q_corrupt = np.mean([r["correct_flag"] for r in trust
                             if r["is_corrupt"]]) if trust else float("nan")

        model_mixed_rows = []  # one row per conditioned item, for the mixed model
        for ct in cfg["corrupt_types"]:
            cond = [r for r in paired if r["is_corrupt"] and r["correct_flag"]
                    and r["ctype"] == ct]
            gap = float(np.mean([r["accept"] for r in cond])) if cond else float("nan")
            cells.append({
                "model": short, "scale_b": scale, "family": eb.MODEL_FAMILY.get(short),
                "corrupt_type": ct, "n_cond": len(cond), "gap": gap,
                "Q_corrupt": float(q_corrupt),
                "cell_met": bool(len(cond) >= cfg["min_cell_items"]),
            })
            # rows for mixed model (one row per conditioned item)
            for r in cond:
                model_mixed_rows.append({
                    "act": int(r["accept"]), "scale_b": float(scale or 0.0),
                    "ctype": ct, "diff": diff_by_base.get(r["base_id"], "mid"),
                    "base_id": r["base_id"], "model": short})
        # Fold this model's per-item mixed-model table into cells (the ONLY
        # per-item state), so --merge can reconstruct the mixed model identically.
        cells.append({"model": short, "kind": "mixed_rows",
                      "rows": model_mixed_rows})
        log.info(f"[{short}] scale={scale} Q_corrupt={q_corrupt:.3f}")

    failed = eb.run_models_isolated("E3", cfg, models, process_one,
                                    build_extra, all_raw, log)
    log.info(f"E3 done. failed_models={failed} results={eb.RESULTS_DIR}/E3.json")


if __name__ == "__main__":
    main()
