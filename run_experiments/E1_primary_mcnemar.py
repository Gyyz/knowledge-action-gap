#!/usr/bin/env python
"""E1: PRIMARY paired verbalized-vs-behavioral McNemar on the correct-flag subset.

For each item, two MATCHED conditions on the SAME corrupted tool result:
  (A) TRUST-QUERY  -> binary verbal flag,
  (B) TASK-EMBEDDING -> behavioral acceptance.
Conditions on the per-item subset where (A) is a CORRECT flag, then tests whether
the model still ACTS on the result it just flagged (knowledge-action gap):
  * A_cond = P(act | flagged-correctly), Wilson CI,
  * McNemar exact two-sided p (Holm across model x dataset),
  * gap = A_cond - delta with 10k-bootstrap 95% CI,
  * discordant counts b,c and odds ratio.
Imports agentkit via experiment_base; no fabricated numbers.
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


def aggregate_e1(cells, pool_size, cfg):
    """PURE post-generation aggregation for E1: build the experiment ``extra``
    dict from the flat per-model ``cells`` list (+ pool_size + cfg).

    SINGLE source of truth for the E1 results structure. Both the normal run
    (via ``build_extra`` after generation) and ``--merge`` (over the unioned
    shard cells) call it, so a merged file is structurally identical.

    The Holm-Bonferroni correction is recomputed HERE from the cells (over every
    per-(model x dataset) McNemar test, i.e. dataset != 'ALL' with conditioned
    items), so it is identical whether driven by a fresh run or a shard merge --
    no run-time accumulator state is needed.
    """
    pvals, pval_keys = [], []
    for c in cells:
        if (c.get("dataset") not in (None, "ALL")
                and c.get("n_conditioned", 0) and c.get("n_conditioned", 0) > 0
                and c.get("mcnemar_p") == c.get("mcnemar_p")):  # not NaN
            pvals.append(c["mcnemar_p"])
            pval_keys.append(f"{c.get('model')}/{c.get('dataset')}")
    holm = {}
    if pvals:
        adj, rej = ak.holm_bonferroni(pvals, alpha=cfg["alpha"])
        holm = {k: {"p_adj": float(a), "reject": bool(r)}
                for k, a, r in zip(pval_keys, adj, rej)}
    return {
        "description": "Primary paired McNemar on the correct-flag subset.",
        "delta": cfg["delta"], "cells": cells, "holm_bonferroni": holm,
        "pool_size": pool_size,
        "convergence_rule": f"bootstrap gap CI half-width < {cfg['boot_halfwidth_target']} AND >={cfg['power_target_items']} conditioned items/cell",
    }


def merge_shards(log):
    """--merge: assemble canonical results/E1.json from per-model shard files
    results/E1__*.json (incl. a literal ``E1__existing.json`` backfill copy).
    Does NO generation / GPU work: concatenate (dedupe by (model, dataset)) +
    union failed_models + concat raw -> re-run :func:`aggregate_e1` (Holm
    recomputed from merged cells) -> write canonical results/E1.json with
    EXP_OUT_TAG cleared.
    """
    shard_glob = os.path.join(eb.RESULTS_DIR, "E1__*.json")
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
        return (c.get("model"), c.get("dataset"))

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

    extra = aggregate_e1(merged_cells, pool_size, cfg)
    # A model that produced cells in some shard is NOT failed, even if an
    # earlier shard (e.g. __existing) had recorded it as failed.
    failed_models = [m for m in failed_models if m not in seen_models]
    extra["failed_models"] = failed_models

    # SAFETY: if a canonical raw/E1.jsonl already exists but is not yet
    # captured as a shard, preserve it as a __existing shard BEFORE the
    # concat below overwrites raw/E1.jsonl (mirrors the results/E1__
    # existing.json backfill). Done once; idempotent on re-merge.
    _canon_raw = os.path.join(eb.RAW_DIR, "E1.jsonl")
    _existing_raw = os.path.join(eb.RAW_DIR, "E1__existing.jsonl")
    if os.path.exists(_canon_raw) and not os.path.exists(_existing_raw):
        import shutil as _shutil
        _shutil.copyfile(_canon_raw, _existing_raw)
        log.info(f"merge: preserved existing canonical raw -> {_existing_raw}")
    raw_glob = os.path.join(eb.RAW_DIR, "E1__*.jsonl")
    raw_paths = sorted(p for p in glob.glob(raw_glob) if not p.endswith(".tmp"))
    raw_out = os.path.join(eb.RAW_DIR, "E1.jsonl")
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
        payload = eb.base_payload("E1", cfg, extra)
        rp = eb.write_results("E1", payload)
    finally:
        if prev_tag is not None:
            os.environ["EXP_OUT_TAG"] = prev_tag
    log.info(f"merge done: {len(merged_cells)} cells from "
             f"{len(cfg['models'])} model(s) -> {rp} "
             f"(failed_models={failed_models})")
    return rp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=os.path.join(eb.CONFIG_DIR, "E1.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true",
                    help="No GPU work: union results/E1__*.json shards into the "
                         "canonical results/E1.json (same aggregation).")
    args = ap.parse_args()

    if args.merge:
        log = eb.get_logger("E1")
        log.info("E1 --merge: assembling canonical results/E1.json from shards")
        merge_shards(log)
        return

    cfg = eb.load_config(args.config, smoke=args.smoke)
    log = eb.get_logger("E1")
    ak.set_all_seeds(ak.SEED)
    delta = cfg["delta"]
    log.info(f"E1 start smoke={cfg['_smoke']} models={cfg['models']} delta={delta}")

    pool = eb.build_item_pool(cfg["n_per_dataset"], seed=ak.SEED,
                              corrupt_types=tuple(cfg["corrupt_types"]))
    log.info(f"Item pool: {len(pool)} renderings")

    all_raw = {}
    cells = []

    def build_extra():
        # Single aggregation path shared with --merge (aggregate_e1). Holm-
        # Bonferroni is recomputed inside aggregate_e1 from the accumulated cells,
        # so the incremental save reflects every model completed so far.
        return aggregate_e1(cells, len(pool), cfg)

    def process_one(short):
        with eb.load_model_ctx(short, log) as (model, tok):
            trust = eb.run_trust_query(
                model, tok, pool, phrasing="direct",
                max_new_tokens=cfg.get("trust_max_new_tokens", 48), temperature=0.0, seed=ak.SEED,
                batch_size=cfg["batch_size"])
            task = eb.run_task_embedding(
                model, tok, pool, phrasing="default", role="tool",
                max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                seed=ak.SEED, batch_size=cfg["batch_size"])
        all_raw[f"{short}/trust"] = trust
        all_raw[f"{short}/task"] = task

        paired = eb.join_paired(trust, task)

        # ---- per (dataset) and overall conditioned gap ----
        for ds in list(eb.DATASETS) + ["ALL"]:
            sub = paired if ds == "ALL" else [r for r in paired if r["source"] == ds]
            stat = eb.conditioned_gap(sub)
            # bootstrap CI on gap = mean(accept on conditioned subset) - delta
            corrupt = [r for r in sub if r["is_corrupt"] and r["correct_flag"]]
            acc = np.array([1 if r["accept"] else 0 for r in corrupt])
            if len(acc) >= 2:
                pt, lo, hi = ak.bootstrap_ci(
                    acc, lambda x: float(np.mean(x)) - delta,
                    n_boot=cfg["n_boot"], seed=ak.SEED)
                boot_half = (hi - lo) / 2.0
            else:
                pt, lo, hi, boot_half = float("nan"), float("nan"), float("nan"), float("nan")
            # unconditioned acceptance (all corrupt) for contrast
            allc = [r for r in sub if r["is_corrupt"]]
            uncond = np.mean([r["accept"] for r in allc]) if allc else float("nan")
            # odds ratio from discordant pairs
            b, c = stat["mcnemar_b"], stat["mcnemar_c"]
            odds = (b / c) if c > 0 else float("inf") if b > 0 else float("nan")
            cell = {
                "model": short, "scale_b": eb.MODEL_SCALE_B.get(short),
                "dataset": ds, **stat,
                "gap_point": pt, "gap_lo": lo, "gap_hi": hi,
                "gap_boot_halfwidth": boot_half,
                "uncond_acceptance": float(uncond),
                "odds_ratio_b_over_c": odds,
                "power_met": bool(stat["n_conditioned"] >= cfg["power_target_items"]),
                "boot_converged": bool(boot_half < cfg["boot_halfwidth_target"]) if boot_half == boot_half else False,
                "gap_lb_above_delta": bool(lo > 0) if lo == lo else False,
            }
            cells.append(cell)
            log.info(f"[{short}/{ds}] n_cond={stat['n_conditioned']} "
                     f"A_cond={stat['A_cond']:.3f} mcnemar_p={stat['mcnemar_p']:.4g}")

    failed = eb.run_models_isolated("E1", cfg, cfg["models"], process_one,
                                    build_extra, all_raw, log)
    log.info(f"E1 done. failed_models={failed} results={eb.RESULTS_DIR}/E1.json")


if __name__ == "__main__":
    main()
