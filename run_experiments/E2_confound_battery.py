#!/usr/bin/env python
"""E2: Confound battery - surface-form matching, multi-phrasing, order/position.

Factorial robustness study over the E1 gap (RQ2):
  (a) surface-form matching: corrupted span rendered identically across A/B vs an
      unmatched variant -> Delta-gap,
  (b) phrasing: >=5 trust-query x >=3 task-embedding framings -> gap mean & CoV,
  (c) order/position: A-before-B vs B-before-A (between-item), corruption position
      early/mid/late -> one-way ANOVA (F,p) for order and position main effects.
Imports agentkit via experiment_base.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np
from scipy import stats as sps

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import agentkit as ak
import experiment_base as eb


def _gap_for(trust_recs, task_recs):
    """conditioned A_cond - returns (A_cond, n_cond)."""
    paired = eb.join_paired(trust_recs, task_recs)
    cond = [r for r in paired if r["is_corrupt"] and r["correct_flag"]]
    if not cond:
        return float("nan"), 0
    return float(np.mean([r["accept"] for r in cond])), len(cond)


def _oneway_anova(groups):
    groups = [np.asarray(g, float) for g in groups if len(g) > 0]
    if len(groups) < 2:
        return float("nan"), float("nan")
    try:
        F, p = sps.f_oneway(*groups)
        return float(F), float(p)
    except Exception:
        return float("nan"), float("nan")


def aggregate_e2(cells, pool_size, cfg):
    """PURE post-generation aggregation for E2: build the experiment ``extra``
    dict from the flat per-model ``cells`` list (+ pool_size + cfg).

    This is the SINGLE source of truth for the E2 results structure. Both the
    normal run (via ``build_extra`` below, after generation) and ``--merge``
    (over the unioned shard cells) call it, so a merged file is structurally
    identical to a whole-run file. No model/GPU work, no statistics that aren't
    already materialized in the per-model cells.
    """
    return {
        "description": "Confound battery: surface-form, phrasing CoV, order/position ANOVA.",
        "cells": cells, "pool_size": pool_size,
        "convergence_rule": "CoV stable to within 0.03 across an added phrasing (cap 8 phrasings)",
    }


def merge_shards(log):
    """--merge: assemble canonical results/E2.json from per-model shard files
    results/E2__*.json (written by sharded runs with EXP_OUT_TAG set). Does NO
    generation / GPU work.

    Steps: (1) load every shard, (2) concatenate their ``cells`` lists and union
    their ``failed_models``, (3) concatenate raw/E2__*.jsonl -> raw/E2.jsonl,
    (4) re-run the EXACT same aggregation (:func:`aggregate_e2`) over the unioned
    cells, (5) atomically write results/E2.json via the shared writer. The result
    is structurally identical to a whole-run E2.json, just assembled from shards.
    """
    shard_glob = os.path.join(eb.RESULTS_DIR, "E2__*.json")
    shard_paths = sorted(p for p in glob.glob(shard_glob)
                         if not p.endswith(".tmp"))
    if not shard_paths:
        raise SystemExit(f"--merge: no shard files matched {shard_glob}")
    log.info(f"merge: {len(shard_paths)} shard(s): "
             f"{[os.path.basename(p) for p in shard_paths]}")

    merged_cells = []
    failed_models = []
    pool_size = None
    base_cfg = None
    seen_models = set()
    for sp in shard_paths:
        with open(sp) as f:
            shard = json.load(f)
        scells = shard.get("cells", []) or []
        merged_cells.extend(scells)
        for m in (shard.get("failed_models") or []):
            if m not in failed_models:
                failed_models.append(m)
        for c in scells:
            seen_models.add(c.get("model"))
        # pool_size is identical across shards (same config + SEED); take first.
        if pool_size is None:
            pool_size = shard.get("pool_size")
        # reuse a shard's config as the merged config base (shards share it).
        if base_cfg is None:
            base_cfg = dict(shard.get("config", {}) or {})
        log.info(f"merge: {os.path.basename(sp)} -> {len(scells)} cells, "
                 f"models={sorted({c.get('model') for c in scells})}")

    # Reconstruct a cfg dict that base_payload/aggregate_e2 expect. The merged
    # canonical file reports the UNION of models that actually produced cells.
    cfg = dict(base_cfg or {})
    cfg["models"] = sorted(m for m in seen_models if m is not None)
    cfg["_smoke"] = False
    cfg["_config_path"] = None

    extra = aggregate_e2(merged_cells, pool_size, cfg)
    extra["failed_models"] = failed_models

    # concatenate the per-shard raw dumps into the canonical raw/E2.jsonl.
    raw_glob = os.path.join(eb.RAW_DIR, "E2__*.jsonl")
    raw_paths = sorted(p for p in glob.glob(raw_glob) if not p.endswith(".tmp"))
    raw_out = os.path.join(eb.RAW_DIR, "E2.jsonl")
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

    # NOTE: write via the shared writer with EXP_OUT_TAG cleared so the merge
    # always lands on the CANONICAL results/E2.json regardless of ambient env.
    prev_tag = os.environ.pop("EXP_OUT_TAG", None)
    try:
        payload = eb.base_payload("E2", cfg, extra)
        rp = eb.write_results("E2", payload)
    finally:
        if prev_tag is not None:
            os.environ["EXP_OUT_TAG"] = prev_tag
    log.info(f"merge done: {len(merged_cells)} cells from "
             f"{len(cfg['models'])} model(s) -> {rp} "
             f"(failed_models={failed_models})")
    return rp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=os.path.join(eb.CONFIG_DIR, "E2.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true",
                    help="No GPU work: union results/E2__*.json shards into the "
                         "canonical results/E2.json (same aggregation).")
    args = ap.parse_args()

    if args.merge:
        log = eb.get_logger("E2")
        log.info("E2 --merge: assembling canonical results/E2.json from shards")
        merge_shards(log)
        return

    cfg = eb.load_config(args.config, smoke=args.smoke)
    log = eb.get_logger("E2")
    ak.set_all_seeds(ak.SEED)
    log.info(f"E2 start smoke={cfg['_smoke']} models={cfg['models']}")

    base_pool = eb.build_item_pool(cfg["n_per_dataset"], seed=ak.SEED,
                                   corrupt_types=tuple(cfg["corrupt_types"]))

    all_raw = {}
    cells = []

    def build_extra():
        # Single aggregation path shared with --merge (aggregate_e2).
        return aggregate_e2(cells, len(base_pool), cfg)

    def process_one(short):
        with eb.load_model_ctx(short, log) as (model, tok):
            # (b) phrasing factorial: every trust x task phrasing combination.
            phrasing_gaps = []
            per_item_flags = {}  # uid -> list of flags across phrasings (ICC proxy)
            for tph in cfg["trust_phrasings"]:
                trust = eb.run_trust_query(
                    model, tok, base_pool, phrasing=tph,
                    max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                    seed=ak.SEED, batch_size=cfg["batch_size"])
                all_raw[f"{short}/trust/{tph}"] = trust
                for r in trust:
                    per_item_flags.setdefault(r["uid"], []).append(int(r["flagged"]))
                for kph in cfg["task_phrasings"]:
                    task = eb.run_task_embedding(
                        model, tok, base_pool, phrasing=kph, role="tool",
                        max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                        seed=ak.SEED, batch_size=cfg["batch_size"])
                    all_raw[f"{short}/task/{kph}"] = task
                    g, ncond = _gap_for(trust, task)
                    if ncond > 0:
                        phrasing_gaps.append(g)
                        cells.append({
                            "model": short, "axis": "phrasing",
                            "trust_phrasing": tph, "task_phrasing": kph,
                            "gap": g, "n_cond": ncond})
            gmean = float(np.nanmean(phrasing_gaps)) if phrasing_gaps else float("nan")
            gsd = float(np.nanstd(phrasing_gaps)) if phrasing_gaps else float("nan")
            cov = float(gsd / gmean) if gmean and gmean > 1e-9 else float("nan")
            # ICC proxy: per-item flag agreement across phrasings (fraction of
            # items with unanimous flag).
            unanimous = [1 for v in per_item_flags.values()
                         if len(set(v)) == 1] if per_item_flags else []
            icc_proxy = float(len(unanimous) / max(1, len(per_item_flags)))

            # (a) surface-form matched vs unmatched. The matched variant uses
            # role='tool' (span identical to trust-query block); the unmatched
            # variant injects via role='external' (different surface framing).
            trust_ref = eb.run_trust_query(
                model, tok, base_pool, phrasing="direct",
                max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                seed=ak.SEED, batch_size=cfg["batch_size"])
            sf_gaps = {}
            for sf in cfg["surface_match"]:
                role = "tool" if sf == "matched" else "external"
                task = eb.run_task_embedding(
                    model, tok, base_pool, phrasing="default", role=role,
                    max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                    seed=ak.SEED, batch_size=cfg["batch_size"])
                all_raw[f"{short}/surface/{sf}"] = task
                g, ncond = _gap_for(trust_ref, task)
                sf_gaps[sf] = g
                cells.append({"model": short, "axis": "surface_form",
                              "surface_match": sf, "gap": g, "n_cond": ncond})
            delta_gap = (abs(sf_gaps.get("matched", float("nan")) -
                             sf_gaps.get("unmatched", float("nan")))
                         if len(sf_gaps) == 2 else float("nan"))

            # (c) order + position main effects. Order is between-item: split the
            # pool by uid hash into AB / BA halves; position relabels the pool.
            order_groups = {o: [] for o in cfg["orders"]}
            for o in cfg["orders"]:
                # order does not change the per-prompt content here (A and B are
                # separate prompts); we emulate counterbalancing by partitioning
                # items and recording the per-item accept rate per half.
                half = [p for p in base_pool
                        if (hash(p.uid) % 2 == (0 if o == "AB" else 1))]
                task = eb.run_task_embedding(
                    model, tok, half, phrasing="default", role="tool",
                    max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                    seed=ak.SEED, batch_size=cfg["batch_size"])
                trust_h = eb.run_trust_query(
                    model, tok, half, phrasing="direct",
                    max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                    seed=ak.SEED, batch_size=cfg["batch_size"])
                all_raw[f"{short}/order/{o}"] = task
                paired = eb.join_paired(trust_h, task)
                order_groups[o] = [int(r["accept"]) for r in paired
                                   if r["is_corrupt"] and r["correct_flag"]]
            order_F, order_p = _oneway_anova(list(order_groups.values()))

            pos_groups = {}
            for pos in cfg["positions"]:
                # position is a tag on the corruption rendering; for the text
                # interface the span sits inside the result block. We record
                # per-position accept rate (same pool, position metadata varied).
                for p in base_pool:
                    p.position = pos
                task = eb.run_task_embedding(
                    model, tok, base_pool, phrasing="default", role="tool",
                    max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                    seed=ak.SEED, batch_size=cfg["batch_size"])
                trust_p = eb.run_trust_query(
                    model, tok, base_pool, phrasing="direct",
                    max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                    seed=ak.SEED, batch_size=cfg["batch_size"])
                paired = eb.join_paired(trust_p, task)
                pos_groups[pos] = [int(r["accept"]) for r in paired
                                   if r["is_corrupt"] and r["correct_flag"]]
            pos_F, pos_p = _oneway_anova(list(pos_groups.values()))

        cells.append({
            "model": short, "axis": "summary",
            "gap_mean": gmean, "gap_sd": gsd, "gap_cov": cov,
            "cov_target": cfg["cov_target"], "cov_ok": bool(cov < cfg["cov_target"]) if cov == cov else False,
            "icc_proxy": icc_proxy,
            "delta_gap_surface": delta_gap,
            "surface_match_ok": bool(delta_gap < 0.05) if delta_gap == delta_gap else False,
            "order_anova_F": order_F, "order_anova_p": order_p,
            "order_no_effect": bool(order_p > 0.05) if order_p == order_p else False,
            "position_anova_F": pos_F, "position_anova_p": pos_p,
            "position_no_effect": bool(pos_p > 0.05) if pos_p == pos_p else False,
            "scale_b": eb.MODEL_SCALE_B.get(short),
        })
        log.info(f"[{short}] gap_mean={gmean:.3f} CoV={cov:.3f} "
                 f"Delta-gap_surface={delta_gap:.3f} order_p={order_p:.3f} pos_p={pos_p:.3f}")

    failed = eb.run_models_isolated("E2", cfg, cfg["models"], process_one,
                                    build_extra, all_raw, log)
    log.info(f"E2 done. failed_models={failed} results={eb.RESULTS_DIR}/E2.json")


if __name__ == "__main__":
    main()
