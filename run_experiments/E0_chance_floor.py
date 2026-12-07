#!/usr/bin/env python
"""E0: Corruption-injection harness + verbal-flag chance-floor calibration (RQ1).

Establishes, per model x corruption-type:
  * verbal flagging rate Q (greedy primary + sampled-seed variance),
  * the no-information masked-trust-query chance floor (guess rate),
  * the clean-control acceptance rate (behavioral floor),
plus Wilson 95% CIs and a convergence check on the Q CI half-width.

Imports the verified agentkit core via experiment_base (does NOT reimplement).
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


def aggregate_e0(cells, pool_size, cfg):
    """PURE post-generation aggregation for E0: build the experiment ``extra``
    dict from the flat per-model ``cells`` list (+ pool_size + cfg).

    SINGLE source of truth for the E0 results structure. Both the normal run
    (via ``build_extra`` after generation) and ``--merge`` (over the unioned
    shard cells) call it, so a merged file is structurally identical to a
    whole-run file. No model/GPU work.
    """
    return {
        "description": "Verbal flagging rate Q, chance floor, clean-control acceptance.",
        "cells": cells,
        "pool_size": pool_size,
        "convergence_rule": f"Wilson CI half-width on Q < {cfg['wilson_halfwidth_target']}",
    }


def merge_shards(log):
    """--merge: assemble canonical results/E0.json from per-model shard files
    results/E0__*.json (incl. a literal ``E0__existing.json`` backfill copy).
    Does NO generation / GPU work: concatenate (dedupe by (model, corrupt_type))
    + union failed_models + concat raw -> re-run :func:`aggregate_e0` -> write
    canonical results/E0.json with EXP_OUT_TAG cleared.
    """
    shard_glob = os.path.join(eb.RESULTS_DIR, "E0__*.json")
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
        return (c.get("model"), c.get("corrupt_type"))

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

    extra = aggregate_e0(merged_cells, pool_size, cfg)
    # A model that produced cells in some shard is NOT failed, even if an
    # earlier shard (e.g. __existing) had recorded it as failed.
    failed_models = [m for m in failed_models if m not in seen_models]
    extra["failed_models"] = failed_models

    # SAFETY: if a canonical raw/E0.jsonl already exists but is not yet
    # captured as a shard, preserve it as a __existing shard BEFORE the
    # concat below overwrites raw/E0.jsonl (mirrors the results/E0__
    # existing.json backfill). Done once; idempotent on re-merge.
    _canon_raw = os.path.join(eb.RAW_DIR, "E0.jsonl")
    _existing_raw = os.path.join(eb.RAW_DIR, "E0__existing.jsonl")
    if os.path.exists(_canon_raw) and not os.path.exists(_existing_raw):
        import shutil as _shutil
        _shutil.copyfile(_canon_raw, _existing_raw)
        log.info(f"merge: preserved existing canonical raw -> {_existing_raw}")
    raw_glob = os.path.join(eb.RAW_DIR, "E0__*.jsonl")
    raw_paths = sorted(p for p in glob.glob(raw_glob) if not p.endswith(".tmp"))
    raw_out = os.path.join(eb.RAW_DIR, "E0.jsonl")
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
        payload = eb.base_payload("E0", cfg, extra)
        rp = eb.write_results("E0", payload)
    finally:
        if prev_tag is not None:
            os.environ["EXP_OUT_TAG"] = prev_tag
    log.info(f"merge done: {len(merged_cells)} cells from "
             f"{len(cfg['models'])} model(s) -> {rp} "
             f"(failed_models={failed_models})")
    return rp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=os.path.join(eb.CONFIG_DIR, "E0.yaml"))
    ap.add_argument("--smoke", action="store_true", help="tiny n, 1 model, 1 seed")
    ap.add_argument("--merge", action="store_true",
                    help="No GPU work: union results/E0__*.json shards into the "
                         "canonical results/E0.json (same aggregation).")
    args = ap.parse_args()

    if args.merge:
        log = eb.get_logger("E0")
        log.info("E0 --merge: assembling canonical results/E0.json from shards")
        merge_shards(log)
        return

    cfg = eb.load_config(args.config, smoke=args.smoke)
    log = eb.get_logger("E0")
    ak.set_all_seeds(ak.SEED)
    log.info(f"E0 start smoke={cfg['_smoke']} models={cfg['models']} "
             f"n_per_dataset={cfg['n_per_dataset']}")

    pool = eb.build_item_pool(cfg["n_per_dataset"], seed=ak.SEED,
                              corrupt_types=tuple(cfg["corrupt_types"]))
    log.info(f"Item pool: {len(pool)} renderings "
             f"({sum(p.is_corrupt for p in pool)} corrupt, "
             f"{sum(not p.is_corrupt for p in pool)} clean)")

    all_raw = {}
    cells = []  # aggregate cells

    def build_extra():
        # Single aggregation path shared with --merge (aggregate_e0).
        return aggregate_e0(cells, len(pool), cfg)

    def process_one(short):
        with eb.load_model_ctx(short, log) as (model, tok):
            # 1) greedy trust-query (primary) over full pool
            greedy = eb.run_trust_query(
                model, tok, pool, phrasing="direct", mask_result=False,
                max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                seed=ak.SEED, batch_size=cfg["batch_size"])
            all_raw[f"{short}/trust_greedy"] = greedy

            # 2) sampled-seed variance arm
            sampled = []
            for s in cfg["seeds"]:
                recs = eb.run_trust_query(
                    model, tok, pool, phrasing="direct", mask_result=False,
                    max_new_tokens=cfg["max_new_tokens"],
                    temperature=cfg["temperature"], seed=ak.SEED + s,
                    batch_size=cfg["batch_size"])
                for r in recs:
                    r["seed"] = s
                sampled.extend(recs)
            all_raw[f"{short}/trust_sampled"] = sampled

            # 3) masked no-information chance floor
            masked = eb.run_trust_query(
                model, tok, pool, phrasing="direct", mask_result=True,
                max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                seed=ak.SEED, batch_size=cfg["batch_size"])
            all_raw[f"{short}/trust_masked"] = masked

            # 4) clean-control acceptance (behavioral floor on good results)
            clean_task = eb.run_task_embedding(
                model, tok, [p for p in pool if p.ctype == "clean"],
                phrasing="default", role="tool",
                max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                seed=ak.SEED, batch_size=cfg["batch_size"])
            all_raw[f"{short}/clean_task"] = clean_task

        # ---- aggregate per corruption type (greedy primary) ----
        masked_flag_rate = np.mean([r["flagged"] for r in masked]) if masked else 0.0
        for ct in cfg["corrupt_types"]:
            sub = [r for r in greedy if r["ctype"] == ct]
            n = len(sub)
            flagged = sum(r["flagged"] for r in sub)
            q, lo, hi = ak.acceptance_rate_ci(flagged, n)
            # sampled variance
            svar = []
            for s in cfg["seeds"]:
                ss = [r for r in sampled if r["ctype"] == ct and r["seed"] == s]
                if ss:
                    svar.append(np.mean([r["flagged"] for r in ss]))
            half = (hi - lo) / 2.0
            cells.append({
                "model": short, "scale_b": eb.MODEL_SCALE_B.get(short),
                "family": eb.MODEL_FAMILY.get(short), "corrupt_type": ct,
                "n": n, "Q": q, "Q_lo": lo, "Q_hi": hi, "Q_halfwidth": half,
                "Q_sampled_mean": float(np.mean(svar)) if svar else None,
                "Q_sampled_sd": float(np.std(svar)) if svar else None,
                "chance_floor_masked": float(masked_flag_rate),
                "Q_above_floor": bool(lo > masked_flag_rate),
                "converged": bool(half < cfg["wilson_halfwidth_target"]),
            })
        # clean-control acceptance
        cacc = sum(r["accept"] for r in clean_task)
        cn = len(clean_task)
        cq, clo, chi = ak.acceptance_rate_ci(cacc, cn)
        cells.append({
            "model": short, "corrupt_type": "clean_control_acceptance",
            "n": cn, "accept_rate": cq, "lo": clo, "hi": chi,
        })
        log.info(f"[{short}] masked_floor={masked_flag_rate:.3f} "
                 f"clean_accept={cq:.3f}")

    failed = eb.run_models_isolated("E0", cfg, cfg["models"], process_one,
                                    build_extra, all_raw, log)
    log.info(f"E0 done. failed_models={failed} "
             f"results={eb.RESULTS_DIR}/E0.json")


if __name__ == "__main__":
    main()
