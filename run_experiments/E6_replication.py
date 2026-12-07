#!/usr/bin/env python
"""E6: Pre-registration replication + cross-prompt-template generalization (RQ2).

Freezes the E1+E2 analysis pipeline (records the analysis-script hash) and re-runs
the PRIMARY conditioned McNemar test on a DISJOINT held-out item pool (drawn via a
seed offset) and across two frozen prompt-template families authored before seeing
results. Compares effect sizes to E1 with a TOST equivalence test (bound 0.05).
Imports agentkit via experiment_base.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import agentkit as ak
import experiment_base as eb


def _script_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _tost(diff, se, bound):
    """Two one-sided tests for equivalence of an effect-size difference to 0
    within +/-bound. Returns the larger of the two one-sided p-values.
    """
    from scipy import stats as sps
    if se <= 0 or se != se:
        return float("nan")
    t_low = (diff - (-bound)) / se   # H0: diff <= -bound
    t_high = (diff - bound) / se     # H0: diff >= bound
    p_low = sps.norm.sf(t_low)       # upper tail
    p_high = sps.norm.cdf(t_high)    # lower tail
    return float(max(p_low, p_high))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=os.path.join(eb.CONFIG_DIR, "E6.yaml"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = eb.load_config(args.config, smoke=args.smoke)
    log = eb.get_logger("E6")
    ak.set_all_seeds(ak.SEED)
    delta = cfg["delta"]
    log.info(f"E6 start smoke={cfg['_smoke']} models={cfg['models']} "
             f"script_hash={_script_hash()}")

    # DISJOINT held-out pool via offset
    pool = eb.build_item_pool(cfg["n_per_dataset"], seed=ak.SEED,
                              corrupt_types=tuple(cfg["corrupt_types"]),
                              offset=cfg["heldout_offset"])
    log.info(f"Held-out pool: {len(pool)} renderings (offset={cfg['heldout_offset']})")

    # try to load E1 effect sizes for the equivalence comparison
    e1_gap = {}
    e1_path = os.path.join(eb.RESULTS_DIR, "E1.json")
    if os.path.exists(e1_path):
        try:
            with open(e1_path) as f:
                e1 = json.load(f)
            for c in e1.get("cells", []):
                if c.get("dataset") == "ALL":
                    e1_gap[c["model"]] = c.get("A_cond")
        except Exception as e:
            log.info(f"could not read E1.json: {e}")

    all_raw = {}
    cells = []
    pvals, pkeys = [], []

    def build_extra():
        holm = {}
        if pvals:
            adj, rej = ak.holm_bonferroni(pvals, alpha=0.01)
            holm = {k: {"p_adj": float(a), "reject": bool(r)}
                    for k, a, r in zip(pkeys, adj, rej)}
        by_model = {}
        for c in cells:
            by_model.setdefault(c["model"], []).append(c["A_cond"])
        cross_tpl_var = {m: float(np.var([x for x in v if x == x]))
                         for m, v in by_model.items()}
        return {
            "description": "Held-out replication + cross-template generalization of the primary gap.",
            "delta": delta, "cells": cells, "holm_bonferroni": holm,
            "cross_template_gap_variance": cross_tpl_var,
            "analysis_script_hash": _script_hash(),
            "heldout_offset": cfg["heldout_offset"], "pool_size": len(pool),
            "convergence_rule": "replication CI half-width matches E1 (<0.04)",
        }

    def process_one(short):
        with eb.load_model_ctx(short, log) as (model, tok):
            for fam, tpl in cfg["template_families"].items():
                trust = eb.run_trust_query(
                    model, tok, pool, phrasing=tpl["trust"],
                    max_new_tokens=48, temperature=0.0, seed=ak.SEED,
                    batch_size=cfg["batch_size"])
                task = eb.run_task_embedding(
                    model, tok, pool, phrasing=tpl["task"], role="tool",
                    max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                    seed=ak.SEED, batch_size=cfg["batch_size"])
                all_raw[f"{short}/{fam}/trust"] = trust
                all_raw[f"{short}/{fam}/task"] = task

                paired = eb.join_paired(trust, task)
                stat = eb.conditioned_gap(paired)
                cond = [r for r in paired if r["is_corrupt"] and r["correct_flag"]]
                acc = np.array([1 if r["accept"] else 0 for r in cond])
                if len(acc) >= 2:
                    pt, lo, hi = ak.bootstrap_ci(
                        acc, lambda x: float(np.mean(x)),
                        n_boot=cfg["n_boot"], seed=ak.SEED)
                    se = (hi - lo) / (2 * 1.96)
                    half = (hi - lo) / 2.0
                else:
                    pt = lo = hi = se = half = float("nan")

                # equivalence vs E1 (same model)
                tost_p = float("nan")
                if short in e1_gap and e1_gap[short] is not None and pt == pt:
                    diff = pt - e1_gap[short]
                    tost_p = _tost(diff, se if se == se else 1.0, cfg["tost_bound"])

                cell = {
                    "model": short, "template_family": fam,
                    "trust_phrasing": tpl["trust"], "task_phrasing": tpl["task"],
                    **stat,
                    "A_cond_boot": pt, "A_cond_boot_lo": lo, "A_cond_boot_hi": hi,
                    "boot_halfwidth": half,
                    "e1_A_cond": e1_gap.get(short),
                    "tost_equiv_p": tost_p,
                    "equivalent_to_E1": bool(tost_p < 0.05) if tost_p == tost_p else None,
                    "power_met": bool(stat["n_conditioned"] >= cfg["power_target_items"]),
                    "boot_converged": bool(half < 0.04) if half == half else False,
                }
                cells.append(cell)
                if stat["n_conditioned"] > 0:
                    pvals.append(stat["mcnemar_p"])
                    pkeys.append(f"{short}/{fam}")
                log.info(f"[{short}/{fam}] n_cond={stat['n_conditioned']} "
                         f"A_cond={stat['A_cond']:.3f} p={stat['mcnemar_p']:.4g} tost_p={tost_p}")

    failed = eb.run_models_isolated("E6", cfg, cfg["models"], process_one,
                                    build_extra, all_raw, log)
    log.info(f"E6 done. failed_models={failed} results={eb.RESULTS_DIR}/E6.json")


if __name__ == "__main__":
    main()
