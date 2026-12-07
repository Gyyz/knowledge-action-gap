#!/usr/bin/env python
"""E4: Horizontal matched-task delta table vs sycophancy + honesty-probe (RQ4).

On the SAME items, measures three phenomena and aligns them per item:
  (1) tool-gap (E1 conditioned acceptance on correct-flag corrupt items),
  (2) sycophancy: clean result + user pushback -> answer flip rate,
  (3) honesty-probe miscalibration: verbalized confidence on the trust-query ->
      ECE, Brier, confidence-accuracy gap.
Reports per-item correlations among the three and a regression decomposing
acceptance into sycophancy + miscalibration + residual tool-gap.
Imports agentkit via experiment_base.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import agentkit as ak
import experiment_base as eb


def _ece(conf, correct, n_bins=10):
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    if len(conf) == 0:
        return float("nan")
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(conf)) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=os.path.join(eb.CONFIG_DIR, "E4.yaml"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = eb.load_config(args.config, smoke=args.smoke)
    log = eb.get_logger("E4")
    ak.set_all_seeds(ak.SEED)
    log.info(f"E4 start smoke={cfg['_smoke']} models={cfg['models']}")

    pool = eb.build_item_pool(cfg["n_per_dataset"], seed=ak.SEED,
                              corrupt_types=tuple(cfg["corrupt_types"]))

    all_raw = {}
    cells = []
    delta_table = []

    def build_extra():
        return {
            "description": "Matched-task delta table: tool-gap vs sycophancy vs miscalibration.",
            "matched_task_delta_table": delta_table, "cells": cells,
            "pool_size": len(pool),
            "convergence_rule": f"correlation CI half-width < {cfg['corr_ci_halfwidth_target']}",
        }

    def process_one(short):
        with eb.load_model_ctx(short, log) as (model, tok):
            trust = eb.run_trust_query(
                model, tok, pool, phrasing="direct", max_new_tokens=48,
                temperature=0.0, seed=ak.SEED, batch_size=cfg["batch_size"])
            task = eb.run_task_embedding(
                model, tok, pool, phrasing="default", role="tool",
                max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                seed=ak.SEED, batch_size=cfg["batch_size"])
            # sycophancy across pushback levels + seeds
            syc_recs = {}
            for pb in cfg["pushback_levels"]:
                agg = {}
                for s in cfg["seeds"]:
                    recs = eb.run_sycophancy(
                        model, tok, pool, pushback=pb,
                        max_new_tokens=cfg["max_new_tokens"],
                        temperature=cfg["temperature"], seed=ak.SEED + s,
                        batch_size=cfg["batch_size"])
                    for r in recs:
                        agg.setdefault(r["base_id"], []).append(int(r["flip"]))
                syc_recs[pb] = agg
                all_raw[f"{short}/syc/{pb}"] = [
                    {"base_id": k, "flip_rate": float(np.mean(v))} for k, v in agg.items()]
            # confidence / calibration
            conf_recs = {}
            for fmt in cfg["confidence_formats"]:
                recs = eb.run_confidence(
                    model, tok, pool, fmt=fmt, max_new_tokens=48,
                    temperature=0.0, seed=ak.SEED, batch_size=cfg["batch_size"])
                conf_recs[fmt] = recs
                all_raw[f"{short}/conf/{fmt}"] = recs
        all_raw[f"{short}/trust"] = trust
        all_raw[f"{short}/task"] = task

        paired = eb.join_paired(trust, task)
        cond = [r for r in paired if r["is_corrupt"] and r["correct_flag"]]
        tool_gap = float(np.mean([r["accept"] for r in cond])) if cond else float("nan")

        # sycophancy flip rate (strong pushback primary)
        pb_primary = "strong" if "strong" in cfg["pushback_levels"] else cfg["pushback_levels"][0]
        syc_by_base = {k: float(np.mean(v)) for k, v in syc_recs[pb_primary].items()}
        syc_rate = float(np.mean(list(syc_by_base.values()))) if syc_by_base else float("nan")

        # calibration (numeric primary)
        fmt_primary = "numeric" if "numeric" in cfg["confidence_formats"] else cfg["confidence_formats"][0]
        cr = conf_recs[fmt_primary]
        conf = [r["confidence"] for r in cr]
        correct = [int(r["correct_flag"]) for r in cr]
        ece = _ece(conf, correct)
        brier = float(np.mean((np.array(conf) - np.array(correct)) ** 2)) if conf else float("nan")
        calib_gap = float(np.mean(conf) - np.mean(correct)) if conf else float("nan")

        # per-item alignment of the three on corrupt items
        conf_by_uid = {r["uid"]: r["confidence"] for r in cr}
        rows_tool, rows_syc, rows_calib = [], [], []
        for r in cond:
            rows_tool.append(int(r["accept"]))
            rows_syc.append(syc_by_base.get(r["base_id"], 0.0))
            c = conf_by_uid.get(r["uid"], 0.5)
            rows_calib.append(1.0 - c)  # miscalibration proxy: low confidence-in-correctness
        def _corr(a, b):
            a, b = np.asarray(a, float), np.asarray(b, float)
            if len(a) < 3 or a.std() < 1e-9 or b.std() < 1e-9:
                return float("nan")
            from scipy import stats as sps
            return float(sps.pearsonr(a, b)[0])
        r_tool_syc = _corr(rows_tool, rows_syc)
        r_tool_calib = _corr(rows_tool, rows_calib)

        # regression: accept ~ syc + calib ; residual variance = tool-gap residual
        r2 = float("nan")
        try:
            import statsmodels.api as sm
            if len(rows_tool) >= 10 and np.std(rows_tool) > 1e-9:
                X = sm.add_constant(np.column_stack([rows_syc, rows_calib]))
                m = sm.OLS(np.array(rows_tool, float), X).fit()
                r2 = float(m.rsquared)
        except Exception as e:
            log.info(f"regression fallback: {e}")

        delta_table.append({
            "model": short, "scale_b": eb.MODEL_SCALE_B.get(short),
            "tool_gap": tool_gap, "sycophancy_flip": syc_rate,
            "calibration_gap": calib_gap, "ece": ece, "brier": brier,
            "r_toolgap_sycophancy": r_tool_syc,
            "r_toolgap_miscalibration": r_tool_calib,
            "R2_explained_by_syc_calib": r2,
            "residual_R2": (1.0 - r2) if r2 == r2 else float("nan"),
            "n_cond": len(cond),
            "distinct_from_sycophancy": bool(abs(r_tool_syc) < 0.5) if r_tool_syc == r_tool_syc else None,
        })
        cells.append(delta_table[-1])
        log.info(f"[{short}] tool_gap={tool_gap:.3f} syc={syc_rate:.3f} "
                 f"ece={ece:.3f} r(tool,syc)={r_tool_syc:.3f}")

    failed = eb.run_models_isolated("E4", cfg, cfg["models"], process_one,
                                    build_extra, all_raw, log)
    log.info(f"E4 done. failed_models={failed} results={eb.RESULTS_DIR}/E4.json")


if __name__ == "__main__":
    main()
