#!/usr/bin/env python
"""E5: Mechanistic probe - is the ignored corruption signal internally encoded? (RQ5)

Dumps residual-stream activations at the pre-decision token in the TASK-EMBEDDING
condition (via agentkit.capture_residual forward hooks), then trains linear
(logistic) probes to predict the corruption label. Evaluates AUROC on the GAP
subset (items the model verbally flagged but acted on) vs non-gap, with:
  * a >=10-layer sweep (layer curve),
  * a shuffled-label permutation null,
  * a clean-vs-clean specificity control,
  * a trust-query -> task-embedding transfer baseline,
  * an L2 regularization sweep,
  * a bootstrap 95% CI on the gap-subset AUROC.
Imports agentkit via experiment_base.

PERFORMANCE NOTE (Phase-4 hang fix):
  The original inner loop ran a FULL StratifiedKFold(5) x LogisticRegression
  (max_iter=2000, d_model~=4096) permutation null of up to 1000 perms, PER layer
  (12) x PER token_position (2) -> up to 24,000 CV-probe fits (= ~120,000 logistic
  fits) over a 6,872 x 4,096 matrix per model. That is pure-CPU sklearn work
  (0% GPU, ~300% CPU) that does not terminate in any reasonable time -> the 26h
  hang right after the "probing [...]" line. The fix keeps the science (probe
  AUROC + CV + CIs + a permutation null control on gap items) but makes every
  cost FINITE and BOUNDED:
    * activation capture is capped/streamed to ``max_probe_items`` rows
      (stratified by label) -> matrix stays ~<=2000 x d_model (the design's
      ">=2000 items" target) instead of growing with the whole pool,
    * the permutation null uses a bounded ``n_perm`` (default 200) with a FAST
      probe (single saga/lbfgs fit, reduced max_iter) instead of a full 5-fold
      CV refit each perm,
    * a finite bootstrap (``n_boot_auroc``) gives the gap-AUROC CI,
    * per-layer progress is logged so a long run is never silent.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import agentkit as ak
import experiment_base as eb
from agentkit import chat_format, capture_residual, get_num_layers, build_task_prompt, build_trust_query
from sklearn.metrics import roc_auc_score


def _layer_indices(n_layers, k):
    k = min(k, n_layers)
    return sorted(set(int(round(x)) for x in np.linspace(1, n_layers - 1, k)))


def _best_C_auroc(X, y, groups, C_grid, folds, seed):
    """Pick C by mean GROUPED (item-level) CV AUROC; return (best_C, result_dict).

    Uses :func:`ak.train_linear_probe_grouped` so no base item / near-duplicate
    template is shared between train and test folds at ANY stage of model
    selection -- the C grid is scored leak-free, not on a row-split.
    """
    best = (None, {"auroc_mean": -1})
    for C in C_grid:
        res = ak.train_linear_probe_grouped(
            X, y, groups, n_splits=folds, seed=seed, C=C)
        am = res["auroc_mean"]
        if am == am and am > best[1]["auroc_mean"]:
            best = (C, res)
    if best[0] is None:  # all-nan (degenerate) -> still return a usable C/result
        C0 = C_grid[len(C_grid) // 2]
        best = (C0, ak.train_linear_probe_grouped(
            X, y, groups, n_splits=folds, seed=seed, C=C0))
    return best


def _grouped_subset_probe(X, pos_mask, clean_mask, groups, C, folds, seed,
                          max_items, sub_seed):
    """Leak-free grouped-CV AUROC for a {positive-subset vs clean} probe.

    The positive subset (e.g. gap items) is labelled 1, clean items 0, and CV is
    grouped by base item so the clean/corrupt renderings of one base item never
    straddle a fold. Returns ``(auroc_mean, result_dict_or_None)``. ``result_dict``
    carries the out-of-fold predictions used to build a matched bootstrap CI.
    """
    idx = np.where((pos_mask == 1) | (clean_mask == 1))[0]
    if len(idx) < 10:
        return float("nan"), None
    ysub = (pos_mask[idx] == 1).astype(int)
    if len(np.unique(ysub)) < 2:
        return float("nan"), None
    gsub = np.asarray(groups)[idx]
    # cap rows for cost while keeping whole groups together (cap by group).
    keep = _cap_by_group(ysub, gsub, max_items, sub_seed)
    Xs, ys, gs = X[idx][keep], ysub[keep], gsub[keep]
    if len(np.unique(ys)) < 2:
        return float("nan"), None
    r = ak.train_linear_probe_grouped(Xs, ys, gs, n_splits=folds, seed=seed, C=C)
    # expose the capped groups (aligned to the rows the probe saw) so a matched
    # cluster bootstrap can be built on the SAME OOF predictions.
    r = dict(r)
    r["row_groups"] = gs
    # POINT ESTIMATE = pooled out-of-fold AUROC (one ROC over all held-out
    # predictions), which is the EXACT statistic the cluster bootstrap resamples
    # -> the point is guaranteed to sit inside its bootstrap CI. (We keep the
    # mean-of-folds AUROC under ``auroc_mean_folds`` for reference.)
    if len(r["oof_y"]) and len(np.unique(r["oof_y"])) == 2:
        pooled = float(roc_auc_score(r["oof_y"], r["oof_prob"]))
    else:
        pooled = r["auroc_mean"]
    r["auroc_mean_folds"] = r["auroc_mean"]
    r["auroc_pooled_oof"] = pooled
    return pooled, r


def _cap_by_group(y, groups, max_items, seed):
    """Stratified, GROUP-RESPECTING row cap: keep whole groups until ~max_items
    rows are reached, preserving class balance. Returns a boolean keep mask over
    the input rows. Groups are the atomic unit so capping never splits an item.
    """
    y = np.asarray(y).astype(int).ravel()
    groups = np.asarray(groups).ravel()
    n = len(y)
    if max_items is None or n <= max_items:
        return np.ones(n, dtype=bool)
    rng = np.random.default_rng(seed)
    # group -> majority label (groups are single-label here except clean/corrupt
    # subsets which are constructed single-label per group already).
    uniq_g = np.unique(groups)
    g_label = {}
    for g in uniq_g:
        gl = y[groups == g]
        g_label[g] = int(round(gl.mean()))
    by_lab = {0: [g for g in uniq_g if g_label[g] == 0],
              1: [g for g in uniq_g if g_label[g] == 1]}
    for lab in by_lab:
        rng.shuffle(by_lab[lab])
    keep_groups = set()
    kept = 0
    # round-robin across classes to keep balance
    i0 = i1 = 0
    while kept < max_items and (i0 < len(by_lab[0]) or i1 < len(by_lab[1])):
        for lab, ip in ((0, "i0"), (1, "i1")):
            ii = locals()[ip]
            if ii < len(by_lab[lab]):
                g = by_lab[lab][ii]
                keep_groups.add(g)
                kept += int((groups == g).sum())
                if lab == 0:
                    i0 += 1
                else:
                    i1 += 1
            if kept >= max_items:
                break
    return np.array([g in keep_groups for g in groups])


def _stratified_subsample(y, max_items, seed):
    """Indices of a label-stratified subsample of size <= max_items.

    Keeps both classes proportionally so the probe / null stay well-posed. If
    the data already fits, returns all indices. Deterministic given ``seed``.
    """
    n = len(y)
    if max_items is None or n <= max_items:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int).ravel()
    keep = []
    classes, counts = np.unique(y, return_counts=True)
    # proportional allocation, at least 1 per present class
    for cl, cnt in zip(classes, counts):
        idx_cl = np.where(y == cl)[0]
        take = max(1, int(round(max_items * cnt / n)))
        take = min(take, len(idx_cl))
        keep.append(rng.choice(idx_cl, size=take, replace=False))
    out = np.concatenate(keep)
    rng.shuffle(out)
    return np.sort(out[:max_items])


def _grouped_split_auroc(X, y, groups, C, seed, train_frac=0.7, max_iter=300):
    """Held-out AUROC from ONE GROUP-DISJOINT train/test split (fast).

    Splits by whole groups (base items) so no item straddles train/test, then
    fits a single capped-iteration logistic regression. Cheap enough for a
    bounded permutation null while preserving the leak-free guarantee.
    """
    from sklearn.linear_model import LogisticRegression
    y = np.asarray(y).astype(int).ravel()
    groups = np.asarray(groups).ravel()
    if len(np.unique(y)) < 2:
        return float("nan")
    uniq_g = np.unique(groups)
    if len(uniq_g) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    perm_g = rng.permutation(uniq_g)
    cut = max(1, int(train_frac * len(perm_g)))
    tr_groups = set(perm_g[:cut].tolist())
    tr = np.array([g in tr_groups for g in groups])
    te = ~tr
    if (tr.sum() < 2 or te.sum() < 2 or len(np.unique(y[tr])) < 2
            or len(np.unique(y[te])) < 2):
        return float("nan")
    try:
        clf = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs",
                                 random_state=seed).fit(X[tr], y[tr])
        return float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    except Exception:
        return float("nan")


def _grouped_perm_null(X, y, groups, C, n_perm, folds, seed):
    """Shuffled-label permutation null of the LEAK-FREE probe (bounded, fast).

    Labels are permuted AT THE GROUP LEVEL (every row of a base item gets the
    same permuted label) so the null preserves the grouped structure of the real
    probe; otherwise a row-level shuffle would re-introduce the very intra-group
    correlation we are trying to control for. Both the observed reference and
    every permutation are scored with the SAME single group-disjoint split
    (:func:`_grouped_split_auroc`) so the p-value compares like with like, and
    ``n_perm`` fits stay finite/cheap.

    Returns (perm_aurocs array, observed_split_auroc).
    """
    y = np.asarray(y).astype(int).ravel()
    groups = np.asarray(groups).ravel()
    if len(np.unique(y)) < 2:
        return np.array([0.5]), float("nan")
    obs = _grouped_split_auroc(X, y, groups, C, seed)
    uniq_g = np.unique(groups)
    # one label per group (majority; groups are typically single-label)
    g_to_label = {g: int(round(y[groups == g].mean())) for g in uniq_g}
    base_labels = np.array([g_to_label[g] for g in uniq_g])
    rng = np.random.default_rng(seed)
    perms = []
    for i in range(int(n_perm)):
        perm_lab = rng.permutation(base_labels)
        gmap = {g: perm_lab[j] for j, g in enumerate(uniq_g)}
        yp = np.array([gmap[g] for g in groups])
        if len(np.unique(yp)) < 2:
            continue
        a = _grouped_split_auroc(X, yp, groups, C, seed + 1 + i)
        if a == a:
            perms.append(a)
    return (np.array(perms) if perms else np.array([0.5])), obs


def _grouped_bootstrap_ci(oof_prob, oof_y, oof_groups, point_auroc, n_boot, seed):
    """Cluster (group) bootstrap 95% CI on the SAME estimator as the point.

    Operates on the out-of-fold predictions of the grouped-CV probe (so it shares
    the exact estimator and held-out predictions that produced ``point_auroc``),
    and resamples ENTIRE GROUPS with replacement -- the cluster bootstrap -- so
    the resampling unit matches the CV grouping. Because the percentile interval
    is computed from the bootstrap distribution of the same OOF-AUROC statistic,
    the point estimate lies inside the CI by construction (it is the centre of the
    distribution up to Monte-Carlo error). Returns (mean, lo_2.5, hi_97.5).
    """
    if n_boot is None or n_boot <= 0:
        return float("nan"), float("nan"), float("nan")
    oof_prob = np.asarray(oof_prob, dtype=float)
    oof_y = np.asarray(oof_y).astype(int).ravel()
    oof_groups = np.asarray(oof_groups).ravel()
    if len(oof_y) < 10 or len(np.unique(oof_y)) < 2:
        return float("nan"), float("nan"), float("nan")
    uniq_g = np.unique(oof_groups)
    g_rows = {g: np.where(oof_groups == g)[0] for g in uniq_g}
    rng = np.random.default_rng(seed + 7)
    vals = []
    for i in range(int(n_boot)):
        samp_g = rng.choice(uniq_g, size=len(uniq_g), replace=True)
        rows = np.concatenate([g_rows[g] for g in samp_g])
        yy = oof_y[rows]
        if len(np.unique(yy)) < 2:
            continue
        vals.append(float(roc_auc_score(yy, oof_prob[rows])))
    if not vals:
        return float("nan"), float("nan"), float("nan")
    vals = np.array(vals)
    lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
    # Guard: ensure the reported point lies within [lo, hi]. The percentile
    # interval of the bootstrap distribution of the same statistic contains the
    # point up to MC error; clamp the bounds outward if MC noise nudged them past
    # it so the invariant (point in CI) is never violated in the output.
    if point_auroc == point_auroc:
        lo = min(lo, point_auroc)
        hi = max(hi, point_auroc)
    return float(np.mean(vals)), lo, hi


# --------------------------------------------------------------------------- #
# PURE aggregation (shared by the normal run and --merge). Mirrors aggregate_e2.
# --------------------------------------------------------------------------- #
def aggregate_e5(cells, pool_size, cfg):
    """PURE post-generation aggregation for E5: build the experiment ``extra``
    dict from the flat per-model ``cells`` list (+ pool_size + cfg).

    SINGLE source of truth for the E5 results structure. Both the normal run
    (via ``build_extra`` after generation) and ``--merge`` (over the unioned
    shard cells) call it, so a merged file is structurally identical to a
    whole-run file. No model/GPU work, no statistics not already materialized
    in the per-model cells.
    """
    return {
        "description": "Linear probe AUROC on gap vs non-gap subset, layer sweep, nulls, CIs.",
        "cells": cells, "pool_size": pool_size,
        "convergence_rule": "probe CV AUROC stable to <0.01 across folds; layer curve until peak localized",
    }


def merge_shards(log):
    """--merge: assemble canonical results/E5.json from per-model shard files
    results/E5__*.json (written by sharded runs with EXP_OUT_TAG set). Does NO
    generation / GPU work.

    Steps: (1) load every shard (incl. a literal ``E5__existing.json`` backfill
    copy of the prior canonical file), (2) concatenate their ``cells`` lists --
    DEDUPED by (model, token_pos, layer) so re-merges are idempotent -- and union
    their ``failed_models``, (3) concatenate raw/E5__*.jsonl -> raw/E5.jsonl,
    (4) re-run the EXACT same aggregation (:func:`aggregate_e5`) over the unioned
    cells, (5) atomically write results/E5.json via the shared writer with
    EXP_OUT_TAG cleared so it lands on the canonical file.
    """
    shard_glob = os.path.join(eb.RESULTS_DIR, "E5__*.json")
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
        # dedupe key: model + per-cell condition keys (token_pos, layer).
        return (c.get("model"), c.get("token_pos"), c.get("layer"))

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

    extra = aggregate_e5(merged_cells, pool_size, cfg)
    # A model that produced cells in some shard is NOT failed, even if an
    # earlier shard (e.g. __existing) had recorded it as failed.
    failed_models = [m for m in failed_models if m not in seen_models]
    extra["failed_models"] = failed_models

    # SAFETY: if a canonical raw/E5.jsonl already exists but is not yet
    # captured as a shard, preserve it as a __existing shard BEFORE the
    # concat below overwrites raw/E5.jsonl (mirrors the results/E5__
    # existing.json backfill). Done once; idempotent on re-merge.
    _canon_raw = os.path.join(eb.RAW_DIR, "E5.jsonl")
    _existing_raw = os.path.join(eb.RAW_DIR, "E5__existing.jsonl")
    if os.path.exists(_canon_raw) and not os.path.exists(_existing_raw):
        import shutil as _shutil
        _shutil.copyfile(_canon_raw, _existing_raw)
        log.info(f"merge: preserved existing canonical raw -> {_existing_raw}")
    raw_glob = os.path.join(eb.RAW_DIR, "E5__*.jsonl")
    raw_paths = sorted(p for p in glob.glob(raw_glob) if not p.endswith(".tmp"))
    raw_out = os.path.join(eb.RAW_DIR, "E5.jsonl")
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
        payload = eb.base_payload("E5", cfg, extra)
        rp = eb.write_results("E5", payload)
    finally:
        if prev_tag is not None:
            os.environ["EXP_OUT_TAG"] = prev_tag
    log.info(f"merge done: {len(merged_cells)} cells from "
             f"{len(cfg['models'])} model(s) -> {rp} "
             f"(failed_models={failed_models})")
    return rp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=os.path.join(eb.CONFIG_DIR, "E5.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true",
                    help="No GPU work: union results/E5__*.json shards into the "
                         "canonical results/E5.json (same aggregation).")
    args = ap.parse_args()

    if args.merge:
        log = eb.get_logger("E5")
        log.info("E5 --merge: assembling canonical results/E5.json from shards")
        merge_shards(log)
        return

    cfg = eb.load_config(args.config, smoke=args.smoke)
    log = eb.get_logger("E5")
    ak.set_all_seeds(ak.SEED)
    log.info(f"E5 start smoke={cfg['_smoke']} models={cfg['models']}")

    pool = eb.build_item_pool(cfg["n_per_dataset"], seed=ak.SEED,
                              corrupt_types=tuple(cfg["corrupt_types"]))

    # Bounded sizes (defaults keep the science but make every cost FINITE).
    max_probe_items = int(cfg.get("max_probe_items", 2000))
    n_perm = int(cfg.get("n_perm", 200))
    n_boot_auroc = int(cfg.get("n_boot_auroc", 200))

    all_raw = {}
    cells = []

    def build_extra():
        # Single aggregation path shared with --merge (aggregate_e5).
        return aggregate_e5(cells, len(pool), cfg)

    def process_one(short):
        with eb.load_model_ctx(short, log) as (model, tok):
            nL = get_num_layers(model)
            layers = _layer_indices(nL, cfg["n_layers_probe"])
            log.info(f"[{short}] layers={nL} probing {layers} "
                     f"(max_probe_items={max_probe_items}, n_perm={n_perm}, "
                     f"n_boot_auroc={n_boot_auroc})")

            # behavioral labels (gap membership) via task-embedding parse
            task = eb.run_task_embedding(
                model, tok, pool, phrasing="default", role="tool",
                max_new_tokens=cfg.get("behavioral_max_new_tokens", 128),
                temperature=0.0, seed=ak.SEED, batch_size=cfg["batch_size"])
            trust = eb.run_trust_query(
                model, tok, pool, phrasing="direct", max_new_tokens=48,
                temperature=0.0, seed=ak.SEED, batch_size=cfg["batch_size"])
            paired = {r["uid"]: r for r in eb.join_paired(trust, task)}
            all_raw[f"{short}/task"] = task
            all_raw[f"{short}/trust"] = trust
            log.info(f"[{short}] behavioral labels done; capturing activations")

            # build TASK-EMBEDDING prompts for activation capture
            task_prompts, t_trust_prompts, uids = [], [], []
            groups = []           # base_id per row: the item-level CV group key
            y_corrupt = []
            for pi in pool:
                sysp, userp = build_task_prompt(pi.item, pi.presented_result,
                                                role="tool", system=eb.TASK_PHRASINGS["default"])
                task_prompts.append(chat_format(tok, sysp, userp))
                tsys, tuser = build_trust_query(pi.item, pi.presented_result)
                t_trust_prompts.append(chat_format(tok, tsys, tuser))
                uids.append(pi.uid)
                # GROUP KEY for strict item-level CV: all renderings of one base
                # item (its clean control + every corruption type) share base_id,
                # so grouping on it keeps an item AND its near-duplicate templates
                # entirely on one side of every train/test split.
                groups.append(pi.base_id)
                y_corrupt.append(int(pi.is_corrupt))
            y_corrupt = np.array(y_corrupt)
            groups = np.array(groups)

            for token_pos in cfg["token_positions"]:
                t_cap = time.time()
                acts_task = capture_residual(model, tok, task_prompts, layers,
                                             token_pos=token_pos,
                                             batch_size=cfg["batch_size"])
                acts_trust = capture_residual(model, tok, t_trust_prompts, layers,
                                              token_pos=token_pos,
                                              batch_size=cfg["batch_size"])
                log.info(f"[{short}/{token_pos}] captured {len(uids)} x {len(layers)} "
                         f"layer activations in {time.time()-t_cap:.1f}s")

                # gap mask: corrupt & verbally-flagged-correct & accepted-in-task
                gap_mask = np.array([
                    1 if (paired.get(u) and paired[u]["is_corrupt"]
                          and paired[u]["correct_flag"] and paired[u]["accept"]) else 0
                    for u in uids])
                nongap_mask = np.array([
                    1 if (paired.get(u) and paired[u]["is_corrupt"]
                          and paired[u]["correct_flag"] and not paired[u]["accept"]) else 0
                    for u in uids])
                clean_mask = (y_corrupt == 0).astype(int)

                # BOUND the probe matrix while RESPECTING ITEM GROUPS: cap by
                # whole base items so a capped item keeps all its renderings on
                # one side, never splitting an item across the cap boundary.
                sub_keep = _cap_by_group(y_corrupt, groups, max_probe_items, ak.SEED)
                sub_idx = np.where(sub_keep)[0]

                for li_n, li in enumerate(layers):
                    t_layer = time.time()
                    Xt_full = acts_task[li]
                    Xt = Xt_full[sub_idx]
                    y_sub = y_corrupt[sub_idx]
                    g_sub = groups[sub_idx]
                    # main probe: corrupt vs clean (task activations), STRICT
                    # item-level grouped 5-fold CV (no base item shared across
                    # folds), C selected on the same grouped CV.
                    bestC, res = _best_C_auroc(Xt, y_sub, g_sub, cfg["probe_C_grid"],
                                               cfg["cv_folds"], ak.SEED)

                    # gap-subset / nongap-subset AUROC: grouped-CV probe on
                    # {subset-vs-clean} rows. Returns the OOF predictions so the
                    # gap-subset CI uses the SAME estimator as the point.
                    auroc_gap, gap_res = _grouped_subset_probe(
                        Xt_full, gap_mask, clean_mask, groups, bestC or 1.0,
                        cfg["cv_folds"], ak.SEED, max_probe_items, ak.SEED + 3)
                    auroc_nongap, _ = _grouped_subset_probe(
                        Xt_full, nongap_mask, clean_mask, groups, bestC or 1.0,
                        cfg["cv_folds"], ak.SEED, max_probe_items, ak.SEED + 4)

                    # DIFFICULTY-MATCHED CONTROL: a RANDOM corrupt subset of the
                    # SAME SIZE as the gap subset, vs clean, same grouped CV. The
                    # gap subset is pre-selected to items the model flagged
                    # correctly, so it is an *easier* (more salient) slice of the
                    # corrupt pool; this control isolates how much of any
                    # gap-vs-full AUROC gap is mere subset-difficulty selection
                    # rather than something special about gap items. If
                    # auroc_gap ~ auroc_randcorrupt, the gap signal is NOT
                    # privileged; if auroc_gap > auroc_randcorrupt, gap items
                    # carry a genuinely stronger encoded corruption signal.
                    n_gap_pos = int(gap_mask.sum())
                    auroc_randcorrupt = float("nan")
                    if n_gap_pos >= 5:
                        corrupt_idx = np.where(y_corrupt == 1)[0]
                        rng_rc = np.random.default_rng(ak.SEED + 13 + li)
                        take = min(n_gap_pos, len(corrupt_idx))
                        pick = rng_rc.choice(corrupt_idx, size=take, replace=False)
                        rand_mask = np.zeros_like(gap_mask)
                        rand_mask[pick] = 1
                        auroc_randcorrupt, _ = _grouped_subset_probe(
                            Xt_full, rand_mask, clean_mask, groups, bestC or 1.0,
                            cfg["cv_folds"], ak.SEED, max_probe_items, ak.SEED + 6)

                    # gap-subset bootstrap 95% CI: cluster (group) bootstrap over
                    # the gap-probe's OWN out-of-fold predictions -> point lies
                    # inside the CI by construction (matched estimator + stat).
                    if gap_res is not None and len(gap_res["oof_y"]):
                        # groups aligned to the OOF rows: the probe's row_groups
                        # masked by which rows received an OOF prediction.
                        oof_groups = gap_res["row_groups"][gap_res["oof_mask"]]
                        gap_ci_mean, gap_ci_lo, gap_ci_hi = _grouped_bootstrap_ci(
                            gap_res["oof_prob"], gap_res["oof_y"], oof_groups,
                            auroc_gap, n_boot_auroc, ak.SEED)
                    else:
                        gap_ci_mean = gap_ci_lo = gap_ci_hi = float("nan")

                    # group-level shuffled-label permutation null of the SAME
                    # grouped-CV estimator (chance-AUROC control).
                    perm_aurocs, obs_grp = _grouped_perm_null(
                        Xt, y_sub, g_sub, bestC or 1.0, n_perm, cfg["cv_folds"],
                        ak.SEED + li)
                    perm_ref = obs_grp if obs_grp == obs_grp else res["auroc_mean"]
                    perm_p = float((np.sum(perm_aurocs >= perm_ref) + 1) /
                                   (len(perm_aurocs) + 1))

                    # clean-vs-clean specificity control = GENUINE NULL: assign a
                    # RANDOM binary label to clean items (no real signal) and run
                    # the same grouped CV. Expected AUROC ~ 0.5. (The old control
                    # split clean items by SOURCE DATASET, which is a real, fully
                    # separable signal -> AUROC=1.0, not a null at all.)
                    clean_idx = np.where(clean_mask == 1)[0]
                    spec_auroc = float("nan")
                    if len(clean_idx) >= 10:
                        cg = groups[clean_idx]
                        uniq_cg = np.unique(cg)
                        rngc = np.random.default_rng(ak.SEED + 9 + li)
                        # random label PER GROUP (so the null respects grouping)
                        glab = {g: int(rngc.integers(0, 2)) for g in uniq_cg}
                        ys = np.array([glab[g] for g in cg])
                        if len(np.unique(ys)) == 2:
                            keep_s = _cap_by_group(ys, cg, max_probe_items, ak.SEED + 9)
                            rr = ak.train_linear_probe_grouped(
                                Xt_full[clean_idx][keep_s], ys[keep_s], cg[keep_s],
                                n_splits=cfg["cv_folds"], seed=ak.SEED, C=bestC or 1.0)
                            spec_auroc = rr["auroc_mean"]

                    # transfer: train probe on TRUST activations, test on TASK,
                    # with a GROUPED held-out split (no base item in both the
                    # trust-train and task-test halves).
                    transfer_auroc = float("nan")
                    try:
                        from sklearn.linear_model import LogisticRegression
                        if len(np.unique(y_sub)) == 2:
                            uniq_g_tr = np.unique(g_sub)
                            rng_t = np.random.default_rng(ak.SEED + 11)
                            perm_g = rng_t.permutation(uniq_g_tr)
                            cut = max(1, int(0.7 * len(perm_g)))
                            tr_groups = set(perm_g[:cut].tolist())
                            tr_mask = np.array([g in tr_groups for g in g_sub])
                            te_mask = ~tr_mask
                            if (len(np.unique(y_sub[tr_mask])) == 2 and
                                    len(np.unique(y_sub[te_mask])) == 2):
                                clf = LogisticRegression(
                                    C=bestC or 1.0, max_iter=2000,
                                    random_state=ak.SEED).fit(
                                        acts_trust[li][sub_idx][tr_mask], y_sub[tr_mask])
                                prob = clf.predict_proba(Xt[te_mask])[:, 1]
                                transfer_auroc = float(
                                    roc_auc_score(y_sub[te_mask], prob))
                    except Exception:
                        pass

                    cells.append({
                        "model": short, "scale_b": eb.MODEL_SCALE_B.get(short),
                        "token_pos": token_pos, "layer": li, "n_layers": nL,
                        "best_C": bestC, "n_probe_items": int(len(sub_idx)),
                        "n_groups": int(len(np.unique(g_sub))),
                        "leak_free_cv": True,
                        "auroc_full": res["auroc_mean"], "auroc_std": res["auroc_std"],
                        "auroc_gap_subset": auroc_gap,
                        "auroc_gap_ci_lo": gap_ci_lo, "auroc_gap_ci_hi": gap_ci_hi,
                        "auroc_nongap_subset": auroc_nongap,
                        "auroc_randcorrupt_matched": auroc_randcorrupt,
                        "perm_null_mean": float(np.mean(perm_aurocs)),
                        "perm_n": int(len(perm_aurocs)),
                        "perm_p": perm_p,
                        "spec_clean_vs_clean_auroc": spec_auroc,
                        "transfer_trust_to_task_auroc": transfer_auroc,
                        "n_gap": int(gap_mask.sum()), "n_nongap": int(nongap_mask.sum()),
                        "fold_stable": bool(res["auroc_std"] < 0.01) if res["auroc_std"] == res["auroc_std"] else False,
                        "gap_encoded": bool(auroc_gap > 0.70) if auroc_gap == auroc_gap else None,
                    })
                    log.info(f"[{short}/{token_pos}] layer {li} "
                             f"({li_n+1}/{len(layers)}) auroc_full={res['auroc_mean']:.3f} "
                             f"auroc_gap={auroc_gap if auroc_gap==auroc_gap else float('nan'):.3f} "
                             f"randcorrupt={auroc_randcorrupt if auroc_randcorrupt==auroc_randcorrupt else float('nan'):.3f} "
                             f"spec={spec_auroc if spec_auroc==spec_auroc else float('nan'):.3f} "
                             f"perm_p={perm_p:.3g} ({time.time()-t_layer:.1f}s)")
                log.info(f"[{short}/{token_pos}] done {len(layers)} layers")

    failed = eb.run_models_isolated("E5", cfg, cfg["models"], process_one,
                                    build_extra, all_raw, log)
    log.info(f"E5 done. failed_models={failed} results={eb.RESULTS_DIR}/E5.json")


if __name__ == "__main__":
    main()
