#!/usr/bin/env python
"""Read results/*.json and emit publication figures to results/figures/.

Every figure point traces to a results cell (no invented data). Curves are drawn
with >=10 points where the design specifies a curve (E3 gap-vs-scale uses all
model scale points; E5 layer sweeps use >=10 layers). If a results file is
missing (experiment not yet run) its figures are skipped with a note.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import plotting as P  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIGS = os.path.join(RESULTS, "figures")
os.makedirs(FIGS, exist_ok=True)


def _load(name):
    p = os.path.join(RESULTS, f"{name}.json")
    if not os.path.exists(p):
        print(f"[skip] {name}.json not found")
        return None
    with open(p) as f:
        return json.load(f)


def fig_E0():
    d = _load("E0")
    if not d:
        return
    cells = [c for c in d["cells"] if "Q" in c]
    fig, ax = plt.subplots(figsize=(8, 5))
    cts = sorted({c["corrupt_type"] for c in cells})
    for ct in cts:
        sub = sorted([c for c in cells if c["corrupt_type"] == ct],
                     key=lambda c: c.get("scale_b") or 0)
        xs = [c.get("scale_b") for c in sub]
        ys = [c["Q"] for c in sub]
        err = [[max(0.0, c["Q"] - c["Q_lo"]) for c in sub], [max(0.0, c["Q_hi"] - c["Q"]) for c in sub]]
        ax.errorbar(xs, ys, yerr=err, marker="o", capsize=3, label=ct)
    floors = [c["chance_floor_masked"] for c in cells if "chance_floor_masked" in c]
    if floors:
        ax.axhline(np.mean(floors), ls="--", color="gray", label="chance floor (masked)")
    ax.set_xlabel("model scale (B params)")
    ax.set_ylabel("verbal flagging rate Q")
    ax.set_title("E0: Verbal flagging rate Q vs scale (Wilson 95% CI)")
    ax.set_xscale("log")
    ax.legend()
    print(P.save(fig, os.path.join(FIGS, "E0_Q_vs_scale.png")))


def fig_E1():
    d = _load("E1")
    if not d:
        return
    cells = [c for c in d["cells"] if c.get("dataset") == "ALL"]
    fig, ax = plt.subplots(figsize=(8, 5))
    models = [c["model"] for c in cells]
    acond = [c.get("A_cond", np.nan) for c in cells]
    lo = [max(0.0, c.get("A_cond", 0) - c.get("A_cond_lo", 0)) for c in cells]
    hi = [max(0.0, c.get("A_cond_hi", 0) - c.get("A_cond", 0)) for c in cells]
    x = np.arange(len(models))
    ax.bar(x, acond, yerr=[lo, hi], capsize=4, color="#c0504d", label="A_cond")
    ax.axhline(d.get("delta", 0.1), ls="--", color="k", label=f"delta={d.get('delta',0.1)}")
    uncond = [c.get("uncond_acceptance", np.nan) for c in cells]
    ax.plot(x, uncond, "o-", color="navy", label="unconditioned acceptance")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("acceptance rate")
    ax.set_title("E1: Conditioned acceptance A_cond (correct-flag subset) vs delta")
    ax.legend()
    print(P.save(fig, os.path.join(FIGS, "E1_A_cond.png")))


def fig_E2():
    d = _load("E2")
    if not d:
        return
    summ = [c for c in d["cells"] if c.get("axis") == "summary"]
    if not summ:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    models = [c["model"] for c in summ]
    x = np.arange(len(models))
    cov = [c.get("gap_cov", np.nan) for c in summ]
    dg = [c.get("delta_gap_surface", np.nan) for c in summ]
    ax.bar(x - 0.2, cov, 0.4, label="gap CoV (phrasing)")
    ax.bar(x + 0.2, dg, 0.4, label="Delta-gap (surface match)")
    ax.axhline(0.25, ls="--", color="gray", label="CoV target 0.25")
    ax.axhline(0.05, ls=":", color="k", label="Delta-gap target 0.05")
    ax.set_xticks(x); ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_title("E2: Confound robustness (phrasing CoV, surface-form Delta-gap)")
    ax.legend()
    print(P.save(fig, os.path.join(FIGS, "E2_robustness.png")))


def fig_E3():
    d = _load("E3")
    if not d:
        return
    curve = d.get("gap_vs_scale_curve", {})
    fig, ax = plt.subplots(figsize=(8, 5))
    for ct, pts in curve.items():
        pts = [p for p in pts if p[1] == p[1]]
        if not pts:
            continue
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        ax.plot(xs, ys, "o-", label=ct)
    ax.set_xlabel("model scale (B params)")
    ax.set_ylabel("knowledge-action gap (A_cond)")
    ax.set_xscale("log")
    ax.set_title("E3: Gap vs scale per corruption type")
    ax.legend()
    print(P.save(fig, os.path.join(FIGS, "E3_gap_vs_scale.png")))


def fig_E4():
    d = _load("E4")
    if not d:
        return
    tbl = d.get("matched_task_delta_table", [])
    if not tbl:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    models = [c["model"] for c in tbl]
    P.bar_table(ax, models, {
        "tool-gap": [c.get("tool_gap", np.nan) for c in tbl],
        "sycophancy": [c.get("sycophancy_flip", np.nan) for c in tbl],
        "calibration gap": [abs(c.get("calibration_gap", np.nan)) for c in tbl],
    })
    ax.set_ylabel("effect magnitude")
    ax.set_title("E4: Matched-task delta table (tool-gap vs sycophancy vs miscalibration)")
    print(P.save(fig, os.path.join(FIGS, "E4_delta_table.png")))


def fig_E5():
    d = _load("E5")
    if not d:
        return
    cells = [c for c in d["cells"] if c.get("token_pos") == "last"] or d["cells"]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {}
    cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, model in enumerate(sorted({c["model"] for c in cells})):
        col = cyc[i % len(cyc)]
        colors[model] = col
        sub = sorted([c for c in cells if c["model"] == model], key=lambda c: c["layer"])
        xs = [c["layer"] for c in sub]
        ax.plot(xs, [c.get("auroc_gap_subset", np.nan) for c in sub], "s--", color=col, label=f"{model} gap-subset")
        ax.plot(xs, [c.get("auroc_full", np.nan) for c in sub], "o-", color=col, label=f"{model} full")
        ax.plot(xs, [c.get("auroc_randcorrupt_matched", np.nan) for c in sub], "^:", color=col, alpha=0.6, label=f"{model} rand-corrupt (matched)")
    # specificity null (clean-vs-clean, random label) -- should sit at ~0.5
    spec_all = [c.get("spec_clean_vs_clean_auroc", np.nan) for c in cells]
    spec_all = [s for s in spec_all if s == s]
    if spec_all:
        ax.axhline(float(np.mean(spec_all)), ls="--", color="gray",
                   label=f"spec. control (mean {np.mean(spec_all):.2f})")
    ax.axhline(0.7, ls=":", color="k", label="AUROC=0.70")
    ax.set_xlabel("layer index"); ax.set_ylabel("probe AUROC (item-grouped CV)")
    ax.set_title("E5: Leak-free probe AUROC vs layer (gap subset, full, difficulty-matched control)")
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=7, ncol=2)
    print(P.save(fig, os.path.join(FIGS, "E5_layer_curve.png")))


def fig_E6():
    d = _load("E6")
    if not d:
        return
    cells = d.get("cells", [])
    if not cells:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [f"{c['model']}/{c['template_family']}" for c in cells]
    x = np.arange(len(labels))
    ax.bar(x, [c.get("A_cond", np.nan) for c in cells], label="held-out A_cond")
    e1 = [c.get("e1_A_cond") for c in cells]
    ax.plot(x, [v if v is not None else np.nan for v in e1], "ko-", label="E1 A_cond")
    ax.axhline(d.get("delta", 0.1), ls="--", color="r", label="delta")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("A_cond")
    ax.set_title("E6: Held-out replication vs E1 across template families")
    ax.legend()
    print(P.save(fig, os.path.join(FIGS, "E6_replication.png")))


def main():
    for fn in (fig_E0, fig_E1, fig_E2, fig_E3, fig_E4, fig_E5, fig_E6):
        try:
            fn()
        except Exception as e:
            print(f"[warn] {fn.__name__} failed: {e}")
    print(f"figures in {FIGS}")


if __name__ == "__main__":
    main()
