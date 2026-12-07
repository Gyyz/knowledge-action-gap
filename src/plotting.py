"""Publication-figure helpers for Topic T10. Pure matplotlib; reads the
results/*.json written by the experiment scripts. No data is invented here --
every point comes from a results cell.
"""
from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 160,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def curve(ax, xs, ys, yerr=None, label=None, marker="o"):
    xs = list(xs)
    ys = list(ys)
    if yerr is not None:
        ax.errorbar(xs, ys, yerr=yerr, marker=marker, capsize=3, label=label)
    else:
        ax.plot(xs, ys, marker=marker, label=label)


def bar_table(ax, categories: Sequence[str], series: Dict[str, Sequence[float]]):
    import numpy as np
    n = len(categories)
    k = len(series)
    width = 0.8 / max(k, 1)
    x = np.arange(n)
    for i, (name, vals) in enumerate(series.items()):
        ax.bar(x + i * width, vals, width, label=name)
    ax.set_xticks(x + width * (k - 1) / 2)
    ax.set_xticklabels(categories, rotation=20, ha="right")
    ax.legend()
