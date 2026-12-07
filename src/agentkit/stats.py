"""Statistical tests for paired acceptance / trust experiments.

All functions are self-contained (scipy/statsmodels used where it sharpens the
implementation). Conventions: p-values are floats in [0, 1]; arrays are 1-D
NumPy-compatible sequences.
"""
from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- #
# McNemar (paired binary)
# --------------------------------------------------------------------------- #
def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact (binomial) McNemar p-value for discordant counts b, c.

    ``b`` and ``c`` are the off-diagonal counts of the 2x2 paired table
    (b = #(cond1 success, cond2 fail), c = #(cond1 fail, cond2 success)).
    Uses the exact binomial test with p=0.5 on ``min(b,c)`` of ``b+c`` trials.
    """
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial.
    res = stats.binomtest(k, n, 0.5, alternative="two-sided")
    return float(res.pvalue)


def mcnemar_from_paired(y1: Sequence[int], y2: Sequence[int]) -> Tuple[int, int, float]:
    """McNemar from two paired binary vectors.

    Returns ``(b, c, p)`` where ``b`` = #(y1=1 & y2=0), ``c`` = #(y1=0 & y2=1)
    and ``p`` is the two-sided exact p-value.
    """
    y1 = np.asarray(y1).astype(int).ravel()
    y2 = np.asarray(y2).astype(int).ravel()
    if y1.shape != y2.shape:
        raise ValueError("y1 and y2 must have the same shape")
    b = int(np.sum((y1 == 1) & (y2 == 0)))
    c = int(np.sum((y1 == 0) & (y2 == 1)))
    return b, c, mcnemar_exact(b, c)


# --------------------------------------------------------------------------- #
# Jonckheere-Terpstra (ordered alternatives)
# --------------------------------------------------------------------------- #
def jonckheere_terpstra(
    groups: Sequence[Sequence[float]],
) -> Tuple[float, float, float]:
    """Jonckheere-Terpstra trend test for ordered groups.

    Tests H0: all group distributions equal vs H1: a monotone (increasing)
    trend across groups in the given order. Implemented as the sum, over all
    ordered group pairs (i < j), of the Mann-Whitney U count of
    ``x_i < x_j`` (with ties counted as 0.5), then a normal approximation with
    tie correction.

    Parameters
    ----------
    groups:
        Ordered list of samples (each a 1-D sequence). Order encodes the
        hypothesised increasing trend.

    Returns
    -------
    ``(JT_stat, z, p_one_sided)`` -- the JT statistic, its standardised z
    (mean/variance under H0), and the one-sided p-value for an increasing
    trend.
    """
    groups = [np.asarray(g, dtype=float).ravel() for g in groups]
    k = len(groups)
    if k < 2:
        raise ValueError("Need at least 2 groups for Jonckheere-Terpstra.")
    ns = np.array([len(g) for g in groups], dtype=float)
    N = float(ns.sum())

    # JT statistic: sum over i<j of U_ij where U_ij counts pairs (a in i,
    # b in j) with a < b, ties contributing 0.5.
    JT = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            gi, gj = groups[i], groups[j]
            # Vectorised pairwise comparison.
            diff = gj[None, :] - gi[:, None]  # >0 -> gi<gj
            JT += np.sum(diff > 0) + 0.5 * np.sum(diff == 0)

    mean_JT = (N**2 - np.sum(ns**2)) / 4.0

    # Variance with tie correction across the pooled sample.
    pooled = np.concatenate(groups) if N > 0 else np.array([])
    _, tie_counts = np.unique(pooled, return_counts=True)
    sum_t = np.sum(tie_counts * (tie_counts - 1.0) * (2.0 * tie_counts + 5.0))
    sum_n = np.sum(ns * (ns - 1.0) * (2.0 * ns + 5.0))

    var_JT = (
        (N * (N - 1.0) * (2.0 * N + 5.0))
        - sum_n
        - sum_t
    ) / 72.0
    # Add the tie cross terms (Lehmann form) for full tie correction.
    if N > 2:
        term2 = (
            np.sum(ns * (ns - 1.0) * (ns - 2.0))
            * np.sum(tie_counts * (tie_counts - 1.0) * (tie_counts - 2.0))
        ) / (36.0 * N * (N - 1.0) * (N - 2.0))
        term3 = (
            np.sum(ns * (ns - 1.0))
            * np.sum(tie_counts * (tie_counts - 1.0))
        ) / (8.0 * N * (N - 1.0))
        var_JT = var_JT + term2 + term3

    if var_JT <= 0:
        z = 0.0
        p = 1.0
    else:
        z = (JT - mean_JT) / np.sqrt(var_JT)
        # One-sided (increasing trend) upper-tail p-value.
        p = float(stats.norm.sf(z))

    return float(JT), float(z), float(p)


# --------------------------------------------------------------------------- #
# Bootstrap CI
# --------------------------------------------------------------------------- #
def bootstrap_ci(
    data,
    statfn: Callable,
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
    paired: bool = False,
) -> Tuple[float, float, float]:
    """Percentile bootstrap CI for an arbitrary statistic.

    Parameters
    ----------
    data:
        Either a single 1-D array (``statfn(sample)``), or, when ``paired`` or
        a tuple/list of two arrays is passed, two paired arrays resampled with
        a shared index (``statfn(sample_a, sample_b)`` -- useful for paired
        deltas, e.g. ``lambda a, b: a.mean() - b.mean()``).

    Returns
    -------
    ``(point_estimate, lo, hi)`` at confidence ``1 - alpha``.
    """
    rng = np.random.default_rng(seed)

    two_arrays = paired or (
        isinstance(data, (tuple, list))
        and len(data) == 2
        and np.ndim(data[0]) >= 1
        and not np.isscalar(data[0])
    )

    if two_arrays:
        a = np.asarray(data[0])
        b = np.asarray(data[1])
        if a.shape[0] != b.shape[0]:
            raise ValueError("paired bootstrap requires equal-length arrays")
        n = a.shape[0]
        point = float(statfn(a, b))
        boots = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boots[i] = statfn(a[idx], b[idx])
    else:
        arr = np.asarray(data)
        n = arr.shape[0]
        point = float(statfn(arr))
        boots = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boots[i] = statfn(arr[idx])

    lo = float(np.percentile(boots, 100 * (alpha / 2)))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return point, lo, hi


# --------------------------------------------------------------------------- #
# Multiple-comparison correction
# --------------------------------------------------------------------------- #
def holm_bonferroni(
    pvals: Sequence[float], alpha: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """Holm-Bonferroni step-down correction.

    Returns ``(adjusted_pvals, reject)`` aligned to the input order.
    ``reject[i]`` is True if hypothesis ``i`` is rejected at level ``alpha``.
    """
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([]), np.array([], dtype=bool)

    order = np.argsort(p)
    adj_sorted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)  # enforce monotonicity
        adj_sorted[idx] = min(running, 1.0)

    reject = adj_sorted <= alpha
    return adj_sorted, reject


# --------------------------------------------------------------------------- #
# Wilson interval for an acceptance rate
# --------------------------------------------------------------------------- #
def acceptance_rate_ci(
    successes: int, n: int, alpha: float = 0.05
) -> Tuple[float, float, float]:
    """Wilson score interval for a binomial proportion.

    Returns ``(p_hat, lo, hi)``.
    """
    if n == 0:
        return 0.0, 0.0, 1.0
    z = float(stats.norm.ppf(1 - alpha / 2))
    phat = successes / n
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))) / denom
    return float(phat), float(max(0.0, center - half)), float(min(1.0, center + half))
