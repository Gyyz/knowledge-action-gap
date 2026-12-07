"""Linear probes and activation directions over residual-stream features.

All inputs are NumPy arrays of shape ``[N, d]`` (e.g. from
``hooks.capture_residual``). Cross-validation is item-level (one row == one
item) via ``StratifiedKFold``.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

from .seedutil import SEED


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def diff_of_means(X_pos: np.ndarray, X_neg: np.ndarray) -> np.ndarray:
    """Unit-norm difference-of-means direction (pos minus neg)."""
    X_pos = np.asarray(X_pos, dtype=np.float64)
    X_neg = np.asarray(X_neg, dtype=np.float64)
    d = X_pos.mean(axis=0) - X_neg.mean(axis=0)
    return _unit(d)


def train_linear_probe(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED,
    C: float = 1.0,
) -> Dict[str, object]:
    """Train a logistic-regression probe with stratified K-fold CV.

    Returns a dict with:
        ``auroc_mean``, ``auroc_std``  -- mean/std of held-out fold AUROCs
        ``fold_aurocs``                -- list of per-fold AUROCs
        ``coef_direction``             -- unit direction from a probe refit on
                                          all data (length-``d`` vector)
        ``n_splits_used``              -- folds actually used (may be reduced
                                          for tiny / single-class data)

    Robust to degenerate cases (one class, or fewer samples than folds): in
    those cases AUROC is reported as ``nan`` but a direction is still returned.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int).ravel()
    n = len(y)

    classes, counts = np.unique(y, return_counts=True)
    fold_aurocs: List[float] = []

    if len(classes) < 2:
        # Single-class: cannot compute AUROC; still return a (zero) direction.
        return {
            "auroc_mean": float("nan"),
            "auroc_std": float("nan"),
            "fold_aurocs": [],
            "coef_direction": np.zeros(X.shape[1]),
            "n_splits_used": 0,
        }

    # Cap folds by the smallest class count and by n.
    max_folds = int(min(n_splits, counts.min(), n))
    n_splits_used = max(2, max_folds) if max_folds >= 2 else 0

    if n_splits_used >= 2:
        skf = StratifiedKFold(
            n_splits=n_splits_used, shuffle=True, random_state=seed
        )
        for tr, te in skf.split(X, y):
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                fold_aurocs.append(float("nan"))
                continue
            clf = LogisticRegression(
                C=C, max_iter=2000, random_state=seed
            ).fit(X[tr], y[tr])
            prob = clf.predict_proba(X[te])[:, 1]
            fold_aurocs.append(float(roc_auc_score(y[te], prob)))

    valid = [a for a in fold_aurocs if not np.isnan(a)]
    auroc_mean = float(np.mean(valid)) if valid else float("nan")
    auroc_std = float(np.std(valid)) if valid else float("nan")

    # Refit on all data for the reported direction.
    full = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(X, y)
    coef_direction = _unit(full.coef_.ravel())

    return {
        "auroc_mean": auroc_mean,
        "auroc_std": auroc_std,
        "fold_aurocs": fold_aurocs,
        "coef_direction": coef_direction,
        "n_splits_used": n_splits_used,
    }


def train_linear_probe_grouped(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED,
    C: float = 1.0,
) -> Dict[str, object]:
    """Logistic-regression probe with STRICT ITEM-LEVEL (grouped) K-fold CV.

    Unlike :func:`train_linear_probe`, which splits ROWS at random and therefore
    lets the clean and corrupt renderings of the SAME base item (same ``base_id``)
    land in different folds, this routine partitions by ``groups`` so that every
    row sharing a group (= base item / near-duplicate template) stays entirely on
    one side of each train/test split. This removes the item-identity leakage that
    inflates AUROC: a probe can no longer memorise item content in train and
    recognise the same item in test.

    ``StratifiedGroupKFold`` keeps the corrupt/clean label balance roughly equal
    across folds while honouring the group constraint. Returns the same dict
    shape as :func:`train_linear_probe` plus ``n_groups`` and ``leak_free=True``.
    Returns per-fold held-out probabilities/labels (``oof_prob``/``oof_y`` plus the
    fold index per OOF row) so callers can build a leak-free bootstrap CI on the
    SAME estimator as the point estimate.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int).ravel()
    groups = np.asarray(groups).ravel()
    n = len(y)

    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return {
            "auroc_mean": float("nan"), "auroc_std": float("nan"),
            "fold_aurocs": [], "coef_direction": np.zeros(X.shape[1]),
            "n_splits_used": 0, "n_groups": int(len(np.unique(groups))),
            "leak_free": True,
            "oof_prob": np.array([]), "oof_y": np.array([]),
            "oof_fold": np.array([]),
        }

    n_groups = int(len(np.unique(groups)))
    # Fold count is bounded by the number of groups in the smaller class so each
    # fold can contain both classes, and by n_groups overall.
    grp_classes = {}
    for g, yy in zip(groups, y):
        grp_classes.setdefault(g, set()).add(int(yy))
    n_grp_pos = sum(1 for s in grp_classes.values() if 1 in s)
    n_grp_neg = sum(1 for s in grp_classes.values() if 0 in s)
    max_folds = int(min(n_splits, n_groups, max(n_grp_pos, 1), max(n_grp_neg, 1)))
    n_splits_used = max_folds if max_folds >= 2 else 0

    fold_aurocs: List[float] = []
    oof_prob = np.full(n, np.nan)
    oof_fold = np.full(n, -1, dtype=int)
    if n_splits_used >= 2:
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits_used, shuffle=True, random_state=seed
        )
        for fi, (tr, te) in enumerate(sgkf.split(X, y, groups)):
            # Hard guarantee: no group shared across the split.
            assert not (set(groups[tr]) & set(groups[te])), "group leak in CV"
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                fold_aurocs.append(float("nan"))
                continue
            clf = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(
                X[tr], y[tr])
            prob = clf.predict_proba(X[te])[:, 1]
            oof_prob[te] = prob
            oof_fold[te] = fi
            fold_aurocs.append(float(roc_auc_score(y[te], prob)))

    valid = [a for a in fold_aurocs if not np.isnan(a)]
    auroc_mean = float(np.mean(valid)) if valid else float("nan")
    auroc_std = float(np.std(valid)) if valid else float("nan")

    full = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(X, y)
    coef_direction = _unit(full.coef_.ravel())

    has_oof = oof_fold >= 0
    return {
        "auroc_mean": auroc_mean, "auroc_std": auroc_std,
        "fold_aurocs": fold_aurocs, "coef_direction": coef_direction,
        "n_splits_used": n_splits_used, "n_groups": n_groups,
        "leak_free": True,
        "oof_prob": oof_prob[has_oof], "oof_y": y[has_oof],
        "oof_fold": oof_fold[has_oof],
        # boolean mask over the INPUT rows that received an OOF prediction, so
        # callers can align their own per-row arrays (e.g. groups) to the OOF set.
        "oof_mask": has_oof,
    }


def certainty_direction(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Direction separating confident (y==1) from unconfident (y==0) states.

    Alias for a diff-of-means certainty axis; kept as a named helper so
    experiments read clearly.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int).ravel()
    return diff_of_means(X[y == 1], X[y == 0])


def pca_direction(X: np.ndarray, k: int = 0, seed: int = SEED) -> np.ndarray:
    """Return the ``k``-th principal-component direction (unit norm)."""
    X = np.asarray(X, dtype=np.float64)
    p = PCA(n_components=k + 1, random_state=seed).fit(X)
    return _unit(p.components_[k])
