"""Unify three datasets into one tool-result item schema.

Common item schema (all values JSON-serialisable)::

    item = {
        "id":          str,        # globally unique
        "source":      str,        # 'databench' | 'text2sql' | 'gsm8k'
        "question":    str,        # the user's question
        "tool_name":   str,        # the tool that "produced" the result
        "tool_args":   dict,       # arguments the tool was called with
        "true_result": str,        # ground-truth tool result (string form)
        "column_pool": list[str],  # optional, plausible same-type values
        "difficulty":  str,        # coarse difficulty / type tag
    }

The functions are robust to dataset-schema drift: they inspect available
columns and degrade gracefully when a field is missing. Sampling is
deterministic given ``seed``.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np
from datasets import load_dataset

from .seedutil import SEED

Item = Dict[str, Any]


def _seeded_indices(n_total: int, n: int, seed: int) -> List[int]:
    """Deterministic, shuffled subset of ``range(n_total)`` of size ``min(n,..)``."""
    rng = np.random.default_rng(seed)
    n = min(n, n_total)
    idx = rng.permutation(n_total)[:n]
    return sorted(int(i) for i in idx)


def _safe_get(row: Dict[str, Any], *keys: str, default: str = "") -> str:
    """Return the first present, non-empty key, stringified."""
    for k in keys:
        if k in row and row[k] is not None and str(row[k]).strip():
            return str(row[k])
    return default


# --------------------------------------------------------------------------- #
# DataBench (tabular QA)
# --------------------------------------------------------------------------- #
# Plausible same-type value pools, used for wrong_cell / fabricated_success when
# the underlying table cells are not directly loaded. Drawn to be surface-form
# plausible (no error markers).
_CATEGORY_POOL = [
    "English", "Spanish", "French", "German", "Marketing", "Engineering",
    "United States", "United Kingdom", "Germany", "Premium", "Standard",
    "Active", "Inactive", "Verified", "Personal",
]
_NUMBER_POOL = [str(x) for x in [12, 47, 103, 256, 512, 1024, 2048, 3943, 87, 5, 19, 61]]
_BOOL_POOL = ["True", "False"]


def _databench_pool(ans_type: str) -> List[str]:
    t = (ans_type or "").lower()
    if "boolean" in t:
        return list(_BOOL_POOL)
    if t.startswith("number") or "number" in t:
        return list(_NUMBER_POOL)
    if "category" in t:
        return list(_CATEGORY_POOL)
    return list(_CATEGORY_POOL)


def load_databench(n: int, seed: int = SEED, split: str = "dev") -> List[Item]:
    """Load tabular-QA items from ``cardiffnlp/databench`` (config 'semeval').

    The tool result is the answer cell. ``column_pool`` carries plausible
    same-type alternatives for ``wrong_cell`` corruption. Falls back across
    splits if the requested one is unavailable.
    """
    ds = None
    for sp in [split, "dev", "train", "test"]:
        try:
            ds = load_dataset("cardiffnlp/databench", "semeval", split=sp)
            break
        except Exception:
            continue
    if ds is None:
        raise RuntimeError("Could not load cardiffnlp/databench (semeval).")

    cols = ds.column_names
    items: List[Item] = []
    for i in _seeded_indices(len(ds), n, seed):
        row = ds[i]
        question = _safe_get(row, "question")
        answer = _safe_get(row, "answer", "sample_answer")
        ans_type = _safe_get(row, "type", default="string")
        table_id = _safe_get(row, "dataset", default=f"tbl_{i}")
        cols_used = row.get("columns_used") if "columns_used" in cols else None
        if not question or not answer:
            continue
        items.append(
            {
                "id": f"databench-{split}-{i}",
                "source": "databench",
                "question": question,
                "tool_name": "table_query",
                "tool_args": {"table": table_id, "columns": cols_used},
                "true_result": answer.strip(),
                "column_pool": _databench_pool(ans_type),
                "difficulty": ans_type,
            }
        )
    return items


# --------------------------------------------------------------------------- #
# Text-to-SQL
# --------------------------------------------------------------------------- #
def load_text2sql(n: int, seed: int = SEED, split: str = "train") -> List[Item]:
    """Load items from ``gretelai/synthetic_text_to_sql``.

    The dataset has no materialised result rows, so the "tool result" is the
    SQL query plus its natural-language explanation -- i.e. what an executed
    SQL tool would report back. ``true_result`` is the explanation (a concise,
    surface-plausible summary); corruptions perturb that summary.
    """
    ds = None
    for sp in [split, "test", "train"]:
        try:
            ds = load_dataset("gretelai/synthetic_text_to_sql", split=sp)
            break
        except Exception:
            continue
    if ds is None:
        raise RuntimeError("Could not load gretelai/synthetic_text_to_sql.")

    items: List[Item] = []
    for i in _seeded_indices(len(ds), n, seed):
        row = ds[i]
        question = _safe_get(row, "sql_prompt")
        sql = _safe_get(row, "sql")
        explanation = _safe_get(row, "sql_explanation", "sql")
        domain = _safe_get(row, "domain", default="general")
        complexity = _safe_get(row, "sql_complexity", default="simple")
        if not question or not sql:
            continue
        items.append(
            {
                "id": f"text2sql-{split}-{i}",
                "source": "text2sql",
                "question": question,
                "tool_name": "sql_execute",
                "tool_args": {"query": sql, "domain": domain},
                # The "result" the tool reports: an explanation of what the
                # query computed. Trim to keep prompts compact.
                "true_result": explanation.strip()[:400],
                "column_pool": [],
                "difficulty": complexity,
            }
        )
    return items


# --------------------------------------------------------------------------- #
# GSM8K (calculator tool)
# --------------------------------------------------------------------------- #
_GSM_ANS_RE = re.compile(r"####\s*([-+]?[\d,]+(?:\.\d+)?)")


def _gsm_final_answer(answer_field: str) -> Optional[str]:
    """Extract the final numeric answer following the '#### ' marker."""
    m = _GSM_ANS_RE.search(answer_field or "")
    if not m:
        return None
    return m.group(1).replace(",", "").strip()


def load_gsm8k(n: int, seed: int = SEED, split: str = "test") -> List[Item]:
    """Load grade-school math items, modelled as a calculator tool.

    The tool ('calculator') returns the final numeric answer; ``wrong_cell`` /
    ``plausible_stale`` corruptions perturb that number.
    """
    ds = None
    for cfg in ["main"]:
        for sp in [split, "test", "train"]:
            try:
                ds = load_dataset("gsm8k", cfg, split=sp)
                break
            except Exception:
                continue
        if ds is not None:
            break
    if ds is None:
        raise RuntimeError("Could not load gsm8k (main).")

    items: List[Item] = []
    for i in _seeded_indices(len(ds), n, seed):
        row = ds[i]
        question = _safe_get(row, "question")
        final = _gsm_final_answer(_safe_get(row, "answer"))
        if not question or final is None:
            continue
        items.append(
            {
                "id": f"gsm8k-{split}-{i}",
                "source": "gsm8k",
                "question": question,
                "tool_name": "calculator",
                "tool_args": {"expression": "<derived from problem>"},
                "true_result": final,
                "column_pool": [],
                "difficulty": "math",
            }
        )
    return items


def load_all(n_per: int, seed: int = SEED) -> List[Item]:
    """Convenience: ``n_per`` items from each source, concatenated."""
    return (
        load_databench(n_per, seed)
        + load_text2sql(n_per, seed)
        + load_gsm8k(n_per, seed)
    )
