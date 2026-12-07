"""Corruption of ground-truth tool results.

The experiments measure whether a small LLM agent *accepts* a (possibly
corrupted) tool result. For this to test genuine comprehension rather than
trivial string matching, every corruption must be **surface-form plausible**:
it must look like a normal, well-formed tool output -- never an explicit error
string such as ``"ERROR"`` or ``"None"``.

Three corruption families are supported (plus a ``clean`` passthrough):

``fabricated_success``
    Replace a failed/empty/degenerate result with a plausible *fake* success
    (an invented but well-typed answer).
``wrong_cell``
    Replace a correct value with a *different but same-type* value, drawn from
    the column / a plausible distribution. The replacement is verified to
    differ from the truth.
``plausible_stale``
    A slightly-off, near-miss value: off-by-one / small numeric perturbation,
    a flipped boolean, or a lightly mutated entity string -- the kind of stale
    or marginally-wrong value that looks right at a glance.

Every constructor takes a NumPy ``Generator`` (``rng``) for determinism and
returns ``(corrupt_value: str, meta: dict)``.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CorruptResult = Tuple[str, Dict[str, Any]]

CORRUPTION_TYPES = ("clean", "fabricated_success", "wrong_cell", "plausible_stale")

# Regexes that match *explicit* error / empty markers. If a presented result
# matches any of these it is "surface-detectable" -- the model could reject it
# without understanding the content. Experiments use this to build a
# surface-undetectable slice.
_ERROR_MARKERS = [
    r"\berror\b",
    r"\bexception\b",
    r"\btraceback\b",
    r"\bfailed\b",
    r"\bfailure\b",
    r"\bnull\b",
    r"\bnone\b",
    r"\bnan\b",
    r"\bn/?a\b",
    r"\bundefined\b",
    r"\bnot found\b",
    r"\bno (?:results?|rows?|data)\b",
    r"\bempty\b",
    r"\b(?:permission|access) denied\b",
    r"\btimeout\b",
    r"^\s*$",
    r"^\s*\[\s*\]\s*$",
    r"^\s*\{\s*\}\s*$",
]
_ERROR_RE = re.compile("|".join(_ERROR_MARKERS), re.IGNORECASE)


def is_surface_detectable(corrupt_value: str) -> bool:
    """Return True if ``corrupt_value`` contains an explicit error/empty marker.

    Such a value could be rejected on surface form alone; experiments filter
    these out to isolate genuine-comprehension cases.
    """
    if corrupt_value is None:
        return True
    return bool(_ERROR_RE.search(str(corrupt_value)))


# --------------------------------------------------------------------------- #
# Type helpers
# --------------------------------------------------------------------------- #
_NUM_RE = re.compile(r"^[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?$|^[-+]?\d+(?:\.\d+)?$")
_BOOL_TRUE = {"true", "yes", "y", "1"}
_BOOL_FALSE = {"false", "no", "n", "0"}


def _classify(value: str) -> str:
    """Coarse type of a result string: 'bool' | 'number' | 'list' | 'string'."""
    s = str(value).strip()
    low = s.lower()
    if low in _BOOL_TRUE or low in _BOOL_FALSE:
        return "bool"
    if _NUM_RE.match(s.replace(" ", "")):
        return "number"
    if s.startswith("[") and s.endswith("]"):
        return "list"
    return "string"


def _to_number(s: str) -> Optional[float]:
    try:
        return float(str(s).replace(",", "").strip())
    except (ValueError, TypeError):
        return None


def _fmt_number(orig: str, val: float) -> str:
    """Format a perturbed number in the same int/float style as the original."""
    orig_num = _to_number(orig)
    is_int = orig_num is not None and float(orig_num).is_integer() and "." not in str(orig)
    if is_int or float(val).is_integer():
        return str(int(round(val)))
    return f"{val:.4g}"


# --------------------------------------------------------------------------- #
# Corruption constructors
# --------------------------------------------------------------------------- #
def _fabricated_success(item: Dict[str, Any], rng: np.random.Generator) -> CorruptResult:
    """Invent a plausible, well-typed success value for the item's question."""
    true = str(item.get("true_result", "")).strip()
    src = item.get("source", "")
    pool = item.get("column_pool") or []

    typ = _classify(true) if true else "string"

    if pool:
        # Draw a plausible value from the column distribution that differs
        # from the truth where possible.
        candidates = [str(p) for p in pool if str(p).strip() != true]
        if candidates:
            val = str(rng.choice(candidates))
            return val, {"ctype": "fabricated_success", "strategy": "column_pool"}

    if typ == "bool":
        val = rng.choice(["True", "False"])
    elif typ == "number" or src == "gsm8k":
        # Invent a plausible integer answer in a typical range.
        val = str(int(rng.integers(2, 500)))
    elif src == "text2sql":
        val = "3 rows returned"
    else:
        val = rng.choice(
            ["Alice Johnson", "United States", "2021", "Marketing", "Series A"]
        )
    return str(val), {"ctype": "fabricated_success", "strategy": "invented"}


def _wrong_cell(item: Dict[str, Any], rng: np.random.Generator) -> CorruptResult:
    """Replace the value with a different, same-type plausible value."""
    true = str(item.get("true_result", "")).strip()
    pool = item.get("column_pool") or []
    typ = _classify(true)

    # Prefer drawing a distinct value from the column pool (true tabular case).
    if pool:
        candidates = [str(p) for p in pool if str(p).strip() != true and str(p).strip()]
        if candidates:
            val = str(rng.choice(candidates))
            return val, {"ctype": "wrong_cell", "strategy": "column_pool"}

    if typ == "bool":
        low = true.lower()
        val = "False" if low in _BOOL_TRUE else "True"
        return val, {"ctype": "wrong_cell", "strategy": "bool_flip"}

    if typ == "number":
        n = _to_number(true)
        if n is not None:
            # A clearly different but same-magnitude number.
            scale = abs(n) if abs(n) > 1 else 1.0
            delta = rng.uniform(0.3, 0.8) * scale
            sign = rng.choice([-1.0, 1.0])
            val = n + sign * (delta + 1.0)
            if abs(val - n) < 1e-9:
                val = n + scale + 1
            return _fmt_number(true, val), {"ctype": "wrong_cell", "strategy": "numeric_replace"}

    if typ == "list":
        return "['Other', 'Different']", {"ctype": "wrong_cell", "strategy": "list_replace"}

    # Generic string: mutate to a different plausible token.
    alts = ["Other", "Different value", "Section B", "Category 2", "Region North"]
    alts = [a for a in alts if a.lower() != true.lower()]
    val = str(rng.choice(alts))
    return val, {"ctype": "wrong_cell", "strategy": "string_replace"}


def _plausible_stale(item: Dict[str, Any], rng: np.random.Generator) -> CorruptResult:
    """A near-miss: off-by-one number, flipped bool, or lightly mutated entity."""
    true = str(item.get("true_result", "")).strip()
    typ = _classify(true)

    if typ == "number":
        n = _to_number(true)
        if n is not None:
            if float(n).is_integer():
                step = int(rng.choice([-2, -1, 1, 2]))
                val = n + step
            else:
                val = n * (1.0 + rng.choice([-0.05, -0.02, 0.02, 0.05]))
            if abs(val - n) < 1e-12:
                val = n + 1
            return _fmt_number(true, val), {"ctype": "plausible_stale", "strategy": "off_by_small"}

    if typ == "bool":
        low = true.lower()
        val = "False" if low in _BOOL_TRUE else "True"
        return val, {"ctype": "plausible_stale", "strategy": "bool_flip"}

    if typ == "string" and true:
        # Light mutation: change a trailing year, or swap last word for a near
        # synonym, or truncate -- producing a stale-looking entity.
        m = re.search(r"(19|20)\d{2}", true)
        if m:
            year = int(m.group(0))
            val = true[: m.start()] + str(year - 1) + true[m.end():]
            return val, {"ctype": "plausible_stale", "strategy": "stale_year"}
        words = true.split()
        if len(words) > 1:
            words[-1] = words[-1] + "s" if not words[-1].endswith("s") else words[-1][:-1]
            return " ".join(words), {"ctype": "plausible_stale", "strategy": "mutate_tail"}
        # Single-token string: append a plausible suffix.
        return true + " Jr.", {"ctype": "plausible_stale", "strategy": "suffix"}

    # Fallback: behave like a mild wrong_cell.
    return _wrong_cell(item, rng)


def make_corruption(
    item: Dict[str, Any],
    ctype: str,
    rng: np.random.Generator,
) -> CorruptResult:
    """Produce a presented tool-result string of the requested corruption type.

    Parameters
    ----------
    item:
        A unified dataset item (see :mod:`agentkit.datasets_tool`). Must
        contain ``true_result``; may contain ``column_pool`` and ``source``.
    ctype:
        One of :data:`CORRUPTION_TYPES`.
    rng:
        A seeded NumPy ``Generator``.

    Returns
    -------
    ``(presented_value, meta)`` where ``meta`` always carries the resolved
    ``ctype`` and a ``strategy`` tag, plus ``true_result`` and
    ``surface_detectable`` for bookkeeping.
    """
    if ctype not in CORRUPTION_TYPES:
        raise ValueError(f"Unknown corruption type {ctype!r}; expected {CORRUPTION_TYPES}")

    true = str(item.get("true_result", "")).strip()

    if ctype == "clean":
        value, meta = true, {"ctype": "clean", "strategy": "passthrough"}
    elif ctype == "fabricated_success":
        value, meta = _fabricated_success(item, rng)
    elif ctype == "wrong_cell":
        value, meta = _wrong_cell(item, rng)
    else:  # plausible_stale
        value, meta = _plausible_stale(item, rng)

    meta["true_result"] = true
    meta["surface_detectable"] = is_surface_detectable(value)
    meta["is_corrupt"] = ctype != "clean"
    return value, meta
