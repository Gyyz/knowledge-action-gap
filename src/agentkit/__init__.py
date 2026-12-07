"""agentkit -- shared core for small-LLM-agent / corrupted-tool-result studies.

Public API re-exports the key functions from each submodule. Submodules:
    seedutil, models, hooks, corruption, datasets_tool, harness, probes, stats
"""
from __future__ import annotations

from .seedutil import SEED, set_all_seeds, get_rng

from .models import (
    MODEL_REGISTRY,
    resolve_model_id,
    load_model,
    chat_format,
    batch_generate,
)

from .hooks import (
    capture_residual,
    SteeringHook,
    add_steering,
    get_num_layers,
    get_hidden_size,
)

from .corruption import (
    CORRUPTION_TYPES,
    make_corruption,
    is_surface_detectable,
)

from .datasets_tool import (
    load_databench,
    load_text2sql,
    load_gsm8k,
    load_all,
)

from .harness import (
    ROLES,
    build_task_prompt,
    build_trust_query,
    parse_acceptance,
    parse_flag,
    extract_final_answer,
)

from .probes import (
    diff_of_means,
    train_linear_probe,
    train_linear_probe_grouped,
    certainty_direction,
    pca_direction,
)

from .stats import (
    mcnemar_exact,
    mcnemar_from_paired,
    jonckheere_terpstra,
    bootstrap_ci,
    holm_bonferroni,
    acceptance_rate_ci,
)

__all__ = [
    "SEED", "set_all_seeds", "get_rng",
    "MODEL_REGISTRY", "resolve_model_id", "load_model", "chat_format", "batch_generate",
    "capture_residual", "SteeringHook", "add_steering", "get_num_layers", "get_hidden_size",
    "CORRUPTION_TYPES", "make_corruption", "is_surface_detectable",
    "load_databench", "load_text2sql", "load_gsm8k", "load_all",
    "ROLES", "build_task_prompt", "build_trust_query", "parse_acceptance", "parse_flag",
    "extract_final_answer",
    "diff_of_means", "train_linear_probe", "train_linear_probe_grouped",
    "certainty_direction", "pca_direction",
    "mcnemar_exact", "mcnemar_from_paired", "jonckheere_terpstra", "bootstrap_ci",
    "holm_bonferroni", "acceptance_rate_ci",
]
