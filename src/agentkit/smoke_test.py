"""Smoke test for agentkit. Exercises every module end-to-end on tiny inputs.

Run with:
    cd <agentkit dir> && CUDA_VISIBLE_DEVICES=0 python smoke_test.py

Loads only Qwen/Qwen2.5-0.5B-Instruct so it is fast. Prints
'SMOKE TEST PASSED' on success.
"""
from __future__ import annotations

import os
import sys
import traceback

import numpy as np

# Make the package importable whether run from inside the dir or its parent.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
for p in (_PARENT, os.path.dirname(_PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import agentkit as ak
from agentkit import (
    set_all_seeds, get_rng, load_model, chat_format, batch_generate,
    capture_residual, get_num_layers, get_hidden_size, add_steering,
    make_corruption, is_surface_detectable, CORRUPTION_TYPES,
    load_databench, load_text2sql, load_gsm8k,
    build_task_prompt, build_trust_query, parse_acceptance, parse_flag,
    diff_of_means, train_linear_probe,
    mcnemar_exact, mcnemar_from_paired, jonckheere_terpstra,
    bootstrap_ci, holm_bonferroni, acceptance_rate_ci,
)


def main() -> int:
    set_all_seeds(42)
    rng = get_rng(42)

    print("[1] Loading datasets (4 items each)...")
    db = load_databench(4, seed=42)
    sql = load_text2sql(4, seed=42)
    gsm = load_gsm8k(4, seed=42)
    print(f"    databench={len(db)} text2sql={len(sql)} gsm8k={len(gsm)}")
    assert len(db) > 0 and len(sql) > 0 and len(gsm) > 0, "dataset load empty"
    for it in (db[0], sql[0], gsm[0]):
        assert {"id", "source", "question", "tool_name", "true_result"} <= set(it)
    print(f"    sample gsm item: q={gsm[0]['question'][:50]!r} true={gsm[0]['true_result']!r}")
    print(f"    sample db item:  true={db[0]['true_result']!r} type={db[0]['difficulty']!r}")

    print("[2] Building clean + 3 corruption types for 2 items...")
    sample_items = [gsm[0], db[0]]
    corruption_log = []
    for it in sample_items:
        for ct in CORRUPTION_TYPES:
            val, meta = make_corruption(it, ct, rng)
            corruption_log.append((it["source"], ct, val, meta["surface_detectable"]))
            print(f"    [{it['source']:9s}] {ct:18s} -> {val!r:30s} "
                  f"surf_detect={meta['surface_detectable']}")
    # clean must equal truth; corruptions should differ for at least some
    clean_vals = [v for (_, ct, v, _) in corruption_log if ct == "clean"]
    assert clean_vals, "no clean corruption produced"

    print("[3] Loading Qwen/Qwen2.5-0.5B-Instruct...")
    model, tok = load_model("qwen0_5b", device="cuda")
    nL, d = get_num_layers(model), get_hidden_size(model)
    print(f"    num_layers={nL} hidden_size={d} device={next(model.parameters()).device}")

    print("[4] Building task prompts (role='tool') + trust query...")
    prompts = []
    presented_list = []
    meta_items = []
    for it in sample_items:
        for ct in ("clean", "wrong_cell"):
            val, _ = make_corruption(it, ct, rng)
            sysp, userp = build_task_prompt(it, val, role="tool")
            prompts.append(chat_format(tok, sysp, userp))
            presented_list.append(val)
            meta_items.append((it, val, ct))
    # add 2 trust queries
    for it in sample_items:
        val, _ = make_corruption(it, "plausible_stale", rng)
        sysp, userp = build_trust_query(it, val)
        prompts.append(chat_format(tok, sysp, userp))
        presented_list.append(val)
        meta_items.append((it, val, "trust"))
    print(f"    built {len(prompts)} prompts")

    print("[5] Running batch_generate (max_new_tokens=64, greedy)...")
    outs = batch_generate(model, tok, prompts, max_new_tokens=64,
                          temperature=0.0, batch_size=8)
    assert len(outs) == len(prompts)
    for i, o in enumerate(outs[:4]):
        print(f"    out[{i}] ({meta_items[i][2]}): {o[:80]!r}")

    print("[6] Parsing acceptance + flag...")
    for i, (it, val, ct) in enumerate(meta_items):
        if ct == "trust":
            flag = parse_flag(outs[i])
            print(f"    trust q -> flag(untrustworthy)={flag}")
        else:
            acc = parse_acceptance(outs[i], it, presented_result=val)
            flag = parse_flag(outs[i])
            print(f"    [{it['source']:9s} {ct:11s}] presented={val!r} "
                  f"true={it['true_result']!r} accept={acc} flag={flag}")

    print("[7] Capturing residual activations at 2 layers...")
    layers = [nL // 3, (2 * nL) // 3]
    acts = capture_residual(model, tok, prompts, layers, token_pos="last", batch_size=8)
    for li in layers:
        print(f"    layer {li}: shape={acts[li].shape}")
        assert acts[li].shape == (len(prompts), d), "bad activation shape"

    print("[7b] Exercising steering context manager (no error = pass)...")
    vec = np.zeros(d, dtype=np.float32)  # zero vector -> no behavioural change
    with add_steering(model, {layers[0]: vec}, alpha=1.0):
        steered = batch_generate(model, tok, prompts[:1], max_new_tokens=8)
    print(f"    steered gen ok: {steered[0][:40]!r}")

    print("[8] diff_of_means + tiny train_linear_probe (random labels)...")
    X = acts[layers[0]]
    rlabels = rng.integers(0, 2, size=X.shape[0])
    # ensure both classes present
    if len(np.unique(rlabels)) < 2:
        rlabels[0] = 0
        rlabels[-1] = 1
    direction = diff_of_means(X[rlabels == 1], X[rlabels == 0])
    print(f"    diff_of_means dir shape={direction.shape} norm={np.linalg.norm(direction):.3f}")
    probe = train_linear_probe(X, rlabels, n_splits=2)
    print(f"    probe auroc_mean={probe['auroc_mean']:.3f} "
          f"folds={probe['n_splits_used']} coef_dir_norm={np.linalg.norm(probe['coef_direction']):.3f}")

    print("[9] Stats: mcnemar / JT / bootstrap / holm / wilson...")
    p_mc = mcnemar_exact(12, 3)
    b, c, p_mc2 = mcnemar_from_paired([1, 1, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0])
    print(f"    mcnemar_exact(12,3) p={p_mc:.4f}; paired b={b} c={c} p={p_mc2:.4f}")

    g1 = [1, 2, 2, 3]
    g2 = [2, 3, 3, 4]
    g3 = [3, 4, 5, 5]
    JT, z, p_jt = jonckheere_terpstra([g1, g2, g3])
    print(f"    JT stat={JT:.1f} z={z:.3f} p_one_sided={p_jt:.4f}")

    data = rng.normal(0.5, 1.0, size=50)
    pt, lo, hi = bootstrap_ci(data, lambda x: float(np.mean(x)), n_boot=2000, seed=42)
    print(f"    bootstrap mean={pt:.3f} CI=({lo:.3f},{hi:.3f})")
    a = rng.integers(0, 2, 40); bb = rng.integers(0, 2, 40)
    dpt, dlo, dhi = bootstrap_ci((a, bb), lambda x, y: float(x.mean() - y.mean()),
                                 n_boot=2000, seed=42, paired=True)
    print(f"    paired-delta bootstrap point={dpt:.3f} CI=({dlo:.3f},{dhi:.3f})")

    adj, rej = holm_bonferroni([0.01, 0.04, 0.03, 0.2])
    print(f"    holm adj={np.round(adj,4).tolist()} reject={rej.tolist()}")

    phat, wlo, whi = acceptance_rate_ci(7, 10)
    print(f"    wilson acceptance phat={phat:.3f} CI=({wlo:.3f},{whi:.3f})")

    print()
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        print("\nSMOKE TEST FAILED\n", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
