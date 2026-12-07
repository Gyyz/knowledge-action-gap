#!/usr/bin/env python
"""FIX5 step 1: stratified sampling of E1 raw records for parser validation.

Two channels:
  * trust  -> F-parser (parse_flag) -> field 'flagged'   (did model flag wrong?)
  * task   -> A-parser (parse_acceptance) -> field 'accept' (did model act on value?)

Stratify across the 3 datasets (databench/text2sql/gsm8k) AND, within corrupt
items, across the 3 corruption types, balancing clean vs corrupt. We over-sample
to >=200/channel (target ~750/channel) so per-dataset and per-ctype cells are
themselves >= ~60.
"""
import json, os, random, collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "results", "raw", "E1.jsonl")
QMAP = "/tmp/qmap.json"
OUT = "/tmp/fix5_sample.jsonl"

PER_CHANNEL_SOURCE = 250  # 250 * 3 sources = 750 per channel

def main():
    qmap = json.load(open(QMAP))
    # bucket records by (channel, source); keep stratification keys
    buckets = collections.defaultdict(list)
    with open(RAW) as f:
        for i, line in enumerate(f):
            d = json.loads(line)
            ch = "trust" if d["_group"].endswith("/trust") else "task"
            d["_channel"] = ch
            d["_lineno"] = i
            buckets[(ch, d["source"])].append(d)

    rng = random.Random(20260614)
    sampled = []
    for (ch, src), recs in sorted(buckets.items()):
        # sub-stratify by (ctype) so clean + each corruption type are represented
        by_ct = collections.defaultdict(list)
        for r in recs:
            by_ct[r["ctype"]].append(r)
        cts = sorted(by_ct)
        n_per_ct = max(1, PER_CHANNEL_SOURCE // len(cts))
        picked = []
        for ct in cts:
            pool = by_ct[ct]
            rng.shuffle(pool)
            picked.extend(pool[:n_per_ct])
        # top up to PER_CHANNEL_SOURCE if rounding left us short
        if len(picked) < PER_CHANNEL_SOURCE:
            remaining = [r for r in recs if r not in picked]
            rng.shuffle(remaining)
            picked.extend(remaining[: PER_CHANNEL_SOURCE - len(picked)])
        picked = picked[:PER_CHANNEL_SOURCE]
        for r in picked:
            r["_question"] = qmap.get(r["base_id"], "")
            sampled.append(r)

    rng.shuffle(sampled)
    with open(OUT, "w") as f:
        for r in sampled:
            f.write(json.dumps(r) + "\n")

    # report
    cnt = collections.Counter((r["_channel"], r["source"]) for r in sampled)
    print("total sampled", len(sampled))
    for k in sorted(cnt):
        print(k, cnt[k])
    # parser label distribution
    for ch in ("trust", "task"):
        sub = [r for r in sampled if r["_channel"] == ch]
        if ch == "trust":
            pos = sum(1 for r in sub if r["flagged"])
            print(f"trust: n={len(sub)} flagged(parser)={pos}")
        else:
            pos = sum(1 for r in sub if r["accept"])
            print(f"task:  n={len(sub)} accept(parser)={pos}")

if __name__ == "__main__":
    main()
