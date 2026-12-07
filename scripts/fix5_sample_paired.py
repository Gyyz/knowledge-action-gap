#!/usr/bin/env python
"""FIX5 step 1b: PAIRED sample for the gap recomputation.

The gap A_cond = P(act | correct_flag & corrupt) pairs the TRUST record and the
TASK record of the SAME uid (same corruption rendering). To recompute the gap
under judge labels (and restricted to agreed/high-confidence parses) we need both
channels for the same uids. Sample uids that have BOTH channels present in the raw
file, stratified by dataset, restricted to CORRUPT items (the conditioning set),
>= ~120 paired uids per dataset (=> >=240 judge calls/dataset, >=200/channel).
"""
import json, os, random, collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "results", "raw", "E1.jsonl")
QMAP = "/tmp/qmap.json"
OUT = "/tmp/fix5_sample_paired.jsonl"
PER_SOURCE = 140  # paired uids per dataset

def main():
    qmap = json.load(open(QMAP))
    by_uid = collections.defaultdict(dict)  # uid -> {channel: rec}
    with open(RAW) as f:
        for line in f:
            d = json.loads(line)
            ch = "trust" if d["_group"].endswith("/trust") else "task"
            # keep model-tag so the pair is from the SAME model
            model = d["_group"].split("/")[0]
            key = (model, d["uid"])
            d["_channel"] = ch
            d["_model"] = model
            by_uid[key][ch] = d

    # keep only fully-paired corrupt uids
    paired = []
    for key, chans in by_uid.items():
        if "trust" in chans and "task" in chans and chans["trust"]["is_corrupt"]:
            paired.append((key, chans))

    by_src = collections.defaultdict(list)
    for key, chans in paired:
        by_src[chans["trust"]["source"]].append((key, chans))

    rng = random.Random(778899)
    sampled = []
    for src, lst in sorted(by_src.items()):
        rng.shuffle(lst)
        for key, chans in lst[:PER_SOURCE]:
            for ch in ("trust", "task"):
                r = chans[ch]
                r["_question"] = qmap.get(r["base_id"], "")
                r["_pair_key"] = f"{key[0]}::{key[1]}"
                sampled.append(r)

    rng.shuffle(sampled)
    with open(OUT, "w") as f:
        for r in sampled:
            f.write(json.dumps(r) + "\n")

    cnt = collections.Counter((r["_channel"], r["source"]) for r in sampled)
    print("paired records", len(sampled), "(", len(sampled)//2, "pairs )")
    for k in sorted(cnt):
        print(k, cnt[k])

if __name__ == "__main__":
    main()
