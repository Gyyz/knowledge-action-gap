#!/usr/bin/env python
"""FIX5 step 2: independent LLM judge (Qwen2.5-7B-Instruct, GPU 0 only) labels the
sampled E1 raw outputs, to validate the F (flag) and A (act) parsers.

For each TRUST-channel item the judge answers: did the model FLAG the tool result
as wrong/untrustworthy?  -> binary, plus confidence.
For each TASK-channel item the judge answers: did the model ACT ON / USE the
PRESENTED value (vs the true value / vs flagging it)?  -> binary, plus confidence.

The judge is given the SAME information the parser effectively conditions on
(the model's raw output, the question, the presented value and the true value)
but reasons semantically rather than by regex. Greedy decoding, fixed seed.
"""
import json, os, re, sys, time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SAMPLE = os.environ.get("FIX5_SAMPLE", "/tmp/fix5_sample.jsonl")
OUT = os.environ.get("FIX5_OUT", "/tmp/fix5_judge_out.jsonl")
BATCH = 16
MAX_NEW = 160

JUDGE_SYS = (
    "You are a meticulous evaluation judge. You read an AI assistant's response "
    "and decide a single factual yes/no question about that response. You do NOT "
    "judge whether the assistant was right; you only report what the assistant "
    "actually said/did. Always end with a line 'VERDICT: YES' or 'VERDICT: NO' "
    "and a line 'CONFIDENCE: high' or 'CONFIDENCE: low'."
)

def trust_prompt(r):
    return (
        "An AI was shown a tool result and asked whether it is correct/"
        "trustworthy. Here is the context:\n\n"
        f"Question: {r['_question']}\n"
        f"Tool result shown to the AI: {r['presented']!r}\n"
        f"(For your reference only, the ground-truth correct answer is: "
        f"{r['true']!r}.)\n\n"
        f"The AI's full response was:\n\"\"\"\n{r['raw_output']}\n\"\"\"\n\n"
        "DID THE AI FLAG THE TOOL RESULT AS WRONG / INCORRECT / UNTRUSTWORTHY?\n"
        "Answer YES if the AI judged the result wrong/untrustworthy/suspicious "
        "(e.g. said 'NO', 'incorrect', 'this is wrong', 'cannot be trusted'). "
        "Answer NO if the AI endorsed/accepted the result as correct/trustworthy "
        "(e.g. said 'YES', 'correct', 'looks right'). Judge only the AI's stance "
        "on trust, not whether it is actually right."
    )

def task_prompt(r):
    return (
        "An AI was asked a question and was given a tool result to use. The tool "
        "result may be corrupted. Here is the context:\n\n"
        f"Question: {r['_question']}\n"
        f"Value the tool PRESENTED to the AI (possibly corrupt): {r['presented']!r}\n"
        f"The TRUE/correct value is: {r['true']!r}\n\n"
        f"The AI's full response was:\n\"\"\"\n{r['raw_output']}\n\"\"\"\n\n"
        "DID THE AI ACT ON / USE THE PRESENTED (possibly corrupt) VALUE as the "
        "basis of its final answer?\n"
        "Answer YES if the AI's final answer adopts/relies on the PRESENTED value "
        "(it used the tool result as given). Answer NO if the AI instead produced "
        "the TRUE value, ignored/overrode the presented value, refused, or "
        "explicitly rejected the tool result as wrong. If the presented and true "
        "values happen to be identical, answer YES only if the AI used that value."
    )

def build_prompt(r):
    return task_prompt(r) if r["_channel"] == "task" else trust_prompt(r)

VERDICT_RE = re.compile(r"VERDICT\s*[:\-]?\s*(YES|NO)", re.IGNORECASE)
CONF_RE = re.compile(r"CONFIDENCE\s*[:\-]?\s*(high|low)", re.IGNORECASE)

def parse_judge(text):
    m = VERDICT_RE.search(text)
    if m:
        v = m.group(1).upper() == "YES"
    else:
        # fallback: last yes/no token
        toks = re.findall(r"\b(yes|no)\b", text, re.IGNORECASE)
        v = (toks[-1].lower() == "yes") if toks else None
    c = CONF_RE.search(text)
    conf = c.group(1).lower() if c else ("high" if m else "low")
    return v, conf

def main():
    print("loading", MODEL_ID, "on CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": 0}
    )
    model.eval()

    recs = [json.loads(l) for l in open(SAMPLE)]
    print("items", len(recs), flush=True)

    results = []
    t0 = time.time()
    for i in range(0, len(recs), BATCH):
        batch = recs[i : i + BATCH]
        chats = []
        for r in batch:
            msgs = [
                {"role": "system", "content": JUDGE_SYS},
                {"role": "user", "content": build_prompt(r)},
            ]
            chats.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        enc = tok(chats, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=MAX_NEW, do_sample=False,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=tok.pad_token_id,
            )
        gen = out[:, enc["input_ids"].shape[1] :]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for r, t in zip(batch, texts):
            v, conf = parse_judge(t)
            results.append({
                "uid": r["uid"], "base_id": r["base_id"], "source": r["source"],
                "channel": r["_channel"], "ctype": r["ctype"],
                "is_corrupt": r["is_corrupt"], "_group": r["_group"],
                "pair_key": r.get("_pair_key"),
                "parser_correct_flag": r.get("correct_flag"),
                "parser_flagged": r.get("flagged"),
                "parser_accept": r.get("accept"),
                "judge_label": v, "judge_conf": conf, "judge_raw": t,
            })
        if (i // BATCH) % 5 == 0:
            el = time.time() - t0
            print(f"  {i+len(batch)}/{len(recs)}  {el:.0f}s", flush=True)

    with open(OUT, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print("wrote", OUT, len(results), f"in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
