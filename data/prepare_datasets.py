#!/usr/bin/env python
"""Pre-fetch / warm the HuggingFace dataset cache used by agentkit.datasets_tool.

The three concrete corpora behind the tool-result abstraction are loaded by the
shared library (cardiffnlp/databench, gretelai/synthetic_text_to_sql, gsm8k). If
they are already in the local HF cache this is a no-op verification; otherwise it
downloads a small slice to confirm availability. No corruption / generation here.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import agentkit as ak  # noqa: E402


def main():
    print("Verifying dataset availability via agentkit.datasets_tool ...")
    ok = True
    for name, loader in [
        ("databench", ak.load_databench),
        ("text2sql", ak.load_text2sql),
        ("gsm8k", ak.load_gsm8k),
    ]:
        try:
            items = loader(4, seed=ak.SEED)
            print(f"  [ok] {name}: {len(items)} sample items "
                  f"(e.g. true_result={items[0]['true_result']!r})")
        except Exception as e:
            ok = False
            print(f"  [FAIL] {name}: {e}")
    print("done." if ok else "some datasets unavailable; check HF cache / network.")


if __name__ == "__main__":
    main()
