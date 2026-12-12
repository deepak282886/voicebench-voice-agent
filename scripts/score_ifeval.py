"""Score VoiceBench ifeval predictions with the official IFEval instruction verifiers.

Uses lm-evaluation-harness's own verifier functions (strict and loose), the same ones behind the
IFEval numbers in Project 1, so the two projects' ifeval figures come from one implementation.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--data", default="/root/voice/data")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    from lm_eval.tasks.ifeval.utils import (InputExample, test_instruction_following_loose,
                                            test_instruction_following_strict)

    rows = [json.loads(l) for l in open(a.preds, encoding="utf-8")]
    table = []
    for f in sorted(Path(a.data).glob("ifeval/*.parquet")):
        table += pq.read_table(f).to_pylist()

    n = len(rows)
    random.Random(a.seed).shuffle(table)   # same shuffle the runner used
    table = table[:n]

    strict = loose = 0
    per_item = []
    for pred, row in zip(rows, table):
        inp = InputExample(
            key=row.get("key", 0),
            instruction_id_list=row.get("instruction_id_list") or [],
            prompt=row.get("prompt", ""),
            kwargs=row.get("kwargs") or [{}],
        )
        try:
            s = test_instruction_following_strict(inp, pred["answer"])
            l = test_instruction_following_loose(inp, pred["answer"])
            strict += bool(s.follow_instruction_list and all(s.follow_instruction_list))
            loose += bool(l.follow_instruction_list and all(l.follow_instruction_list))
            per_item.append({"i": pred["i"], "strict": s.follow_instruction_list,
                             "loose": l.follow_instruction_list})
        except Exception as e:
            per_item.append({"i": pred["i"], "error": str(e)[:120]})

    out = {"n": n, "prompt_strict": round(strict / n, 4), "prompt_loose": round(loose / n, 4),
           "per_item": per_item}
    Path(a.preds.replace(".jsonl", "_scored.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_item"}, indent=1))


if __name__ == "__main__":
    main()
