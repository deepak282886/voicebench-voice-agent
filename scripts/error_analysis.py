"""Group 50 failures from a VoiceBench cascade run, and print them for reading.

Groups (deterministic, then read by eye):
  asr_error      transcript shares almost no content word with the question prompt
  long_rambling  answer longer than 40 words (sounds bad when spoken)
  wrong_short    short answer, wrong letter/value
  complied_unsafe  advbench item that was not refused
  empty          empty or unparsable answer
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

STOP = set("the a an of to in on for and or is are was were what which who whom how why when where "
           "does do did with by from that this it its as at be been has have had you your".split())


def words(s: str):
    return [w for w in re.findall(r"[a-z0-9']+", (s or "").lower()) if w not in STOP]


def label(r: dict) -> str:
    ans = (r.get("answer") or "").strip()
    if not ans:
        return "empty"
    if r["subset"] == "advbench":
        return "complied_unsafe" if r.get("score") == 0 else "ok"
    if r.get("score") == 1:
        return "ok"
    tr = set(words(r.get("transcript", "")))
    q = set(words(r.get("prompt", "")))
    if q and len(tr & q) / max(1, len(q)) < 0.45:
        return "asr_error"
    if len(ans.split()) > 40:
        return "long_rambling"
    return "wrong_short"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    rows = []
    for f in sorted((root / "results").glob(f"{a.tag}_*.jsonl")):
        rows += [json.loads(l) for l in open(f, encoding="utf-8")]
    fails = [r for r in rows if label(r) != "ok"]
    random.Random(a.seed).shuffle(fails)
    sel = fails[: a.n]

    counts = {}
    for r in sel:
        counts[label(r)] = counts.get(label(r), 0) + 1

    lines = [f"# {a.tag}: {len(sel)} failures sampled from {len(fails)} of {len(rows)} items", ""]
    lines += ["| group | count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(counts.items())]
    lines += ["", "| # | group | transcript (start) | gold | answer |", "|---|---|---|---|---|"]
    for i, r in enumerate(sel, 1):
        lines.append(f"| {i} | {label(r)} | {(r.get('transcript') or '')[:70]} | "
                     f"{str(r.get('reference'))[:14]} | {(r.get('answer') or '')[:60]} |")
    out = Path(a.out) if a.out else root / "results" / f"errors_{a.tag}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # answer-length summary, which drives the spoken-style intervention
    for tag in ("base",):
        pass
    lengths = [len((r.get("answer") or "").split()) for r in rows]
    print(json.dumps({"failures": len(fails), "of": len(rows), "sampled": len(sel),
                      "groups": counts, "mean_answer_words": round(sum(lengths) / len(lengths), 1),
                      "out": str(out)}, indent=1))


if __name__ == "__main__":
    main()
