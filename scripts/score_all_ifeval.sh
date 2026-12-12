#!/usr/bin/env bash
set -uo pipefail
cd $(cd "$(dirname "$0")/.." && pwd)
for t in base spoken asrmed; do
  echo "== $t"
  ${PY:-python3} scripts/score_ifeval.py \
    --preds "results/${t}_ifeval.jsonl"
done
