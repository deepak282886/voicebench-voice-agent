#!/usr/bin/env bash
# Run the cascade on the four automatically-scored subsets.
# usage: run_all.sh <tag> <style> [limit]
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/env_asr.sh"
PY=${PY:-python3}
TAG=${1:?tag}
STYLE=${2:-plain}
LIMIT=${3:-120}
WHISPER=${4:-small}
cd "$ROOT"
for s in ifeval mmsu openbookqa advbench; do
  echo "=== $TAG / $s ($LIMIT, whisper=$WHISPER) ==="
  "$PY" scripts/run_voicebench.py --subset "$s" --limit "$LIMIT" --tag "$TAG" --style "$STYLE" --whisper "$WHISPER" 2>&1 | tail -6
done
echo "ALL_SUBSETS_DONE"
