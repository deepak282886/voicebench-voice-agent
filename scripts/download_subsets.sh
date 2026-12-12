#!/usr/bin/env bash
# Download only the four automatically-scored subsets (no judge model needed).
set -uo pipefail
export HF_HOME=/root/.cache/huggingface
unset HF_HUB_OFFLINE
DEST=/root/voice/data
mkdir -p "$DEST"
PY=${PY:-python3}
"$PY" - <<'PYEOF'
from huggingface_hub import list_repo_files, hf_hub_download
import os
repo = "hlt-lab/VoiceBench"
want = ("mmsu/", "openbookqa/", "ifeval/", "advbench/")
files = [f for f in list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")]
sel = [f for f in files if any(f.startswith(w) for w in want)]
print("selected", len(sel), "files")
for f in sel:
    p = hf_hub_download(repo, f, repo_type="dataset", local_dir="/root/voice/data")
    print("ok", os.path.basename(p), round(os.path.getsize(p) / 1e6, 1), "MB")
PYEOF
echo "EXIT=$?"
du -sh /root/voice/data
