"""End-to-end test of the demo's own code path: parquet clip -> transcribe() -> answer().

Runs the exact functions app.py serves, without Gradio's UI, so a passing test means the demo's
two stages work with the live endpoint.
"""
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import run_voicebench as rv  # noqa: E402  (reuses the cuBLAS preload)

import app as demo  # noqa: E402

files = sorted(Path("/root/voice/data").glob("openbookqa/*.parquet"))
row = pq.read_table(files[0]).to_pylist()[1]
wav = Path("/tmp/vb_clip.wav")
wav.write_bytes(row["audio"]["bytes"])

tr = demo.transcribe(str(wav))
ans = demo.answer(tr)
print(json.dumps({"transcript": tr[:160], "answer": ans[:160], "answer_words": len(ans.split())}, indent=1))
