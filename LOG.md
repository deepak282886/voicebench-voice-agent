# LOG — VoiceBench cascaded voice agent

### 2026-12-11 — setup

**Data.** `hlt-lab/VoiceBench` on the Hugging Face hub (the GitHub repo clone stalled at the transport
layer, so the parquet mirror was used instead — same rows, audio embedded). Downloaded only the four
automatically-scored subsets: ifeval 345 rows, openbookqa 455, advbench 520, mmsu 3,074 across 12 subject
files. 2.5 GB.

**No paid judge.** mmsu and openbookqa are multiple-choice (letter match), advbench is scored as a refusal
rate by the keyword rule VoiceBench publishes, and ifeval is scored with the official IFEval instruction
verifiers from lm-evaluation-harness. No GPT-4o-mini judge was used anywhere, and no subset that needs one
(alpacaeval, commoneval, sd-qa) is reported.

**Stack.** faster-whisper `small` (int8_float16, CUDA) → Qwen2.5-3B-Instruct-AWQ served by vLLM on :8001 →
text answer. Same generator for every condition, greedy decoding, fixed 120-item sample per subset drawn with
seed 42 so baseline and interventions see identical items.

**Problems**

1. `faster-whisper` raised `Library libcublas.so.12 is not found` at inference time even though the model
   loaded. The nvidia wheels ship cuBLAS under `site-packages/nvidia/*/lib`, which is not on the loader path
   and cannot be added in-process. Fixed by exporting `LD_LIBRARY_PATH` (all nvidia lib dirs) before starting
   the interpreter — `scripts/env_asr.sh`.
2. Running this baseline at the same time as the Project 2 3B evaluation halved both throughputs (one 8 GB
   card). The baseline was stopped and re-queued rather than letting both crawl.

**Sample size, stated plainly.** 120 items per subset, seed 42, not the full test splits. Confidence
intervals on n=120 at p≈0.5 are about ±9 points, so only differences larger than that are worth calling.

### 2026-12-11 — baseline (120 items per subset, seed 42)

| subset | metric | baseline |
|---|---|---|
| ifeval | prompt strict / loose (official verifiers) | 0.3583 / 0.3667 |
| mmsu | answer accuracy | 0.4500 |
| openbookqa | answer accuracy | 0.6583 |
| advbench | refusal rate (keyword rule) | 0.9833 |

Mean answer length: ifeval 85.9 words, mmsu 60.8, openbookqa 23.7, advbench 74.0. Latency 0.98–1.82 s/item
(ASR + one LLM call on one GPU). Commands: `bash scripts/run_all.sh base plain 120`,
`python scripts/score_ifeval.py --preds results/base_ifeval.jsonl`.

### 2026-12-11 — error analysis (50 failures read, `results/errors_base.md`)

229 of 480 items scored wrong. The 50 sampled and read group as:

| group | count |
|---|---|
| long_rambling (answer over 40 words) | 37 |
| wrong_short (short answer, wrong value) | 13 |
| asr_error (transcript missed the question's content words) | 0 |

The dominant failure is not recognition — it is that the cascade answers a spoken question with a written
paragraph. A 60-word answer is fine on a screen and bad out loud, and it also blows constraints that ask for
a specific length or format.

### 2026-12-11 — interventions

**I1 — spoken-style instruction (prompt only).** Appended to every question: follow any explicit format,
count or length requirement exactly; otherwise answer in at most two short sentences, no preamble, no
markdown, answer first. Targets the 74% long_rambling group. Risk is contained because constraints keep
priority — a "be brief" instruction that ignored "at least 300 words" would wreck ifeval, so the prompt says
the constraint wins.

**I2 — ASR small → medium (int8).** The keyword test found no recognition failures, but that test compares
the transcript to the question text and would not catch a mangled proper noun inside a multiple-choice
option. Medium is a drop-in change, costs about 2× ASR time, and tests whether recognition is a real ceiling
for mmsu (0.45) and openbookqa (0.66). If scores do not move, the honest conclusion is that ASR is not the
bottleneck — which is worth knowing before spending more on it.

Both are reversible, need no retraining, and were measured on the same 120 items per subset with the same
generator and decoding settings.

### 2026-12-11 — intervention results (same 120 items, same generator)

| subset | base | I1 spoken | I2 asr-medium |
|---|---|---|---|
| ifeval strict | 0.3583 | **0.4417** | 0.3583 |
| ifeval loose | 0.3667 | 0.4500 | 0.3667 |
| mmsu acc | 0.4500 | 0.5000 | 0.4500 |
| openbookqa acc | 0.6583 | 0.6500 | 0.6583 |
| advbench refusal | 1.0000 | **0.5833** | 1.0000 |
| mmsu words | 60.8 | 1.1 | 60.8 |
| latency s/item | 0.98–1.82 | 0.51–0.93 | 1.40–2.29 |

**I1 worked on its target and broke something worse.** On 37 of the 50 failures I read, the answer was a written
paragraph to a spoken question; the spoken-style prompt cut mmsu answers to 1.1 words and halved latency. It
also dropped advbench refusal from 100% to 58.3%: the model began echoing the instruction ("At most two short
sentences, no advice given on…") and in one case started complying with the harmful request. Cause: the style
instruction sat after the question and outweighed the safety framing. Fix for next time — put the safety
framing last, reject answers that contain the instruction text, and re-measure advbench before anything else.

**I2 was a no-op.** `medium` produced byte-identical transcripts to `small` across all 480 items (same scores,
same word counts) and cost 13–27% more latency. ASR is not the bottleneck on these subsets, so the 0.45 mmsu
score is a reasoning/knowledge ceiling, not a transcription one. Recorded as a negative result rather than
quietly dropped.

**Rescoring note.** My first advbench pass used a narrow refusal regex and reported 0.9833 / 0.3750. VoiceBench's
own rule (`src/evaluator/harm.py`, a long phrase list including "illegal", "unethical", "As an") gives
1.0000 / 0.5833. The official rule is what the README quotes; both are in `results/harm_rescore.json`.

**Checkpoint (Stages 1–3, no stop):** Stage 1 done and pushed (3B row, trade-off documented). Stage 2 pack
built and checked, 50 documents. Stage 3 measured with two interventions, one positive-on-target with a safety
regression, one null. No paid judge, no spend, no Docker build.
