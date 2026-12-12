"""Gradio microphone demo for the cascaded voice agent (ASR -> LLM -> answer).

Records from the laptop mic, transcribes with faster-whisper, answers with the local vLLM model,
and shows both the transcript and the answer. Speaks nothing back in this build (Piper is wired
for the README demo, not the browser path, to keep the container CPU-only).
"""
from __future__ import annotations

import os

import gradio as gr
from faster_whisper import WhisperModel
from openai import OpenAI

LLM_URL = os.environ.get("RAG_LLM_URL", "http://127.0.0.1:8001/v1")
MODEL = os.environ.get("VB_MODEL", "qwen-rag")
WHISPER = os.environ.get("VB_WHISPER", "small")
STYLE = os.environ.get("VB_STYLE", "spoken")

_whisper = None


def whisper():
    global _whisper
    if _whisper is None:
        device = "cuda" if os.environ.get("VB_DEVICE", "cuda") == "cuda" else "cpu"
        _whisper = WhisperModel(WHISPER, device=device, compute_type="int8_float16" if device == "cuda" else "int8")
    return _whisper


client = OpenAI(base_url=LLM_URL, api_key="none")


def transcribe(audio_path: str) -> str:
    segs, _ = whisper().transcribe(audio_path, language="en", beam_size=5)
    return " ".join(s.text for s in segs).strip()


def answer(text: str) -> str:
    system = ("You are answering out loud. At most two short sentences, no preamble, no lists, "
              "no markdown. Say the answer first.") if STYLE == "spoken" else ""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    r = client.chat.completions.create(model=MODEL, messages=msgs, temperature=0.0, max_tokens=160)
    return r.choices[0].message.content.strip()


def run(audio):
    if not audio:
        return "", "", ""
    tr = transcribe(audio)
    ans = answer(tr)
    return tr, ans, f"{len(ans.split())} words"


with gr.Blocks(title="Voice agent") as demo:
    gr.Markdown("# Cascaded voice agent\nfaster-whisper {w} → Qwen2.5 via vLLM → spoken-style answer".format(w=WHISPER))
    with gr.Row():
        mic = gr.Audio(sources=["microphone"], type="filepath", label="Speak")
    tr = gr.Textbox(label="Transcript")
    ans = gr.Textbox(label="Answer")
    meta = gr.Textbox(label="Length")
    mic.change(run, inputs=mic, outputs=[tr, ans, meta])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7862)))
