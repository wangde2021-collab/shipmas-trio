# Merry Shipmas Submission — Shipmas Trio

## Project name

Shipmas Trio

## One-liner

Three small, specialized agents — data, voice, and vision — each fine-tuned
overnight on free GPUs, small enough to run anywhere.

## Tagline / short description (≤ 280 chars)

Instead of one giant model, Shipmas Trio ships three small ones: a data agent
that writes pandas/SQL, a voice agent that transcribes speech, and a vision
agent that solves photographed probability problems. 53k examples, 2,222
steps, ~7.7 GPU-hours, $0 compute.

## The problem

General-purpose AI assistants are heavy: big models, API bills, and latency
that makes them awkward on small devices. But most everyday asks are narrow —
"what does this table say?", "write down what I just said", "help me with
this homework problem". Narrow jobs deserve small, specialized models that
are cheap, fast, and private by default.

## What I built

Three fine-tuned agents, trained in one night on free-tier Kaggle T4 GPUs:

1. **📊 Data Agent** — Qwen3-4B-Instruct-2507 + LoRA (r=32), trained on
   15,000 SQL examples + 8,000 synthetic pandas tasks. Ask a question about a
   table; it writes the analysis code and states the conclusion.
2. **🎙️ Voice Agent** — Whisper-small fully fine-tuned on 20,000 LibriSpeech
   clips. Speech in, clean transcript out — the ears of a pocket assistant.
3. **📷 Math Solver** — Qwen2.5-VL-3B-Instruct + LoRA (r=16, vision tower
   frozen), trained on 10,000 programmatically rendered probability-problem
   images with exact computed answers. Photo in, step-by-step solution out.

Plus a self-contained demo page (`index.html`, no CDN dependencies) and a
Gradio backend (`app.py`) that runs real inference once the trained adapters
are downloaded, with an honest sample-mode fallback when they aren't.

## How it was built (the overnight part)

The training ran unattended. A queue script pushed each job the moment a GPU
slot freed up (the account allows only two concurrent GPU sessions, shared
with other work), and a watchdog checked every two hours: it verified each
run was genuinely training (steps > 0, sane loss — not a silent 0-step
"success"), diagnosed crashes (a bitsandbytes/CUDA mismatch, a torchao/peft
incompatibility, a dataset split typo, a float-slice bug), patched the
scripts, and re-queued. A Colab detour for two of the models was cut short by
a presence check and account logout, so those jobs were automatically
re-routed back to Kaggle. By morning, all three models had genuinely trained.

Synthetic data carried two of the three agents: the math solver's problem
images were rendered from 12 probability templates (Bayes, binomial, normal,
exponential, Poisson, hypergeometric, …) with answers computed exactly in
Python, and the data agent's pandas half was template-generated tasks with
runnable reference code.

## Tech stack

- **Models:** Qwen3-4B-Instruct-2507, Whisper-small, Qwen2.5-VL-3B-Instruct
- **Training:** PyTorch, Hugging Face Transformers + PEFT (LoRA), Kaggle T4 ×2
- **Data:** LibriSpeech clean, public SQL instruction data, synthetic
  pandas tasks, rendered problem images (PIL)
- **App:** static HTML/CSS/JS demo page (zero dependencies), Gradio backend
- **Automation:** Python queue + watchdog scripts driving the Kaggle CLI

## Training metrics (from each run's metrics.json)

| Agent | Examples | Steps | Loss | Extra | Train time |
|---|---|---|---|---|---|
| Data Agent | 23,000 | 1,389 | final 0.0144 | — | 9,163 s |
| Voice Agent | 20,000 | 486 | train 0.5411 | smoke WER 0.0475 | 9,596 s |
| Math Solver | 10,000 | 347 | last 0.0030 | adapter saved, no fallback | 9,108 s |

Totals: 53,000 examples, 2,222 optimizer steps, ~7.7 GPU-hours, $0 spend.

## Demo notes (please read — honesty section)

- `index.html` is a **sample replay**, not in-browser inference. The voice
  transcripts shown are the fine-tuned model's actual smoke-test outputs on
  held-out clips; the data demo computes its chart live from the embedded
  sample table; the math problem is in the style of the training templates
  with a verified answer.
- `app.py` does real inference once the adapters/model are downloaded from
  the Kaggle kernel outputs (commands in the README). Without weights, each
  tab clearly labels itself as sample mode.
- Known gaps: math solver trained on clean renders, not real photos; voice
  output is lowercase/unpunctuated; data agent writes code but doesn't yet
  execute it in a sandbox.

## What's next

1. Sandboxed code execution for the data agent (run it, chart it).
2. Voice loop: transcript cleanup + TTS, toward a pocket assistant device.
3. Real-photo augmentation for the math solver.
4. Quantized packaging of the trio for edge deployment.

## Links

- Demo page: `index.html` in this repo (open locally or serve statically)
- Backend: `app.py` (Gradio)
- Training kernels: `dewang2025/shipmas-a-data-agent`,
  `dewang2025/shipmas-b-voice-agent`, `dewang2025/shipmas-c-math-vlm` on Kaggle
- Video: _TBD_
- Repo: https://github.com/wangde2021-collab/shipmas-trio
- Live demo: https://wangde2021-collab.github.io/shipmas-trio/

## Built by

Solo builder. Built during Merry Shipmas; models trained the night before
the event window on free-tier GPUs.
