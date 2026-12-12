# Shipmas Trio — Three Small Agents, Trained Overnight

**One reads your data. One listens. One solves the problem in your photo.**

Shipmas Trio is a set of three small, specialized AI agents, each fine-tuned
overnight on free-tier GPUs for a single job:

| Agent | Job | Base model | Method |
|---|---|---|---|
| 📊 **Data Agent** | Answer questions about a table by writing pandas / SQL | Qwen3-4B-Instruct-2507 | LoRA (r=32) |
| 🎙️ **Voice Agent** | Speech-to-text transcription | Whisper-small | Full fine-tune |
| 📷 **Math Solver** | Solve a photographed probability problem step by step | Qwen2.5-VL-3B-Instruct | LoRA (r=16), vision tower frozen |

The idea: instead of one giant general model, ship three small ones that are
cheap to run, easy to swap, and honest about what they can do. The whole trio
is sized to run on a single modest GPU — and eventually on a pocket device
that talks, listens, and sees.

## Training results (real metrics)

Every number below comes from the training runs' `metrics.json` outputs.
All three models genuinely trained; failed attempts along the way (0-step
runs, library incompatibilities) were caught by an automated watchdog,
fixed, and re-run.

| | Data Agent | Voice Agent | Math Solver |
|---|---|---|---|
| Training data | 15,000 SQL examples + 8,000 synthetic pandas tasks | LibriSpeech clean `train.100`, 20,000 clips (+500 val) | 10,000 rendered probability-problem images (12 templates) |
| Examples | 23,000 | 20,000 | 10,000 |
| Optimizer steps | 1,389 | 486 | 347 |
| Final / train loss | 0.0144 (final) | 0.5411 (train) | 0.0030 (last) |
| Quality check | — | Smoke-test WER **0.0475** on 20 held-out clips | Adapter saved, no text fallback |
| Wall-clock train time | 9,163 s (~2.5 h) | 9,596 s (~2.7 h) | 9,108 s (~2.5 h) |
| Hardware | Kaggle T4 ×2 | Kaggle T4 ×2 | Kaggle T4 ×2 |

Totals: **53,000 examples · 2,222 steps · ~7.7 GPU-hours · $0 compute spend.**

## Quick start

### 1. Static demo page (no install)

Open `index.html` in any browser, or serve it:

```bash
python3 -m http.server 8000
# then visit http://127.0.0.1:8000/index.html
```

The page explains the project and replays sample interactions for each agent.
**It does not run the models in your browser** — the voice transcripts shown
are the model's actual smoke-test outputs, and the data demo computes its
chart live from the embedded sample table. Real inference is in `app.py`.

### 2. Gradio backend (real inference)

```bash
pip install gradio transformers peft torch pillow
python app.py          # http://127.0.0.1:7860
```

Out of the box each agent runs in clearly-labelled **sample mode**. To enable
live inference, download the trained weights from the Kaggle kernel outputs:

```bash
kaggle kernels output dewang2025/shipmas-a-data-agent  -p ./weights/a
kaggle kernels output dewang2025/shipmas-b-voice-agent -p ./weights/b
kaggle kernels output dewang2025/shipmas-c-math-vlm    -p ./weights/c
```

`app.py` then picks them up from the default paths
(`weights/a/adapter-a`, `weights/b/whisper-b`, `weights/c/adapter-c`), or
point it elsewhere with environment variables:

```bash
SHIPMAS_A_ADAPTER=/path/to/adapter-a \
SHIPMAS_B_MODEL=/path/to/whisper-b \
SHIPMAS_C_ADAPTER=/path/to/adapter-c \
python app.py
```

Base models are pulled from Hugging Face on first use. A CUDA GPU is
recommended; the adapters are small (LoRA), the Whisper model is the full
fine-tuned checkpoint.

## Architecture

```
index.html   Static demo page (self-contained, no CDN). Sample replays only.
app.py       Gradio backend. Lazy-loads each model on first use;
             per-agent sample-mode fallback when weights are missing.
weights/     Downloaded adapters / model (not in repo; see above).
```

Training happened outside this repo, on Kaggle kernels
(`shipmas-a-data-agent`, `shipmas-b-voice-agent`, `shipmas-c-math-vlm`),
driven by a queue script that grabbed GPU slots as they freed up and a
watchdog that verified real training progress (steps > 0, sane loss),
diagnosed crashes, patched the scripts, and re-queued — fully unattended
overnight. Synthetic data did heavy lifting where public data didn't fit:
the math solver's 10,000 problem images were rendered from 12 probability
templates with exact Python-computed answers, and the data agent's pandas
half was template-generated tasks with runnable reference code.

## Limitations (honest list)

- The math solver trained on clean rendered problems, not real photos —
  expect a gap on messy handwriting, glare, and non-probability topics.
- The voice agent outputs lowercase, unpunctuated English (LibriSpeech
  style); a downstream cleanup step is planned.
- The data agent writes code; it does not yet execute it in a sandbox.
- No agent has been evaluated on a large held-out benchmark yet — metrics
  above are training metrics plus the voice smoke test.

## Roadmap

1. Sandbox execution for the data agent (run the code, show the chart).
2. Voice pipeline: transcript cleanup + TTS reply, toward a pocket assistant.
3. Real-photo augmentation for the math solver (rotation, lighting, handwriting).
4. Quantized single-file packaging of the trio for edge devices.

## License / credits

Built solo for the Merry Shipmas hackathon. Base models:
[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507),
[Whisper-small](https://huggingface.co/openai/whisper-small),
[Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct).
Training data: LibriSpeech (CC BY 4.0), public SQL instruction data, and
synthetic data generated for this project.
