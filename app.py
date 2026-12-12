#!/usr/bin/env python3
"""Shipmas Trio — Gradio backend for the three fine-tuned agents.

Agents
------
A  Data Agent    Qwen/Qwen3-4B-Instruct-2507 + LoRA adapter
                 (23,000 examples, 1,389 steps, final_loss 0.0144)
B  Voice Agent   openai/whisper-small, fully fine-tuned
                 (20,000 LibriSpeech clips, 486 steps, train_loss 0.5411,
                  smoke-test WER 0.0475)
C  Math Solver   Qwen/Qwen2.5-VL-3B-Instruct + LoRA adapter
                 (10,000 rendered probability problems, 347 steps,
                  last_loss 0.0030)

Where the trained weights live
------------------------------
The adapters / model were produced by Kaggle kernels and live in each
kernel's output. Download them first, e.g. with the Kaggle CLI:

    kaggle kernels output dewang2025/shipmas-a-data-agent  -p ./weights/a
    kaggle kernels output dewang2025/shipmas-b-voice-agent -p ./weights/b
    kaggle kernels output dewang2025/shipmas-c-math-vlm    -p ./weights/c

Then point the app at the downloaded folders via environment variables:

    SHIPMAS_A_ADAPTER   folder with the A LoRA adapter   (default ./weights/a/adapter-a)
    SHIPMAS_B_MODEL     folder with the B Whisper model  (default ./weights/b/whisper-b)
    SHIPMAS_C_ADAPTER   folder with the C LoRA adapter   (default ./weights/c/adapter-c)

Any agent whose weights are missing runs in clearly-labelled SAMPLE mode:
it returns the same pre-recorded examples as index.html instead of pretending
to do inference. Base models are pulled from Hugging Face on first use.

Run:
    pip install gradio transformers peft torch pillow
    python app.py            # http://127.0.0.1:7860
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

A_BASE = "Qwen/Qwen3-4B-Instruct-2507"
B_BASE = "openai/whisper-small"
C_BASE = "Qwen/Qwen2.5-VL-3B-Instruct"

A_ADAPTER = Path(os.environ.get("SHIPMAS_A_ADAPTER", "weights/a/adapter-a"))
B_MODEL = Path(os.environ.get("SHIPMAS_B_MODEL", "weights/b/whisper-b"))
C_ADAPTER = Path(os.environ.get("SHIPMAS_C_ADAPTER", "weights/c/adapter-c"))

SAMPLE_BANNER = (
    "⚠️ SAMPLE MODE — trained weights not found, showing a pre-recorded "
    "example instead of live inference. See README for download steps.\n\n"
)

# Lazy singletons: models load on first use so the UI starts instantly and
# sample mode never touches torch.
_cache = {}


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------
# Agent A — data analysis code generation
# --------------------------------------------------------------------------

def _load_a():
    if "a" not in _cache:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(A_BASE)
        model = AutoModelForCausalLM.from_pretrained(
            A_BASE,
            torch_dtype=torch.float16 if _device() == "cuda" else torch.float32,
            device_map="auto" if _device() == "cuda" else None,
        )
        _cache["a"] = (PeftModel.from_pretrained(model, str(A_ADAPTER)), tok)
    return _cache["a"]


def run_data_agent(csv_text: str, question: str) -> str:
    if not A_ADAPTER.exists():
        return SAMPLE_BANNER + (
            "Question: Which region brings in the most revenue?\n\n"
            "```python\nimport pandas as pd\n\n"
            'df = pd.read_csv("sales.csv")\n'
            'revenue = (df.groupby("region")["revenue"].sum()\n'
            '             .sort_values(ascending=False))\n'
            "print(revenue)\n```\n\n"
            "Conclusion: North brings in the most revenue — $36,210 of "
            "$128,550 total (28.2%), ahead of South at $33,140."
        )
    model, tok = _load_a()
    prompt = (
        "You are a data analysis agent. Given the table preview and the "
        "question, write pandas or SQL code that answers it, then state "
        "the conclusion.\n\nTable preview (CSV):\n"
        f"{csv_text[:2000]}\n\nQuestion: {question}"
    )
    messages = [{"role": "user", "content": prompt}]
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    output = model.generate(inputs, max_new_tokens=512, do_sample=False)
    return tok.decode(output[0][inputs.shape[1]:], skip_special_tokens=True)


# --------------------------------------------------------------------------
# Agent B — speech transcription
# --------------------------------------------------------------------------

def _load_b():
    if "b" not in _cache:
        from transformers import pipeline

        _cache["b"] = pipeline(
            "automatic-speech-recognition",
            model=str(B_MODEL),
            device=0 if _device() == "cuda" else -1,
        )
    return _cache["b"]


def run_voice_agent(audio_path) -> str:
    if audio_path is None:
        return "Upload or record an audio clip first."
    if not B_MODEL.exists():
        return SAMPLE_BANNER + (
            "Real smoke-test output from the fine-tuned model:\n"
            "“the keen wind thrust itself even inside the high collar "
            "of her jacket”\n"
            "(20 held-out clips, WER 0.0475)"
        )
    result = _load_b()(audio_path)
    return result["text"].strip()


# --------------------------------------------------------------------------
# Agent C — photo math solving
# --------------------------------------------------------------------------

def _load_c():
    if "c" not in _cache:
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(C_BASE)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            C_BASE,
            torch_dtype=torch.float16 if _device() == "cuda" else torch.float32,
            device_map="auto" if _device() == "cuda" else None,
        )
        _cache["c"] = (PeftModel.from_pretrained(model, str(C_ADAPTER)), processor)
    return _cache["c"]


def run_math_solver(image) -> str:
    if image is None:
        return "Upload a photo of a probability problem first."
    if not C_ADAPTER.exists():
        return SAMPLE_BANNER + (
            "Sample problem (Bayes' theorem): disease prevalence 1%, "
            "sensitivity 99%, false-positive rate 5%.\n\n"
            "P(+) = 0.99×0.01 + 0.05×0.99 = 0.0594\n"
            "P(D|+) = 0.0099 / 0.0594 ≈ 0.167\n\n"
            "Final answer: (C) 0.17"
        )
    model, processor = _load_c()
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text",
             "text": "Solve this probability problem step by step and give "
                     "the final answer with its option letter."},
        ],
    }]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    trimmed = output[0][inputs["input_ids"].shape[1]:]
    return processor.decode(trimmed, skip_special_tokens=True)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

def build_ui():
    import gradio as gr

    def status(path: Path) -> str:
        return "✅ weights found — live inference" if path.exists() \
            else "⚠️ sample mode (weights not downloaded yet)"

    with gr.Blocks(title="Shipmas Trio") as demo:
        gr.Markdown(
            "# Shipmas Trio\n"
            "Three small agents fine-tuned overnight: data, voice, vision. "
            "Each tab shows whether it is running live inference or sample mode."
        )
        with gr.Tab("📊 Data Agent"):
            gr.Markdown(f"Qwen3-4B + LoRA · 23,000 examples · final_loss 0.0144 · {status(A_ADAPTER)}")
            csv_in = gr.Textbox(label="Table preview (CSV)", lines=6,
                                placeholder="date,region,product,units,revenue\n...")
            q_in = gr.Textbox(label="Question",
                              placeholder="Which region brings in the most revenue?")
            a_out = gr.Markdown()
            gr.Button("Ask the Data Agent").click(
                run_data_agent, inputs=[csv_in, q_in], outputs=a_out)
        with gr.Tab("🎙️ Voice Agent"):
            gr.Markdown(f"Whisper-small fine-tuned · 20,000 clips · smoke WER 0.0475 · {status(B_MODEL)}")
            audio_in = gr.Audio(type="filepath", label="Audio clip")
            b_out = gr.Textbox(label="Transcript", lines=3)
            gr.Button("Transcribe").click(
                run_voice_agent, inputs=audio_in, outputs=b_out)
        with gr.Tab("📷 Math Solver"):
            gr.Markdown(f"Qwen2.5-VL-3B + LoRA · 10,000 problem images · last_loss 0.0030 · {status(C_ADAPTER)}")
            img_in = gr.Image(type="pil", label="Photo of a probability problem")
            c_out = gr.Markdown()
            gr.Button("Solve").click(
                run_math_solver, inputs=img_in, outputs=c_out)
    return demo


if __name__ == "__main__":
    build_ui().launch()
