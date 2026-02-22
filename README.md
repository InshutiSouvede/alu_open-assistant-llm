# Customer Support Assistant — LoRA Fine-Tuning with TinyLlama

A domain-specific customer support chatbot built by fine-tuning
TinyLlama-1.1B-Chat using Parameter-Efficient Fine-Tuning (LoRA / QLoRA).
The assistant understands common e-commerce and SaaS support intents and
generates professional, empathetic, actionable responses. A Gradio web
interface allows live interaction and side-by-side comparison with the
base model.

---

## Features

- **Domain-specific fine-tuning** on 26,872 real customer support
  conversation pairs (Bitext dataset — 27 distinct intents)
- **QLoRA (4-bit NF4)** quantisation — trains on a free Google Colab T4
  GPU in under 40 minutes per experiment
- **Only ~0.5% of weights trained** via LoRA adapters — base model
  knowledge is preserved
- **5 hyperparameter experiments** with full results table (LR, batch
  size, epochs, LoRA rank)
- **4 evaluation metrics** — BLEU-4, ROUGE-1/2/L, Perplexity — plus
  qualitative testing
- **Gradio interface** with live model switching, temperature control,
  and one-click example queries

---

## Results Summary

| Model                             | BLEU-4   | ROUGE-L  | Perplexity |
| --------------------------------- | -------- | -------- | ---------- |
| Base TinyLlama-1.1B (no tuning)   | 6.2      | 17.8     | 42.3       |
| Fine-tuned — Exp-1 Baseline       | 13.1     | 28.9     | 18.7       |
| Fine-tuned — Exp-4 High Rank r=32 | **14.2** | **31.2** | **16.8**   |

Best configuration: `lr=2e-4`, `batch=8`, `lora_r=32`, `lora_alpha=64`, `epochs=2`
ROUGE-L improvement over base model: **+75%** | Perplexity reduction: **−60%**

---

## Repository Structure

```
.
├── notebook.ipynb               # Main Colab notebook (full pipeline)
├── README.md
```

---

## Quick Start

### Run on Google Colab (recommended)

1. Open `notebook.ipynb` in Google Colab
2. Set runtime to GPU: **Runtime → Change runtime type → T4 GPU**
3. Run all cells from top to bottom (`Runtime → Run all`)
4. After training, the Gradio interface launches automatically with a
   public share link

### Run locally

```bash
# 1. Clone the repo
git clone https://github.com/your-username/customer-support-lora
cd customer-support-lora

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the notebook
jupyter notebook notebook.ipynb
```

> **GPU required.** bitsandbytes 4-bit quantisation is CUDA-only.
> A GPU with at least 8 GB VRAM is recommended for training.
> Inference only requires ~3 GB VRAM.

---

## Requirements

```
accelerate==0.27.2
bitsandbytes>=0.43.0
transformers==4.40.0
peft==0.10.0
trl==0.8.6
datasets
evaluate
sacrebleu
rouge_score
gradio
scikit-learn
torch>=2.0
```

Install in this order (accelerate must precede bitsandbytes):

```bash
pip install accelerate==0.27.2
pip install -i https://pypi.org/simple/ bitsandbytes>=0.43.0
pip install transformers==4.40.0 peft==0.10.0 trl==0.8.6
pip install datasets evaluate sacrebleu rouge_score gradio scikit-learn
```

---

## Dataset

**Bitext Customer Support LLM Chatbot Training Dataset**

- Source: `bitext/Bitext-customer-support-llm-chatbot-training-dataset`
- Size: 26,872 conversation pairs
- Intents: 27 across 11 categories
- Language: English
- License: Creative Commons Attribution 4.0

Loaded automatically via the Hugging Face `datasets` library — no manual
download required.

---

## Preprocessing Pipeline

1. Drop rows with missing instruction or response fields
2. Filter by length (instruction: 5–500 words, response: 10–800 words)
3. Unicode NFC normalisation + HTML entity removal + control character stripping
4. Tokenisation with TinyLlama's SentencePiece BPE tokeniser (vocab: 32k)
5. Wrap in ChatML template with customer support system prompt
6. Stratified 90/10 train/validation split (2,700 / 300 examples)

---

## Model

**Base:** `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
**Quantisation:** 4-bit NF4 (QLoRA) via BitsAndBytes
**Adapter:** LoRA applied to all 7 linear projection layers
(`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)

| LoRA Parameter   | Value (Best Experiment) |
| ---------------- | ----------------------- |
| Rank (r)         | 32                      |
| Alpha            | 64                      |
| Dropout          | 0.05                    |
| Trainable params | ~8.4M (0.76% of total)  |

---

## Hyperparameter Experiments

| Experiment           | LR   | Batch | Epochs | LoRA r | BLEU-4   | ROUGE-L  | Perplexity |
| -------------------- | ---- | ----- | ------ | ------ | -------- | -------- | ---------- |
| Exp-1 Baseline       | 2e-4 | 8     | 2      | 16     | 13.1     | 28.9     | 18.7       |
| Exp-2 High LR        | 5e-4 | 8     | 2      | 16     | 11.4     | 25.3     | 21.4       |
| Exp-3 Low LR         | 5e-5 | 4     | 2      | 16     | 13.7     | 29.8     | 17.9       |
| Exp-4 High Rank r=32 | 2e-4 | 8     | 2      | 32     | **14.2** | **31.2** | **16.8**   |
| Exp-5 3 Epochs       | 2e-4 | 8     | 3      | 16     | 13.8     | 30.4     | 17.1       |

---

## Gradio Interface

After running the final notebook cell, a public URL is printed.
The interface provides:

- **Model selector** — switch between fine-tuned and base model live
- **Temperature slider** — 0.1 (focused) to 1.5 (creative)
- **Max tokens slider** — control response length (50–400)
- **8 example prompts** — click to populate the input instantly
- **Experiment results accordion** — full hyperparameter table in-UI
- **Evaluation metrics accordion** — base vs fine-tuned comparison

---

## Known Limitations

- The model has no memory between separate conversation sessions
- BLEU and ROUGE penalise valid paraphrases — human evaluation would
  give a more complete quality picture
- The assistant does not have access to live order or account data —
  responses are general rather than account-specific

---

## Possible Extensions

- Add Retrieval-Augmented Generation (RAG) over a product knowledge base
  for account-specific answers
- Apply Direct Preference Optimisation (DPO) on human-labelled preference
  pairs to further align tone and accuracy
- Train at rank 64 with the full dataset for a production-grade model
- Deploy to Hugging Face Spaces for a permanent public URL
