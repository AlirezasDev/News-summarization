# Short News Summarization with 4-Bit QLoRA

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Base Model](https://img.shields.io/badge/Model-TinyLlama--1.1B--Chat-informational.svg)](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
[![PEFT](https://img.shields.io/badge/Fine--Tuning-4--bit%20QLoRA-orange.svg)]()

Parameter-efficient fine-tuning (PEFT / 4-bit QLoRA) of `TinyLlama/TinyLlama-1.1B-Chat-v1.0` for abstractive short news summarization on the CNN/DailyMail dataset, paired with ROUGE evaluation.

## Problem & Dataset

- **Task:** Abstractive summarization of news articles into concise highlights.
- **Dataset:** Hugging Face `cnn_dailymail` (`3.0.0` config).
- **Splits Used in Scripts:** `train[:1000]` for training, `validation[:100]` for validation (`train.py`), and `test[:5]` for quick evaluation/sanity checks (`evaluate.py`).

## Methodology & Pipeline

1. **4-Bit Quantization (`train.py`):** Loads `TinyLlama/TinyLlama-1.1B-Chat-v1.0` with `BitsAndBytesConfig` (`load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_compute_dtype=torch.float16`, `bnb_4bit_use_double_quant=True`).
2. **LoRA Adapters:** Applies `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM")` across attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
3. **Supervised Fine-Tuning:** Trains adapters with `trl.SFTTrainer` and writes the adapter checkpoint to `./results/final_checkpoint`.
4. **Evaluation (`evaluate.py`):** Loads the PEFT adapter via `PeftModel.from_pretrained` (falling back to zero-shot base model evaluation if `./results/final_checkpoint` is absent) and computes ROUGE scores via `evaluate.load("rouge")`.

## Evaluation & Results

<!-- TODO: Add recorded ROUGE-1 / ROUGE-2 / ROUGE-L table comparing zero-shot TinyLlama baseline vs. QLoRA fine-tuned checkpoint -->

## Tech Stack & Reproducibility

- **Libraries:** `torch`, `transformers`, `datasets`, `peft`, `trl`, `bitsandbytes`, `evaluate`, `numpy`, `rouge_score`

```bash
git clone https://github.com/AlirezasDev/News-summarization.git
cd News-summarization
pip install torch transformers datasets peft trl bitsandbytes evaluate rouge_score accelerate

# 1. Fine-tune TinyLlama-1.1B with 4-bit QLoRA (GPU with CUDA recommended)
python train.py

# 2. Evaluate checkpoint (or zero-shot baseline if no checkpoint exists) with ROUGE
python evaluate.py
```

## Project Structure

```text
News-summarization/
├── train.py       # 4-bit NF4 QLoRA fine-tuning pipeline (SFTTrainer)
├── evaluate.py    # Inference and ROUGE evaluation script
└── README.md
```

## License & Contact

- **License:** See repository `LICENSE` file (if present); otherwise all rights reserved for educational/portfolio viewing.
- **Author:** [Alireza Sepehri](https://github.com/AlirezasDev) · [LinkedIn](https://www.linkedin.com/in/alsep/) · [alsep.ir](https://alsep.ir)
