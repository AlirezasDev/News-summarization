# Short News Summarization with PEFT on Generative Model

## Project Overview
This project fine-tunes a generative language model (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`) using Parameter-Efficient Fine-Tuning (PEFT/QLoRA) on the CNN/DailyMail dataset for short news summarization.

## Steps Implemented
1. **Model & Quantization**: Loaded TinyLlama in 4-bit precision via `bitsandbytes` to minimize VRAM usage.
2. **Data Preparation**: Formatted the CNN/DailyMail dataset into prompt-response pairs (`Article` -> `Summary`).
3. **QLoRA Setup**: Configured LoRA adapters using `peft` (`LoraConfig`) targeting attention and MLP layers.
4. **Training**: Used `SFTTrainer` from `trl` to train the model efficiently.
5. **Evaluation**: Evaluated using ROUGE metrics and qualitative inspection.

## Repository Structure
- `train.py`: Script for setting up QLoRA and fine-tuning the model.
- `evaluate.py`: Script for generating summaries and computing ROUGE metrics.
- `README.md`: Project documentation and analysis report.
