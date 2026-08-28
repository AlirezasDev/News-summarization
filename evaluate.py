import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset
import evaluate

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
CHECKPOINT_DIR = "./results/final_checkpoint"

def main():
    print("Loading base model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    
    # Load test dataset
    dataset = load_dataset("cnn_dailymail", "3.0.0", split="test[:5]")
    
    # Load trained PEFT model if exists, otherwise base model
    if os.path.exists(CHECKPOINT_DIR):
        print("Loading PEFT fine-tuned model...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        model = PeftModel.from_pretrained(model, CHECKPOINT_DIR)
    else:
        print("Checkpoint not found, loading base model for zero-shot baseline...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            device_map="auto"
        )

    rouge = evaluate.load("rouge")
    
    predictions = []
    references = []

    for idx, example in enumerate(dataset):
        article = example['article']
        reference = example['highlights']
        references.append(reference)

        prompt = f"### Article:\n{article}\n\n### Summary:\n"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to("cuda" if torch.cuda.is_available() else "cpu")
        
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
        
        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract summary after ### Summary:
        if "### Summary:" in decoded:
            summary = decoded.split("### Summary:")[-1].strip()
        else:
            summary = decoded
            
        predictions.append(summary)
        
        print(f"\n--- Sample {idx+1} ---")
        print(f"Reference: {reference}")
        print(f"Generated: {summary}")

    results = rouge.compute(predictions=predictions, references=references)
    print("\n--- Evaluation Results ---")
    print(results)

if __name__ == "__main__":
    main()
