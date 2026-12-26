"""
train_slm.py - LoRA Fine-Tuning for Clinical Triage SLM
======================================================
Base Model : Qwen/Qwen2.5-1.5B-Instruct
Dataset    : clinical_triage_train.json
Output     : ./triage_slm_final
"""

import sys
# 1. Bypass broken torchvision C++ binary on server
sys.modules['torchvision'] = None
sys.modules['torchvision.io'] = None
sys.modules['torchvision.ops'] = None

import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

MODEL_ID    = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_FILE   = "clinical_triage_train.json"
OUTPUT_DIR  = "./triage_slm_checkpoint"
FINAL_DIR   = "./triage_slm_final"

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"Missing {DATA_FILE}. Run generate_data.py first.")

# 2. Load Tokenizer & Model
print(f"Loading base model {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto"
)

# 3. Configure LoRA
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# 4. Format Dataset with ChatML
dataset = load_dataset("json", data_files=DATA_FILE, split="train")

def format_prompts(batch):
    texts = []
    for inst, inp, out in zip(batch["instruction"], batch["input"], batch["output"]):
        prompt = (
            f"<|im_start|>system\n{inst}<|im_end|>\n"
            f"<|im_start|>user\n{inp}<|im_end|>\n"
            f"<|im_start|>assistant\n{out}<|im_end|>"
        )
        texts.append(prompt)
    return {"text": texts}

dataset = dataset.map(format_prompts, batched=True)

# 5. Training Arguments (Low VRAM configuration: ~3 GB peak)
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    num_train_epochs=3,
    logging_steps=25,
    save_strategy="epoch",
    fp16=True,
    report_to="none"
)

# 6. SFT Trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=1024,
    tokenizer=tokenizer,
    args=training_args
)

print("Starting training...")
trainer.train()

# 7. Save Weights
print(f"Saving fine-tuned adapter to {FINAL_DIR}...")
model.save_pretrained(FINAL_DIR)
tokenizer.save_pretrained(FINAL_DIR)
print("Complete.")