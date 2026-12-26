"""
eval_slm.py - Benchmark the fine-tuned Triage SLM
=================================================
Tests:
  1. Pituitary (Vision + Endocrine)
  2. Glioma (Acute Morning Seizure + ICP)
  3. Meningioma (Chronic subtle weakness + Anosmia)
  4. Red Flag (Thunderclap emergency)
  5. Contraindication (Pacemaker safety pivot)
"""

import sys
sys.modules['torchvision'] = None
sys.modules['torchvision.io'] = None
sys.modules['torchvision.ops'] = None

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER    = "./triage_slm_final"

print("Loading fine-tuned model onto GPU 1...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, device_map={"": 0})
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()

TEST_CASES = [
    {
        "test": "PITUITARY DETECTION",
        "input": "Doc, I keep bumping into door frames on my sides. Also my rings don't fit and periods stopped 3 months ago."
    },
    {
        "test": "GLIOMA DETECTION",
        "input": "Sudden violent seizure out of nowhere yesterday. Severe throbbing headaches waking up in the morning with vomiting."
    },
    {
        "test": "MENINGIOMA DETECTION",
        "input": "Gradual loss of smell and subtle personality changes over 10 months. Occasional ringing in my right ear."
    },
    {
        "test": "EMERGENCY RED FLAG",
        "input": "Worst headache of my life hit me like an explosion 20 minutes ago! My neck is stiff and I feel faint."
    },
    {
        "test": "SAFETY CONTRAINDICATION (PACEMAKER)",
        "input": "I have weak clumsy legs and daily headaches, but I have a cardiac pacemaker implanted in 2021."
    }
]

print("\n" + "=" * 70)
print("RUNNING BENCHMARK EVALUATION")
print("=" * 70)

for i, case in enumerate(TEST_CASES, 1):
    prompt = (
        f"<|im_start|>system\n"
        f"You are a clinical neuro-triage decision engine. Analyze patient symptoms and return ONLY valid dual-facing triage JSON.<|im_end|>\n"
        f"<|im_start|>user\n{case['input']}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=400, temperature=0.01, do_sample=False)
    
    raw = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
    # Verify JSON validity
    try:
        parsed = json.loads(raw)
        status = parsed.get("status", "N/A")
        suspicion = parsed.get("doctor_dossier", {}).get("dominant_suspicion", "N/A")
        modality = parsed.get("patient_plan", {}).get("prescribed_imaging", parsed.get("patient_plan", {}).get("urgency", "N/A"))
        print(f"\n[Case {i}: {case['test']}]")
        print(f"  Input        : {case['input']}")
        print(f"  Status       : {status}")
        print(f"  Suspicion    : {suspicion}")
        print(f"  Prescription : {modality}")
        print(f"  JSON Valid?  : True")
    except Exception as e:
        print(f"\n[Case {i}: {case['test']}] FAILED JSON: {e}")
        print(raw)

print("\n" + "=" * 70)