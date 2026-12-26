"""
stress_test_slm.py - Adversarial Stress Testing
================================================
Uses json.JSONDecoder().raw_decode to cleanly parse
the exact root JSON object and ignore trailing artifacts.
"""

import sys, os, json, torch
sys.modules['torchvision'] = None
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER    = "./triage_slm_final"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, device_map={"": 0})
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()

# Stop token for Qwen ChatML
stop_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
decoder = json.JSONDecoder()

ADVERSARIAL_TESTS = [
    {
        "name": "NEGATION TRAP (Should NOT pivot to CT)",
        "input": "I have severe morning headaches and seizures. Note: my father has a pacemaker, but I personally have no implants or metal."
    },
    {
        "name": "TYPO & SLANG TRAP (Should detect Glioma)",
        "input": "hedake hurt rly bad wen wake up in mornin vomitng no fevr 2 weks rite arm feel dead and weak."
    },
    {
        "name": "MILD NON-TUMOR TRAP (Should be Non-Specific)",
        "input": "I have a mild tension headache because I didn't sleep well and worked 12 hours on a computer."
    },
    {
        "name": "MIXED SYMPTOMS (Should balance Priors)",
        "input": "Dull morning headaches for 2 months, but also noticing my peripheral vision is slightly narrower."
    }
]

print("=" * 70)
print("RUNNING ADVERSARIAL STRESS TEST")
print("=" * 70)

for case in ADVERSARIAL_TESTS:
    prompt = (
        f"<|im_start|>system\n"
        f"You are a clinical neuro-triage decision engine. Analyze patient symptoms and return ONLY valid dual-facing triage JSON.<|im_end|>\n"
        f"<|im_start|>user\n{case['input']}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=400,
            do_sample=False,
            eos_token_id=stop_token_id
        )
    
    raw = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    
    start = raw.find('{')
    if start != -1:
        try:
            # Parses the root JSON object cleanly and discards any trailing character
            data, _ = decoder.raw_decode(raw[start:])
            print(f"\n[{case['name']}]")
            print(f"  Input        : {case['input']}")
            print(f"  Status       : {data.get('status')}")
            print(f"  Suspicion    : {data.get('doctor_dossier', {}).get('dominant_suspicion')}")
            print(f"  Modality     : {data.get('patient_plan', {}).get('prescribed_imaging')}")
            print(f"  MRI Safe?    : {data.get('doctor_dossier', {}).get('mri_safe', True)}")
        except Exception as e:
            print(f"\n[{case['name']}] Parse error: {e}")
    else:
        print(f"\n[{case['name']}] No JSON found.")

print("\n" + "=" * 70)