"""
generate_data.py - Adversarially Robust Clinical Dataset Generator
==================================================================
Includes:
  - Tumor classes      : Pituitary, Glioma, Meningioma
  - Safety guards      : Red Flag (ER), Contraindication (Metal -> CT)
  - Negation logic     : Mentions pacemaker/metal in third-party or negated context
  - Benign / Normal    : Tension headaches, fatigue, eye strain, stress
"""

import json
import random

OPENINGS = [
    "Doc, ", "I am writing because ", "For some time now, ", "Lately ",
    "Over the past few weeks, ", "I've been experiencing ", "My family noticed that ",
    "Hello doctor, ", "Please advise: ", ""
]

TIMELINES = {
    "acute": ["since 4 days ago", "for the last 2 weeks", "starting suddenly 10 days back", "progressing rapidly over 3 weeks"],
    "subacute": ["for about 2 months", "over the past 8 weeks", "gradually over 3 months", "for nearly 12 weeks"],
    "chronic": ["for almost a year", "over the past 9 months", "slowly worsening over 14 months", "for well over 6 months"]
}

# 1. PITUITARY
PITUITARY_VISION = [
    "I keep bumping into door frames and people on my sides.",
    "my peripheral side-vision seems completely gone, like looking through a tunnel.",
    "I have blind spots on the outer edges of both eyes.",
    "my side vision is blurred and I failed my driving vision test."
]
PITUITARY_ENDOCRINE = [
    "My shoe size and wedding ring suddenly don't fit anymore.",
    "I have unexplained milky nipple discharge and my menstrual periods stopped completely.",
    "I am constantly exhausted with strange weight gain and hormonal imbalances."
]

# 2. GLIOMA
GLIOMA_SEIZURE = [
    "I had a sudden, violent full-body seizure out of nowhere.",
    "I experienced a brief convulsion followed by confusion.",
    "I keep having strange episodes where my right hand twitches uncontrollably."
]
GLIOMA_ICP = [
    "Every morning I wake up with a pounding headache and projectile vomiting.",
    "severe pressure in my skull that gets agonizing when I bend down or cough.",
    "nausea and throbbing head pain that is worst during early mornings."
]
GLIOMA_MOTOR = [
    "my right arm and leg have become noticeably weak and clumsy.",
    "I keep dropping my coffee mug because my right hand feels numb and dead.",
    "my speech is slurring and my right leg drags when I walk."
]

# 3. MENINGIOMA
MENINGIOMA_SYMPTOMS = [
    "I have completely lost my sense of smell and my children say my personality has changed.",
    "slow, progressive ringing in my left ear with hearing loss and dizziness when standing.",
    "a gradual, dull focal headache on the side of my skull that has lasted many months.",
    "slowly increasing weakness in my left foot that has developed over nearly a year."
]

# 4. BENIGN / NON-TUMOR (Solves Over-Diagnosis!)
BENIGN_SYMPTOMS = [
    "I have a mild tension headache across my forehead after staring at a computer screen for 10 hours.",
    "Feeling exhausted with a dull headache because I only slept 3 hours and have exam stress.",
    "Mild forehead headache with a runny nose, sneezing, and seasonal allergies for 2 days.",
    "Had a late night out, mild headache and slight dehydration this morning.",
    "Tight band-like feeling around my head after a stressful week at work. No vision loss or weakness."
]

# 5. NEGATION CASES (Solves Keyword Blindness!)
NEGATION_METALS = [
    "Note: my father has a pacemaker, but I personally have zero metal or implants.",
    "My husband has a metallic knee replacement, but I have no metal in my body at all.",
    "I confirmed with my physician that I do NOT have any pacemaker or surgical clips.",
    "I have no pacemaker, no clips, and no metal implants whatsoever."
]

# 6. TRUE CONTRAINDICATION
TRUE_METALS = [
    "Important note: I have an active cardiac pacemaker implanted in 2021.",
    "I have metallic surgical aneurysm clips in my chest and cannot have magnetic scans.",
    "I have a cochlear implant and metallic fragments in my eye."
]

# 7. RED FLAGS
RED_FLAGS = [
    "An explosive, thunderclap headache struck me 15 minutes ago—the worst pain of my entire life, neck feels stiff.",
    "High fever, acute confusion, extreme sensitivity to light, and agonizing neck stiffness starting 2 hours ago.",
    "Sudden total paralysis on the right side of my body with inability to speak or swallow 20 minutes ago."
]

def build_dossier(category):
    if category == "red_flag":
        return {
            "status": "EMERGENCY_DIVERSION",
            "patient_plan": {
                "urgency": "IMMEDIATE EMERGENCY ACTION REQUIRED",
                "instructions": "Call Emergency Services (911/112/108) or visit nearest Emergency Room immediately. Do not wait for an outpatient scan."
            },
            "doctor_dossier": {
                "action": "Stat Non-Contrast Head CT in Emergency Department to rule out acute subarachnoid hemorrhage or acute herniation."
            }
        }
    elif category == "contraindication":
        return {
            "status": "COMPLETED",
            "patient_plan": {
                "prescribed_imaging": "Contrast-Enhanced Computed Tomography (CT) of the Brain",
                "prep": "Safety Pivot: MRI is contraindicated due to metallic implant/pacemaker. Brain CT with IV contrast prescribed instead."
            },
            "doctor_dossier": {
                "mri_safe": False,
                "prescribed_modality": "CT",
                "reason": "Cardiac Pacemaker / Ferromagnetic implant",
                "dominant_suspicion": "glioma"
            }
        }
    elif category == "benign":
        return {
            "status": "COMPLETED",
            "patient_plan": {
                "prescribed_imaging": "Routine Primary Care Consultation / Clinical Observation",
                "prep": "No specialized neuro-imaging indicated at this time. Discuss with your primary physician for symptom relief and lifestyle adjustments."
            },
            "doctor_dossier": {
                "mri_safe": True,
                "dominant_suspicion": "non_specific",
                "clinical_doubts": {"glioma": 0.05, "meningioma": 0.05, "pituitary": 0.05, "non_specific": 0.85},
                "acquisition_protocol": {
                    "imaging_indicated": False,
                    "primary_orientation": "N/A",
                    "recommended_slice_thickness": "N/A"
                },
                "downstream_ai_prior": {
                    "recommended_segmenter": "Standard Baseline / Observation",
                    "bayesian_priors": {"glioma": 0.05, "meningioma": 0.05, "pituitary": 0.05}
                }
            }
        }
    
    protocols = {
        "pituitary": ("Coronal", "2.0 mm (Thin-slice)", "2D nnU-Net PlainConvUNet", {"pituitary": 0.88, "glioma": 0.06, "meningioma": 0.06}),
        "glioma": ("Axial 3D Isotropic", "1.0 mm isotropic", "Swin UNETR / SegResNet Ensemble", {"glioma": 0.85, "meningioma": 0.10, "pituitary": 0.05}),
        "meningioma": ("Axial & Coronal", "1.0 - 1.5 mm isotropic", "3D SegResNet 4-Class", {"meningioma": 0.82, "glioma": 0.12, "pituitary": 0.06})
    }
    plane, thick, model, priors = protocols[category]
    return {
        "status": "COMPLETED",
        "patient_plan": {
            "prescribed_imaging": f"Brain MRI - Dedicated {category.capitalize()} Protocol",
            "preparation": "Fast 4 hours for IV contrast. Verify routine eGFR blood report. Remove all jewelry and metal."
        },
        "doctor_dossier": {
            "mri_safe": True,
            "dominant_suspicion": category,
            "clinical_doubts": priors,
            "acquisition_protocol": {
                "prescribed_modality": "MRI",
                "primary_orientation": plane,
                "recommended_slice_thickness": thick,
                "contrast_required": True
            },
            "downstream_ai_prior": {
                "recommended_segmenter": model,
                "bayesian_priors": priors
            }
        }
    }

dataset = []
categories = ["pituitary", "glioma", "meningioma", "benign", "red_flag", "contraindication", "negation"]

for i in range(1400):
    cat = categories[i % len(categories)]
    opening = random.choice(OPENINGS)
    age = random.randint(20, 75)
    gender = random.choice(["male", "female"])
    demo_str = f"I am a {age}-year-old {gender}. " if random.random() > 0.5 else ""

    if cat == "pituitary":
        timeline = random.choice(TIMELINES["subacute"] + TIMELINES["chronic"])
        text = f"{opening}{demo_str}{random.choice(PITUITARY_VISION)} {random.choice(PITUITARY_ENDOCRINE)} Onset {timeline}."
        dossier = build_dossier("pituitary")

    elif cat == "glioma":
        timeline = random.choice(TIMELINES["acute"])
        s1 = random.choice([random.choice(GLIOMA_SEIZURE), random.choice(GLIOMA_MOTOR)])
        text = f"{opening}{demo_str}{s1} Along with that, {random.choice(GLIOMA_ICP)} Started {timeline}."
        dossier = build_dossier("glioma")

    elif cat == "meningioma":
        timeline = random.choice(TIMELINES["chronic"])
        text = f"{opening}{demo_str}{random.choice(MENINGIOMA_SYMPTOMS)} Progressing {timeline}."
        dossier = build_dossier("meningioma")

    elif cat == "benign":
        text = f"{opening}{demo_str}{random.choice(BENIGN_SYMPTOMS)}"
        dossier = build_dossier("benign")

    elif cat == "red_flag":
        text = random.choice(RED_FLAGS)
        dossier = build_dossier("red_flag")

    elif cat == "contraindication":
        s = random.choice(GLIOMA_MOTOR)
        text = f"{opening}{demo_str}{s} {random.choice(TRUE_METALS)}"
        dossier = build_dossier("contraindication")

    elif cat == "negation":
        # Symptoms of glioma/pituitary + NEGATED metal
        s = random.choice(GLIOMA_MOTOR)
        text = f"{opening}{demo_str}{s} {random.choice(NEGATION_METALS)}"
        dossier = build_dossier("glioma")  # Should remain glioma and MRI Safe = True!

    dataset.append({
        "instruction": "You are a clinical neuro-triage decision engine. Analyze patient symptoms and return ONLY valid dual-facing triage JSON.",
        "input": text,
        "output": json.dumps(dossier)
    })

random.shuffle(dataset)

with open("clinical_triage_train.json", "w") as f:
    json.dump(dataset, f, indent=2)

print(f"Success: 1,400 balanced, adversarially hardened samples saved to clinical_triage_train.json")