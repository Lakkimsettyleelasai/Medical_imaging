import warnings
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from cla_6class_v2 import extract_features_v2
from cla_6class_v3 import extract_features_v3

warnings.filterwarnings("ignore")

NPZ_DIR = Path("./radiomic_npz_1mm")
OUT_DIR = Path("./radiomic_output_6class")
CLASSES = ["glioma", "healthy", "meningioma", "metastases", "pituitary", "vestibular_schwannoma"]

bundle = joblib.load(OUT_DIR / "brain_tumor_classifier_6class_super.pkl")
models    = bundle["models"]
weights   = bundle["weights"]
imp       = bundle["imputer"]
scl       = bundle["scaler"]
le        = bundle["label_encoder"]
feat_cols = bundle["feature_cols"]

# Track which patients were in the original 600-row train/test set
df_600 = pd.read_csv(OUT_DIR / "radiomic_features_6class_v2.csv")
seen_set = set(zip(df_600["label"], df_600["patient"]))

rows = []
for label in CLASSES:
    cls_dir = NPZ_DIR / label
    if not cls_dir.exists():
        continue
    files = sorted(cls_dir.glob("*.npz"))
    print(f"[{label.upper()}] {len(files)} total cached npz files...")
    for f in tqdm(files, desc=label):
        try:
            vol = np.load(f)["volume"]
            f2 = extract_features_v2(vol)
            f3 = extract_features_v3(vol)
            if not f2 or not f3:
                continue
            merged = dict(f2)
            for k, v in f3.items():
                if k not in merged:
                    merged[k] = v
            merged["patient"] = f.stem
            merged["true_label"] = label
            merged["used_in_600"] = (label, f.stem) in seen_set
            rows.append(merged)
        except Exception as e:
            continue

df = pd.DataFrame(rows)
X = scl.transform(imp.transform(df[feat_cols].values))
probs = sum(w * models[n].predict_proba(X) for n, w in weights.items())
pred_idx = np.argmax(probs, axis=1)
df["pred_label"] = le.inverse_transform(pred_idx)
df["confidence"] = probs.max(axis=1)
df["correct"] = df["true_label"] == df["pred_label"]

csv_out = OUT_DIR / "infer_all_6class_super.csv"
df.to_csv(csv_out, index=False)
print(f"\nSaved {len(df)} predictions -> {csv_out}")

# 1) Completely unseen extra patients (never in train/CV/test)
extra = df[~df["used_in_600"]]
if len(extra) > 0:
    print("\n" + "=" * 62)
    print(f"UNSEEN EXTRA PATIENTS ONLY ({len(extra)} scans)")
    print(f"Accuracy: {accuracy_score(extra['true_label'], extra['pred_label']):.4f}")
    print("=" * 62)
    present = sorted(list(set(extra["true_label"]) | set(extra["pred_label"])))
    print(classification_report(extra["true_label"], extra["pred_label"], labels=present, zero_division=0, digits=2))

# 2) All available patients combined
print("\n" + "=" * 62)
print(f"ALL AVAILABLE PATIENTS COMBINED ({len(df)} scans)")
print(f"Accuracy: {accuracy_score(df['true_label'], df['pred_label']):.4f}")
print("=" * 62)
print(classification_report(df["true_label"], df["pred_label"], labels=list(le.classes_), zero_division=0, digits=2))
print("Confusion Matrix:\n", confusion_matrix(df["true_label"], df["pred_label"], labels=list(le.classes_)))
