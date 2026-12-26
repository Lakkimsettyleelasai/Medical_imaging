import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

CSV_PATH = "radiomic_output_5class/radiomic_features_5class.csv"
SEED = 42

df = pd.read_csv(CSV_PATH)
le = LabelEncoder()
y = le.fit_transform(df["label"].values)

intensity_cols = [
    "mean", "std", "median", "p10", "p25", "p75", "p90", "p95", "p99",
    "iqr", "skewness", "kurtosis", "cv", "nz_frac", "hi_count", "hi_frac",
]
all_cols = [c for c in df.columns if c not in ("patient", "label")]
morph_anat_cols = [c for c in all_cols if c not in intensity_cols]

def make_ensemble():
    rf = Pipeline([("s", StandardScaler()), ("c", RandomForestClassifier(
        n_estimators=600, class_weight="balanced", random_state=SEED, n_jobs=-1
    ))])
    gb = Pipeline([("s", StandardScaler()), ("c", GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.85, random_state=SEED
    ))])
    hgb = Pipeline([("s", StandardScaler()), ("c", HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_depth=6, class_weight="balanced", random_state=SEED
    ))])
    return VotingClassifier([("hgb", hgb), ("gb", gb), ("rf", rf)], voting="soft", weights=[2, 2, 1])

rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
scoring = {
    "acc": "accuracy",
    "macro_f1": "f1_macro",
    "weighted_f1": "f1_weighted",
    "roc_auc_ovr": "roc_auc_ovr_weighted",
}

print("=" * 65)
print("REPEATED 5x3 STRATIFIED K-FOLD & ABLATION STUDY (15 FOLDS)")
print("=" * 65)

for label, cols in [
    ("1. Intensity Only", intensity_cols),
    ("2. Morph + Anatomy + Grad", morph_anat_cols),
    ("3. ALL Features (Full)", all_cols),
]:
    X = df[cols].fillna(0.0).values
    res = cross_validate(make_ensemble(), X, y, cv=rskf, scoring=scoring, n_jobs=-1)
    print(f"\n[{label}] ({len(cols)} features)")
    for k, name in [("acc", "Accuracy"), ("macro_f1", "Macro F1"), ("weighted_f1", "Weighted F1"), ("roc_auc_ovr", "ROC-AUC (OvR)")]:
        vals = res[f"test_{k}"]
        print(f"  {name:<15}: {vals.mean():.4f} ± {vals.std():.4f}")