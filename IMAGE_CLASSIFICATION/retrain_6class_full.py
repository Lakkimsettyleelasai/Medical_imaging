import warnings
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

warnings.filterwarnings("ignore")

OUT_DIR = Path("./radiomic_output_6class")
df = pd.read_csv(OUT_DIR / "infer_all_6class_super.csv")

meta_cols = {"patient", "true_label", "used_in_600", "pred_label", "confidence", "correct", "label"}
feat_cols = [c for c in df.columns if c not in meta_cols and np.issubdtype(df[c].dtype, np.number)]

print(f"Loaded {len(df)} total patients | {len(feat_cols)} features")
print("Full class counts:\n", df["true_label"].value_counts().sort_index(), "\n")

# Strictly balanced held-out test set (20/class = 120), untouched by CV/scaling/training
TEST_PER_CLASS = 20
RANDOM_STATE = 42

X = df[feat_cols].values
le = LabelEncoder()
y = le.fit_transform(df["true_label"].values)
classes = le.classes_

rng = np.random.RandomState(RANDOM_STATE)
test_idx = []
for c_i in range(len(classes)):
    c_rows = np.where(y == c_i)[0]
    test_idx.extend(rng.choice(c_rows, size=TEST_PER_CLASS, replace=False))
test_idx = np.array(sorted(test_idx))

tr_mask = np.ones(len(y), dtype=bool)
tr_mask[test_idx] = False

X_train, y_train = X[tr_mask], y[tr_mask]
X_test, y_test   = X[test_idx], y[test_idx]

print(f"Train size: {len(y_train)} (balanced sample weights) | Balanced Test size: {len(y_test)} ({TEST_PER_CLASS}/class)")

def make_models():
    return {
        "SVC_RBF": SVC(
            C=4.0, gamma="scale", kernel="rbf",
            class_weight="balanced", probability=True, random_state=RANDOM_STATE,
        ),
        "GB": GradientBoostingClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=4,
            min_samples_leaf=5, subsample=0.8, max_features="sqrt",
            random_state=RANDOM_STATE,
        ),
        "HistGB": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_depth=6,
            min_samples_leaf=15, l2_regularization=1.0,
            early_stopping=False, random_state=RANDOM_STATE,
        ),
        "RF": RandomForestClassifier(
            n_estimators=700, max_depth=20, min_samples_leaf=2,
            max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE,
        ),
    }

weights = {"SVC_RBF": 0.45, "GB": 0.30, "HistGB": 0.15, "RF": 0.10}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
names = list(weights.keys()) + ["SuperEnsemble"]
cv_acc = {n: [] for n in names}
cv_f1  = {n: [] for n in names}

for tr_i, va_i in skf.split(X_train, y_train):
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    Xtr = scl.fit_transform(imp.fit_transform(X_train[tr_i]))
    Xva = scl.transform(imp.transform(X_train[va_i]))
    ytr, yva = y_train[tr_i], y_train[va_i]
    sw = compute_sample_weight("balanced", ytr)

    models = make_models()
    probs = {}
    for n, clf in models.items():
        if n in ("GB", "HistGB"):
            clf.fit(Xtr, ytr, sample_weight=sw)
        else:
            clf.fit(Xtr, ytr)
        preds = clf.predict(Xva)
        cv_acc[n].append(accuracy_score(yva, preds))
        cv_f1[n].append(f1_score(yva, preds, average="macro"))
        probs[n] = clf.predict_proba(Xva)

    ens_p = sum(w * probs[n] for n, w in weights.items())
    ens_pred = np.argmax(ens_p, axis=1)
    cv_acc["SuperEnsemble"].append(accuracy_score(yva, ens_pred))
    cv_f1["SuperEnsemble"].append(f1_score(yva, ens_pred, average="macro"))

print("\n--- FULL 1,620 TRAIN (5-Fold Stratified CV | Macro F1 & Acc) ---")
for n in names:
    print(f"  {n:15s}: Acc={np.mean(cv_acc[n]):.4f} +/- {np.std(cv_acc[n]):.4f} | MacroF1={np.mean(cv_f1[n]):.4f}")

# Fit final models on full 1,620 train, evaluate on untouched balanced 120 test
imp = SimpleImputer(strategy="median")
scl = StandardScaler()
Xtr_f = scl.fit_transform(imp.fit_transform(X_train))
Xte_f = scl.transform(imp.transform(X_test))
sw_f = compute_sample_weight("balanced", y_train)

models_f = make_models()
for n, clf in models_f.items():
    if n in ("GB", "HistGB"):
        clf.fit(Xtr_f, y_train, sample_weight=sw_f)
    else:
        clf.fit(Xtr_f, y_train)

ens_test_p = sum(w * models_f[n].predict_proba(Xte_f) for n, w in weights.items())
tp = np.argmax(ens_test_p, axis=1)
t_acc = accuracy_score(y_test, tp)
t_f1  = f1_score(y_test, tp, average="macro")
ens_cv = float(np.mean(cv_acc["SuperEnsemble"]))

print("\n" + "=" * 62)
print(f"FULL-DATA SUPER-ENSEMBLE BALANCED TEST (120 unseen | 20/class)")
print(f"Test Accuracy: {t_acc:.4f} | Macro F1: {t_f1:.4f} | CV Acc: {ens_cv:.4f}")
print("=" * 62)
print(classification_report(y_test, tp, target_names=classes, digits=2))
print("Confusion Matrix:\n", confusion_matrix(y_test, tp))

save_p = OUT_DIR / "brain_tumor_classifier_6class_super_full.pkl"
joblib.dump({
    "models": models_f, "weights": weights,
    "imputer": imp, "scaler": scl,
    "label_encoder": le, "feature_cols": feat_cols,
    "cv_accuracy": ens_cv, "test_accuracy": t_acc, "test_macro_f1": t_f1,
}, save_p)
print(f"\n[SAVED] SuperEnsemble FULL -> {save_p}")
