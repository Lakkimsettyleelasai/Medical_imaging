"""
Publication-Grade Evaluation for Stage-1 6-Class Radiomics Router
-----------------------------------------------------------------
Computes every reviewer-required metric on infer_all_6class_super.csv:
  1. 5-Fold Stratified CV (mean ± std): Acc, Balanced Acc, Macro F1, Macro ROC-AUC
  2. Strictly Balanced Test (120 scans, 20/class): per-class Sensitivity, Specificity,
     Precision, F1, and One-vs-Rest ROC-AUC
  3. Paired Wilcoxon signed-rank test (SuperEnsemble vs. each single model)
  4. Clinical Routing / Rollback Audit (exact misrouting % per class)
  5. Publication 300-DPI plots: Confusion Matrix + Multi-Class ROC Curves

Run:
    python eval_stage1_paper.py
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    auc,
    confusion_matrix,
    classification_report,
)
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "radiomic_output_6class"
CSV_PATH = OUT_DIR / "infer_all_6class_super.csv"
FIG_DIR = OUT_DIR / "paper_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TEST_PER_CLASS = 20
RANDOM_STATE = 42
WEIGHTS = {"SVC_RBF": 0.45, "GB": 0.30, "HistGB": 0.15, "RF": 0.10}


def make_models():
    return {
        "SVC_RBF": SVC(C=4.0, gamma="scale", kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE),
        "GB": GradientBoostingClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, min_samples_leaf=5, subsample=0.8, max_features="sqrt", random_state=RANDOM_STATE),
        "HistGB": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_depth=6, min_samples_leaf=15, l2_regularization=1.0, early_stopping=False, random_state=RANDOM_STATE),
        "RF": RandomForestClassifier(n_estimators=700, max_depth=20, min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE),
    }


def main():
    df = pd.read_csv(CSV_PATH)
    meta_cols = {"patient", "true_label", "used_in_600", "pred_label", "confidence", "correct", "label"}
    feat_cols = [c for c in df.columns if c not in meta_cols and np.issubdtype(df[c].dtype, np.number)]

    X = df[feat_cols].values
    le = LabelEncoder()
    y = le.fit_transform(df["true_label"].values)
    classes = list(le.classes_)
    n_cls = len(classes)

    # Identical balanced held-out test split (20/class = 120)
    rng = np.random.RandomState(RANDOM_STATE)
    test_idx = []
    for c_i in range(n_cls):
        test_idx.extend(rng.choice(np.where(y == c_i)[0], size=TEST_PER_CLASS, replace=False))
    test_idx = np.array(sorted(test_idx))
    tr_mask = np.ones(len(y), dtype=bool)
    tr_mask[test_idx] = False

    X_train, y_train = X[tr_mask], y[tr_mask]
    X_test, y_test = X[test_idx], y[test_idx]

    # ------------------------------------------------------------
    # 1. 5-Fold Stratified CV on Train Set
    # ------------------------------------------------------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    names = list(WEIGHTS.keys()) + ["SuperEnsemble"]
    metrics = {n: {"acc": [], "bacc": [], "f1": [], "auc": []} for n in names}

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
            p = clf.predict_proba(Xva)
            pr = np.argmax(p, axis=1)
            probs[n] = p
            metrics[n]["acc"].append(accuracy_score(yva, pr))
            metrics[n]["bacc"].append(balanced_accuracy_score(yva, pr))
            metrics[n]["f1"].append(f1_score(yva, pr, average="macro"))
            metrics[n]["auc"].append(roc_auc_score(yva, p, multi_class="ovr", average="macro"))

        ens_p = sum(w * probs[n] for n, w in WEIGHTS.items())
        ens_pr = np.argmax(ens_p, axis=1)
        metrics["SuperEnsemble"]["acc"].append(accuracy_score(yva, ens_pr))
        metrics["SuperEnsemble"]["bacc"].append(balanced_accuracy_score(yva, ens_pr))
        metrics["SuperEnsemble"]["f1"].append(f1_score(yva, ens_pr, average="macro"))
        metrics["SuperEnsemble"]["auc"].append(roc_auc_score(yva, ens_p, multi_class="ovr", average="macro"))

    print("=" * 84)
    print(f"5-FOLD STRATIFIED CV SUMMARY (Train={len(y_train)} | Features={len(feat_cols)})")
    print("=" * 84)
    print(f"{'Model':<15} | {'Accuracy':<16} | {'Balanced Acc':<16} | {'Macro F1':<16} | {'Macro ROC-AUC'}")
    print("-" * 84)
    for n in names:
        m = metrics[n]
        print(
            f"{n:<15} | "
            f"{np.mean(m['acc']):.4f} ± {np.std(m['acc']):.4f}  | "
            f"{np.mean(m['bacc']):.4f} ± {np.std(m['bacc']):.4f}  | "
            f"{np.mean(m['f1']):.4f} ± {np.std(m['f1']):.4f}  | "
            f"{np.mean(m['auc']):.4f} ± {np.std(m['auc']):.4f}"
        )

    # ------------------------------------------------------------
    # 2. Final Fit & Balanced Unseen Test (120 scans, 20/class)
    # ------------------------------------------------------------
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    Xtr_f = scl.fit_transform(imp.fit_transform(X_train))
    Xte_f = scl.transform(imp.transform(X_test))
    sw_f = compute_sample_weight("balanced", y_train)

    models_f = make_models()
    test_probs = {}
    for n, clf in models_f.items():
        if n in ("GB", "HistGB"):
            clf.fit(Xtr_f, y_train, sample_weight=sw_f)
        else:
            clf.fit(Xtr_f, y_train)
        test_probs[n] = clf.predict_proba(Xte_f)

    ens_p_te = sum(w * test_probs[n] for n, w in WEIGHTS.items())
    ens_pr_te = np.argmax(ens_p_te, axis=1)

    print("\n" + "=" * 84)
    print(f"BALANCED UNSEEN TEST (n={len(y_test)}, {TEST_PER_CLASS}/class)")
    print(f"Accuracy={accuracy_score(y_test, ens_pr_te):.4f} | "
          f"Macro F1={f1_score(y_test, ens_pr_te, average='macro'):.4f} | "
          f"Macro ROC-AUC={roc_auc_score(y_test, ens_p_te, multi_class='ovr', average='macro'):.4f}")
    print("=" * 84)
    print(classification_report(y_test, ens_pr_te, target_names=classes, digits=4))

    # Per-class Specificity & ROC-AUC
    cm = confusion_matrix(y_test, ens_pr_te)
    y_bin = label_binarize(y_test, classes=range(n_cls))
    print("Per-Class Specificity & One-vs-Rest ROC-AUC:")
    for i, c in enumerate(classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - (tp + fn + fp)
        spec = tn / (tn + fp + 1e-8)
        c_auc = roc_auc_score(y_bin[:, i], ens_p_te[:, i])
        print(f"  {c:<24s} | Sens={tp/(tp+fn):.4f} | Spec={spec:.4f} | ROC-AUC={c_auc:.4f}")

    # ------------------------------------------------------------
    # 3. Paired Statistical Test (SuperEnsemble vs. each single model)
    # ------------------------------------------------------------
    print("\nPaired Wilcoxon Test (Test-set correctness: SuperEnsemble vs. single models):")
    ens_ok = (ens_pr_te == y_test).astype(float)
    for n in WEIGHTS.keys():
        m_ok = (np.argmax(test_probs[n], axis=1) == y_test).astype(float)
        diff = ens_ok - m_ok
        if np.all(diff == 0):
            print(f"  SuperEnsemble vs {n:<10s}: identical predictions (p=1.0000)")
        else:
            _, pval = wilcoxon(ens_ok, m_ok)
            print(f"  SuperEnsemble vs {n:<10s}: acc {m_ok.mean():.4f} -> {ens_ok.mean():.4f} | p={pval:.4f}")

    # ------------------------------------------------------------
    # 4. Clinical Routing / Rollback Audit
    # ------------------------------------------------------------
    print("\nClinical Routing / Rollback Audit (Balanced Test):")
    misrouted = int((ens_pr_te != y_test).sum())
    print(f"  Total Misrouted: {misrouted}/{len(y_test)} ({100.0*misrouted/len(y_test):.2f}%)")
    for c_name in ("pituitary", "vestibular_schwannoma"):
        if c_name in classes:
            ci = classes.index(c_name)
            mask_c = (y_test == ci)
            missed_rb = int((ens_pr_te[mask_c] != ci).sum())
            print(f"  Missed rollback for {c_name:<22s}: {missed_rb}/{mask_c.sum()} ({100.0*missed_rb/mask_c.sum():.1f}%)")

    # ------------------------------------------------------------
    # 5. Publication Figures (300 DPI)
    # ------------------------------------------------------------
    # Confusion matrix
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    short_names = [c.replace("vestibular_schwannoma", "VS") for c in classes]
    ax.set_xticks(range(n_cls)); ax.set_xticklabels(short_names, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(n_cls)); ax.set_yticklabels(short_names, fontsize=10)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    ax.set_title("Stage-1 6-Class SuperEnsemble — Confusion Matrix (n=120)", fontsize=12, fontweight="bold")
    for i in range(n_cls):
        for j in range(n_cls):
            txt_c = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.0f}%)", ha="center", va="center", color=txt_c, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    cm_path = FIG_DIR / "stage1_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close(fig)

    # Multi-class ROC curves
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], ens_p_te[:, i])
        ax.plot(fpr, tpr, lw=2, label=f"{short_names[i]} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("Stage-1 6-Class SuperEnsemble — One-vs-Rest ROC Curves", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9.5)
    plt.tight_layout()
    roc_path = FIG_DIR / "stage1_roc_curves.png"
    plt.savefig(roc_path, dpi=300)
    plt.close(fig)

    print(f"\n[SAVED] {cm_path}")
    print(f"[SAVED] {roc_path}")


if __name__ == "__main__":
    main()
