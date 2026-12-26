import warnings
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from scipy import ndimage as ndi
from scipy.stats import skew, kurtosis

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

warnings.filterwarnings("ignore")

NPZ_DIR        = Path("./radiomic_npz_1mm")
OUTPUT_DIR     = Path("./radiomic_output_6class")
CLASSES        = ["glioma", "healthy", "meningioma", "metastases", "pituitary", "vestibular_schwannoma"]
MAX_PER_CLASS  = 100     # set to None to use ALL available cached scans in training (test stays 20/class!)
TEST_PER_CLASS = 20
RANDOM_STATE   = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_features_v2(vol: np.ndarray):
    brain = vol > 0
    n_brain = int(brain.sum())
    if n_brain < 100:
        return None

    fg = vol[brain]
    p10, p25, p50, p75, p90, p95, p98, p99 = np.percentile(fg, [10, 25, 50, 75, 90, 95, 98, 99])
    mean_v, std_v = float(fg.mean()), float(fg.std() + 1e-8)

    # 1) Robust relative z-score inside brain (modality-stabilized)
    z_vol = np.zeros_like(vol, dtype=np.float32)
    z_vol[brain] = (fg - mean_v) / std_v

    # 2) Multi-scale 3D texture & edge maps
    grad_mag = ndi.gaussian_gradient_magnitude(vol, sigma=1.0)
    log_15   = np.abs(ndi.gaussian_laplace(vol, sigma=1.5))

    # 3) True voxel-wise Left-Right Mirror Asymmetry (inside brain mask)
    vol_flip = np.flip(vol, axis=0)
    asym_map = np.abs(vol - vol_flip)
    asym_vals = asym_map[brain]
    asym_mean = float(asym_vals.mean())
    asym_p95  = float(np.percentile(asym_vals, 95))
    asym_p99  = float(np.percentile(asym_vals, 99))

    # 4) Brain-surface distance transform (normalized 0=surface, 1=deep center)
    edt = ndi.distance_transform_edt(brain)
    edt_max = float(edt.max() + 1e-8)
    edt_norm = edt / edt_max

    # 5) High-intensity candidate lesion mask (relative to brain distribution)
    thr = max(0.65, float(p95))
    hi_mask = (vol >= thr) & brain
    hi_count = int(hi_mask.sum())
    hi_frac  = float(hi_count / n_brain)

    struct = ndi.generate_binary_structure(3, 3)
    lbl, n_comp = ndi.label(hi_mask, structure=struct)
    if n_comp > 0:
        sizes = np.sort(ndi.sum(hi_mask, lbl, range(1, n_comp + 1)))[::-1]
        valid_sizes = sizes[sizes >= 5]
        valid_ids = np.where(ndi.sum(hi_mask, lbl, range(1, n_comp + 1)) >= 5)[0] + 1
        lesion_mask = np.isin(lbl, valid_ids)
        n_components = int(len(valid_sizes))
        tot_valid = float(valid_sizes.sum() + 1e-8)
        largest_comp_frac = float(valid_sizes[0] / tot_valid) if len(valid_sizes) > 0 else 0.0
        top3_comp_frac    = float(valid_sizes[:3].sum() / tot_valid) if len(valid_sizes) > 0 else 0.0
        comp_size_cv      = float(valid_sizes.std() / (valid_sizes.mean() + 1e-8)) if len(valid_sizes) > 1 else 0.0
    else:
        lesion_mask = np.zeros_like(hi_mask, dtype=bool)
        n_components = 0
        largest_comp_frac = top3_comp_frac = comp_size_cv = 0.0

    # Also track focal "core peak" mask (top 1.5% brightest brain voxels)
    peak_mask = (vol >= p98) & brain

    lesion_vol = float(lesion_mask.sum())
    if lesion_vol >= 5:
        l_vals = vol[lesion_mask]
        l_mean, l_std = float(l_vals.mean()), float(l_vals.std() + 1e-8)
        l_skew = float(skew(l_vals))
        l_z_mean = float(z_vol[lesion_mask].mean())

        eroded = ndi.binary_erosion(lesion_mask, iterations=1)
        rim = lesion_mask & (~eroded)
        core_mean = float(vol[eroded].mean()) if eroded.sum() > 0 else l_mean
        rim_mean  = float(vol[rim].mean()) if rim.sum() > 0 else l_mean
        rim_core_ratio = float(rim_mean / (core_mean + 1e-8))

        coords = np.argwhere(lesion_mask)
        extents = (coords.max(axis=0) - coords.min(axis=0) + 1).astype(float)
        sphericity = float((6.0 * lesion_vol) / (np.pi * (extents.max() ** 3) + 1e-8))
        surface_to_vol = float(rim.sum() / (lesion_vol + 1e-8))

        # Texture & asymmetry inside candidate lesion
        boundary_grad = float(grad_mag[ndi.binary_dilation(lesion_mask) & (~lesion_mask)].mean())
        interior_grad = float(grad_mag[lesion_mask].mean())
        grad_ratio    = float(boundary_grad / (interior_grad + 1e-8))
        lesion_log    = float(log_15[lesion_mask].mean())
        lesion_log_std = float(log_15[lesion_mask].std())
        lesion_asym   = float(asym_map[lesion_mask].mean())

        # Brain-normalized anatomical distances (relative to skull-stripped brain mask!)
        surf_dist_mean = float(edt_norm[lesion_mask].mean())
        surf_dist_min  = float(edt_norm[lesion_mask].min())
        centroid_norm  = coords.mean(axis=0) / np.array(vol.shape, dtype=float)
        midline_dist   = float(abs(centroid_norm[0] - 0.5))
        centroid_si    = float(centroid_norm[2])
        centroid_ap    = float(centroid_norm[1])
        peak_surf_dist = float(edt_norm[peak_mask].mean()) if peak_mask.sum() > 0 else 0.5
        peak_midline   = float(abs((np.argwhere(peak_mask).mean(axis=0)[0] / vol.shape[0]) - 0.5)) if peak_mask.sum() > 0 else 0.0
    else:
        l_mean = l_std = l_skew = l_z_mean = 0.0
        core_mean = rim_mean = rim_core_ratio = sphericity = surface_to_vol = 0.0
        boundary_grad = interior_grad = grad_ratio = 0.0
        lesion_log = lesion_log_std = lesion_asym = 0.0
        surf_dist_mean = surf_dist_min = midline_dist = 0.0
        centroid_si = centroid_ap = peak_surf_dist = 0.5
        peak_midline = 0.0

    # --- Intrinsic features (0% location/coordinate bias) ---
    feats = {
        "mean": mean_v, "std": std_v, "median": float(p50),
        "p10": float(p10), "p25": float(p25), "p75": float(p75),
        "p90": float(p90), "p95": float(p95), "p98": float(p98), "p99": float(p99),
        "iqr": float(p75 - p25), "skewness": float(skew(fg)), "kurtosis": float(kurtosis(fg)),
        "cv": float(std_v / (mean_v + 1e-8)),
        "hi_frac": hi_frac, "n_components": n_components,
        "lesion_vol_frac": float(lesion_vol / n_brain),
        "largest_comp_frac": largest_comp_frac,
        "top3_comp_frac": top3_comp_frac,
        "comp_size_cv": comp_size_cv,
        "lesion_mean": l_mean, "lesion_std": l_std,
        "lesion_skewness": l_skew, "lesion_z_mean": l_z_mean,
        "rim_core_ratio": rim_core_ratio, "sphericity": sphericity,
        "surface_to_vol": surface_to_vol,
        "boundary_grad": boundary_grad, "interior_grad": interior_grad, "grad_ratio": grad_ratio,
        "lesion_log": lesion_log, "lesion_log_std": lesion_log_std,
        "asym_mean": asym_mean, "asym_p95": asym_p95, "asym_p99": asym_p99,
        "lesion_asym": lesion_asym,
        # --- Brain-normalized anatomical distance features ---
        "loc_surf_dist_mean": surf_dist_mean,
        "loc_surf_dist_min": surf_dist_min,
        "loc_midline_dist": midline_dist,
        "loc_centroid_si": centroid_si,
        "loc_centroid_ap": centroid_ap,
        "loc_peak_surf_dist": peak_surf_dist,
        "loc_peak_midline": peak_midline,
    }
    return feats


def eval_feature_set(df, feat_cols, tag):
    X = df[feat_cols].values
    le = LabelEncoder()
    y = le.fit_transform(df["label"].values)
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

    def make_models():
        return {
            "RF": RandomForestClassifier(
                n_estimators=600, max_depth=18, min_samples_leaf=2,
                max_features="sqrt", class_weight="balanced_subsample",
                n_jobs=-1, random_state=RANDOM_STATE,
            ),
            "ET": ExtraTreesClassifier(
                n_estimators=600, min_samples_leaf=2,
                max_features="sqrt", class_weight="balanced_subsample",
                n_jobs=-1, random_state=RANDOM_STATE,
            ),
            "GB": GradientBoostingClassifier(
                n_estimators=350, learning_rate=0.05, max_depth=4,
                min_samples_leaf=5, subsample=0.8, max_features="sqrt",
                random_state=RANDOM_STATE,
            ),
            "HistGB": HistGradientBoostingClassifier(
                max_iter=350, learning_rate=0.05, max_depth=6,
                min_samples_leaf=15, l2_regularization=1.0,
                early_stopping=False, random_state=RANDOM_STATE,
            ),
        }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    names = ["RF", "ET", "GB", "HistGB", "Ensemble"]
    scores = {n: [] for n in names}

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
            scores[n].append(accuracy_score(yva, clf.predict(Xva)))
            probs[n] = clf.predict_proba(Xva)

        ens_p = 0.30 * probs["HistGB"] + 0.30 * probs["GB"] + 0.25 * probs["RF"] + 0.15 * probs["ET"]
        scores["Ensemble"].append(accuracy_score(yva, np.argmax(ens_p, axis=1)))

    print(f"\n--- {tag} ({len(feat_cols)} features | Train={len(y_train)} | Test={len(y_test)}) ---")
    for n in names:
        print(f"  5-Fold CV | {n:10s}: {np.mean(scores[n]):.4f} +/- {np.std(scores[n]):.4f}")

    best_n = max(names, key=lambda k: np.mean(scores[k]))
    best_cv = float(np.mean(scores[best_n]))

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

    if best_n == "Ensemble":
        tp = np.argmax(
            0.30 * models_f["HistGB"].predict_proba(Xte_f)
            + 0.30 * models_f["GB"].predict_proba(Xte_f)
            + 0.25 * models_f["RF"].predict_proba(Xte_f)
            + 0.15 * models_f["ET"].predict_proba(Xte_f),
            axis=1,
        )
    else:
        tp = models_f[best_n].predict(Xte_f)

    t_acc = accuracy_score(y_test, tp)
    print(f"  >> WINNER: {best_n} | CV={best_cv:.4f} | Balanced Test Acc={t_acc:.4f}")
    print(classification_report(y_test, tp, target_names=classes, digits=2))
    print("  Confusion Matrix:\n", confusion_matrix(y_test, tp))
    return best_n, best_cv, t_acc, models_f, imp, scl, le


def main():
    rows = []
    for label in CLASSES:
        cls_dir = NPZ_DIR / label
        files = sorted(cls_dir.glob("*.npz"))
        if MAX_PER_CLASS is not None:
            files = files[:MAX_PER_CLASS]
        print(f"[{label.upper()}] {len(files)} cached npz files...")
        for f in tqdm(files, desc=label):
            vol = np.load(f)["volume"]
            feats = extract_features_v2(vol)
            if feats:
                feats["patient"] = f.stem
                feats["label"] = label
                rows.append(feats)

    df = pd.DataFrame(rows)
    csv_p = OUTPUT_DIR / "radiomic_features_6class_v2.csv"
    df.to_csv(csv_p, index=False)
    print(f"\nSaved {len(df)} rows -> {csv_p}")

    # Sanity check table for new features
    check_cols = ["asym_p95", "lesion_asym", "largest_comp_frac", "lesion_log", "loc_surf_dist_mean", "loc_midline_dist", "loc_centroid_si"]
    print("\nFeature-Median Sanity Check:")
    print(df.groupby("label")[check_cols].median().round(4).to_string())

    all_cols = [c for c in df.columns if c not in ("patient", "label")]
    intrinsic_cols = [c for c in all_cols if not c.startswith("loc_")]

    # Ablation: Intrinsic-only (0% location bias) vs Full (with brain-normalized distances)
    eval_feature_set(df, intrinsic_cols, "SET A: INTRINSIC ONLY (0% location)")
    best_n, best_cv, t_acc, models_f, imp, scl, le = eval_feature_set(df, all_cols, "SET B: FULL (Intrinsic + Brain-Normalized Distances)")

    save_p = OUTPUT_DIR / "brain_tumor_classifier_6class_v2_robust.pkl"
    joblib.dump({
        "winner": best_n, "models": models_f,
        "imputer": imp, "scaler": scl,
        "label_encoder": le, "feature_cols": all_cols,
        "cv_accuracy": best_cv, "test_accuracy": t_acc,
    }, save_p)
    print(f"\n[SAVED] {best_n} -> {save_p}")


if __name__ == "__main__":
    main()
