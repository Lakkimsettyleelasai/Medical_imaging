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
MAX_PER_CLASS  = 100
TEST_PER_CLASS = 20
RANDOM_STATE   = 42
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def glcm_3d_fast(vol: np.ndarray, mask: np.ndarray, n_bins: int = 16):
    """Fast vectorized 3D GLCM texture inside mask (offset=1 along X, Y, Z)."""
    vals = vol[mask]
    if len(vals) < 10:
        return 0.0, 0.0, 0.0, 0.0
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax - vmin < 1e-6:
        return 0.0, 1.0, 1.0, 0.0
    q = np.clip(((vol - vmin) / (vmax - vmin) * (n_bins - 1)).astype(np.int32), 0, n_bins - 1)
    glcm = np.zeros((n_bins, n_bins), dtype=np.float64)
    for ax in range(3):
        sl1 = [slice(None)] * 3
        sl2 = [slice(None)] * 3
        sl1[ax] = slice(None, -1)
        sl2[ax] = slice(1, None)
        t1, t2 = tuple(sl1), tuple(sl2)
        both = mask[t1] & mask[t2]
        if not np.any(both):
            continue
        a = q[t1][both]
        b = q[t2][both]
        np.add.at(glcm, (a, b), 1.0)
        np.add.at(glcm, (b, a), 1.0)
    total = glcm.sum()
    if total == 0:
        return 0.0, 0.0, 0.0, 0.0
    p = glcm / total
    idx = np.arange(n_bins, dtype=np.float64)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    contrast = float((p * (ii - jj) ** 2).sum())
    homogeneity = float((p / (1.0 + np.abs(ii - jj))).sum())
    energy = float((p ** 2).sum())
    mu_i = (p * ii).sum()
    mu_j = (p * jj).sum()
    sd_i = np.sqrt((p * (ii - mu_i) ** 2).sum() + 1e-12)
    sd_j = np.sqrt((p * (jj - mu_j) ** 2).sum() + 1e-12)
    correlation = float((p * (ii - mu_i) * (jj - mu_j)).sum() / (sd_i * sd_j))
    return contrast, homogeneity, energy, correlation


def hist_entropy_uniformity(vals: np.ndarray, n_bins: int = 32):
    if len(vals) < 10:
        return 0.0, 0.0
    hist, _ = np.histogram(vals, bins=n_bins, density=False)
    p = hist.astype(np.float64) / (hist.sum() + 1e-12)
    p_nz = p[p > 0]
    ent = float(-(p_nz * np.log2(p_nz)).sum())
    uni = float((p ** 2).sum())
    return ent, uni


def extract_features_v3(vol: np.ndarray):
    brain = vol > 0
    n_brain = int(brain.sum())
    if n_brain < 100:
        return None

    fg = vol[brain]
    p10, p25, p50, p75, p90, p95, p98, p99 = np.percentile(fg, [10, 25, 50, 75, 90, 95, 98, 99])
    mean_v, std_v = float(fg.mean()), float(fg.std() + 1e-8)

    z_vol = np.zeros_like(vol, dtype=np.float32)
    z_vol[brain] = (fg - mean_v) / std_v

    grad_mag = ndi.gaussian_gradient_magnitude(vol, sigma=1.0)
    log_15   = np.abs(ndi.gaussian_laplace(vol, sigma=1.5))

    asym_map = np.abs(vol - np.flip(vol, axis=0))
    asym_vals = asym_map[brain]
    asym_mean = float(asym_vals.mean())
    asym_p95  = float(np.percentile(asym_vals, 95))

    edt = ndi.distance_transform_edt(brain)
    edt_norm = edt / float(edt.max() + 1e-8)

    thr = max(0.65, float(p95))
    hi_mask = (vol >= thr) & brain
    hi_frac = float(hi_mask.sum() / n_brain)

    struct = ndi.generate_binary_structure(3, 3)
    lbl, n_comp = ndi.label(hi_mask, structure=struct)
    if n_comp > 0:
        raw_sizes = ndi.sum(hi_mask, lbl, range(1, n_comp + 1))
        valid_ids = np.where(raw_sizes >= 5)[0] + 1
        valid_sizes = np.sort(raw_sizes[valid_ids - 1])[::-1]
        lesion_mask = np.isin(lbl, valid_ids)
        n_components = int(len(valid_sizes))
        tot_valid = float(valid_sizes.sum() + 1e-8)
        largest_comp_frac = float(valid_sizes[0] / tot_valid) if len(valid_sizes) > 0 else 0.0
        top3_comp_frac    = float(valid_sizes[:3].sum() / tot_valid) if len(valid_sizes) > 0 else 0.0
        # Isolate the LARGEST connected component (the actual primary tumor!)
        main_id = int(np.argmax(raw_sizes) + 1)
        main_mask = (lbl == main_id)
    else:
        lesion_mask = np.zeros_like(hi_mask, dtype=bool)
        main_mask = lesion_mask
        n_components = 0
        largest_comp_frac = top3_comp_frac = 0.0

    lesion_vol = float(lesion_mask.sum())
    main_vol   = float(main_mask.sum())

    if main_vol >= 10:
        m_vals = vol[main_mask]
        m_ent, m_uni = hist_entropy_uniformity(m_vals)
        glcm_con, glcm_hom, glcm_ene, glcm_cor = glcm_3d_fast(vol, main_mask, n_bins=16)

        # PCA 3D shape eigenvalues (elongation & flatness)
        coords_m = np.argwhere(main_mask).astype(np.float64)
        coords_c = coords_m - coords_m.mean(axis=0)
        cov = np.cov(coords_c, rowvar=False)
        eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-8))[::-1]
        elongation = float(np.sqrt(eigvals[1] / eigvals[0]))
        flatness   = float(np.sqrt(eigvals[2] / eigvals[0]))

        # Margin sharpness: inner 1-vox rim vs outer 2-vox peritumoral shell
        eroded_m = ndi.binary_erosion(main_mask, iterations=1)
        inner_rim = main_mask & (~eroded_m)
        outer_shell = ndi.binary_dilation(main_mask, iterations=2) & (~main_mask) & brain
        inner_grad = float(grad_mag[inner_rim].mean()) if inner_rim.sum() > 0 else 0.0
        outer_grad = float(grad_mag[outer_shell].mean()) if outer_shell.sum() > 0 else 0.0
        margin_drop = float((vol[main_mask].mean() - (vol[outer_shell].mean() if outer_shell.sum() > 0 else 0.0)))
        margin_sharpness = float(inner_grad / (outer_grad + 1e-8))

        # Anatomical distances on the LARGEST component (much cleaner than whole hi_mask!)
        main_surf_mean = float(edt_norm[main_mask].mean())
        main_surf_min  = float(edt_norm[main_mask].min())
        c_norm = coords_m.mean(axis=0) / np.array(vol.shape, dtype=float)
        main_midline = float(abs(c_norm[0] - 0.5))
        main_si      = float(c_norm[2])
        main_ap      = float(c_norm[1])
        main_asym    = float(asym_map[main_mask].mean())
    else:
        m_ent = m_uni = glcm_con = glcm_hom = glcm_ene = glcm_cor = 0.0
        elongation = flatness = 1.0
        inner_grad = outer_grad = margin_drop = margin_sharpness = 0.0
        main_surf_mean = main_surf_min = main_midline = main_asym = 0.0
        main_si = main_ap = 0.5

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
        surface_to_vol = float(rim.sum() / (lesion_vol + 1e-8))
        lesion_log     = float(log_15[lesion_mask].mean())
        lesion_log_std = float(log_15[lesion_mask].std())
    else:
        l_mean = l_std = l_skew = l_z_mean = rim_core_ratio = surface_to_vol = lesion_log = lesion_log_std = 0.0

    return {
        "mean": mean_v, "std": std_v, "median": float(p50),
        "p10": float(p10), "p25": float(p25), "p75": float(p75),
        "p90": float(p90), "p95": float(p95), "p98": float(p98), "p99": float(p99),
        "iqr": float(p75 - p25), "skewness": float(skew(fg)), "kurtosis": float(kurtosis(fg)),
        "cv": float(std_v / (mean_v + 1e-8)),
        "hi_frac": hi_frac, "n_components": n_components,
        "lesion_vol_frac": float(lesion_vol / n_brain),
        "largest_comp_frac": largest_comp_frac, "top3_comp_frac": top3_comp_frac,
        "lesion_mean": l_mean, "lesion_std": l_std, "lesion_skewness": l_skew, "lesion_z_mean": l_z_mean,
        "rim_core_ratio": rim_core_ratio, "surface_to_vol": surface_to_vol,
        "lesion_log": lesion_log, "lesion_log_std": lesion_log_std,
        "asym_mean": asym_mean, "asym_p95": asym_p95, "main_asym": main_asym,
        # NEW v3 meningioma-specific literature features
        "main_entropy": m_ent, "main_uniformity": m_uni,
        "glcm_contrast": glcm_con, "glcm_homogeneity": glcm_hom,
        "glcm_energy": glcm_ene, "glcm_correlation": glcm_cor,
        "main_elongation": elongation, "main_flatness": flatness,
        "inner_grad": inner_grad, "outer_grad": outer_grad,
        "margin_drop": margin_drop, "margin_sharpness": margin_sharpness,
        # Brain-normalized largest-component anatomy
        "loc_main_surf_mean": main_surf_mean, "loc_main_surf_min": main_surf_min,
        "loc_main_midline": main_midline, "loc_main_si": main_si, "loc_main_ap": main_ap,
    }


def eval_models(df, feat_cols):
    X = df[feat_cols].values
    le = LabelEncoder()
    y = le.fit_transform(df["label"].values)
    classes = le.classes_

    rng = np.random.RandomState(RANDOM_STATE)
    test_idx = []
    for c_i in range(len(classes)):
        test_idx.extend(rng.choice(np.where(y == c_i)[0], size=TEST_PER_CLASS, replace=False))
    test_idx = np.array(sorted(test_idx))
    tr_mask = np.ones(len(y), dtype=bool)
    tr_mask[test_idx] = False

    X_train, y_train = X[tr_mask], y[tr_mask]
    X_test, y_test   = X[test_idx], y[test_idx]

    def make_models():
        return {
            "RF": RandomForestClassifier(n_estimators=600, max_depth=18, min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE),
            "ET": ExtraTreesClassifier(n_estimators=600, min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE),
            "GB": GradientBoostingClassifier(n_estimators=350, learning_rate=0.05, max_depth=4, min_samples_leaf=5, subsample=0.8, max_features="sqrt", random_state=RANDOM_STATE),
            "HistGB": HistGradientBoostingClassifier(max_iter=350, learning_rate=0.05, max_depth=6, min_samples_leaf=15, l2_regularization=1.0, early_stopping=False, random_state=RANDOM_STATE),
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
            clf.fit(Xtr, ytr, sample_weight=sw) if n in ("GB", "HistGB") else clf.fit(Xtr, ytr)
            scores[n].append(accuracy_score(yva, clf.predict(Xva)))
            probs[n] = clf.predict_proba(Xva)
        ens_p = 0.30 * probs["HistGB"] + 0.30 * probs["GB"] + 0.25 * probs["RF"] + 0.15 * probs["ET"]
        scores["Ensemble"].append(accuracy_score(yva, np.argmax(ens_p, axis=1)))

    print(f"\n--- V3 ROBUST ({len(feat_cols)} features | Train={len(y_train)} | Balanced Test={len(y_test)}) ---")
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
        clf.fit(Xtr_f, y_train, sample_weight=sw_f) if n in ("GB", "HistGB") else clf.fit(Xtr_f, y_train)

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
    print(f"\n>> WINNER: {best_n} | CV={best_cv:.4f} | Balanced Test Acc={t_acc:.4f}")
    print(classification_report(y_test, tp, target_names=classes, digits=2))
    print("Confusion Matrix:\n", confusion_matrix(y_test, tp))

    save_p = OUTPUT_DIR / "brain_tumor_classifier_6class_v3.pkl"
    joblib.dump({"winner": best_n, "models": models_f, "imputer": imp, "scaler": scl, "label_encoder": le, "feature_cols": feat_cols, "cv_accuracy": best_cv, "test_accuracy": t_acc}, save_p)
    print(f"\n[SAVED] {best_n} -> {save_p}")


def main():
    rows = []
    for label in CLASSES:
        files = sorted((NPZ_DIR / label).glob("*.npz"))
        if MAX_PER_CLASS is not None:
            files = files[:MAX_PER_CLASS]
        print(f"[{label.upper()}] {len(files)} cached npz files...")
        for f in tqdm(files, desc=label):
            feats = extract_features_v3(np.load(f)["volume"])
            if feats:
                feats["patient"] = f.stem
                feats["label"] = label
                rows.append(feats)

    df = pd.DataFrame(rows)
    csv_p = OUTPUT_DIR / "radiomic_features_6class_v3.csv"
    df.to_csv(csv_p, index=False)
    print(f"\nSaved {len(df)} rows -> {csv_p}")

    check_cols = ["main_entropy", "glcm_contrast", "glcm_homogeneity", "margin_sharpness", "main_elongation", "loc_main_surf_mean", "loc_main_si"]
    print("\nV3 Feature-Median Sanity Check:")
    print(df.groupby("label")[check_cols].median().round(4).to_string())

    feat_cols = [c for c in df.columns if c not in ("patient", "label")]
    eval_models(df, feat_cols)


if __name__ == "__main__":
    main()
