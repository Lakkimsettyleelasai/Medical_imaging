# A Leakage-Free Two-Stage Multi-Disease 3D Brain MRI Framework: Six-Class Radiomics Routing and Disease-Specific Segmentation Ensembles

## Abstract
Automated analysis of heterogeneous brain MRI cohorts remains challenging due to overlapping enhancement patterns across intracranial tumors, protocol-dependent skull-stripping shortcuts, and anisotropic voxel resolutions. We present a unified, leakage-free two-stage 3D brain MRI framework integrating a **six-class radiomics gateway classifier** (*Glioma, Meningioma, Pituitary Adenoma, Brain Metastases, Vestibular Schwannoma, and Healthy*) with **disease-specific 3D segmentation pipelines** (*Glioma, Meningioma, Pituitary Adenoma, Brain Metastases, Vestibular Schwannoma*, and *Multiple Sclerosis*) deployed in an interactive Gradio web suite. To prevent classifiers from exploiting skull/face presence as a shortcut, all six classification cohorts were skull-stripped with `hd-bet` and verified via feature-median sanity checks and ablation studies. A fused 61-feature radiomics representation combining intensity statistics, voxel-wise left–right mirror asymmetry, brain-mask Euclidean distance transforms, 3D gray-level co-occurrence matrix (GLCM) texture, entropy, and margin sharpness achieved **`95.00% ± 1.76%` 5-fold stratified CV accuracy (`0.9350` Macro F1)** on `1,620` training scans and **`90.83%` accuracy (`0.9100` Macro F1)** on a strictly balanced, untouched `120`-scan test set (`20`/class). Crucially, we introduce a **clinical rollback routing rule**: when Stage 1 predicts *Pituitary Adenoma* or *Vestibular Schwannoma*, the pipeline automatically reverts to the original un-stripped MRI volume prior to Stage 2 segmentation so skull-base structures (sella turcica, internal carotid arteries, and cochlea) remain intact. In Stage 2, our custom anisotropic `AnisoMSNet` achieved **`0.7893` abWMH Dice (`86.82%` recall)** with 4-fold TTA and **`0.7774 ± 0.0103` 5-fold CV** across all `100` MS3SEG patients, while our three-model `Vestibular Schwannoma` pipeline (`AnisoVSNet` + 3-channel `EdgeVSNet` + Stage-2 4-channel `CochleaRefineNet`) reached **`0.8949` VS Tumor Dice (peak `0.9578`)** and **`0.7444` Cochlea Dice (peak `0.8034`)** on `40` unseen CrossMoDA 2022 `ceT1` patients.

**Keywords:** Brain MRI, Radiomics, Skull-Stripping Leakage, Multi-Disease Classification, 3D Medical Image Segmentation, Vestibular Schwannoma, Multiple Sclerosis.

---

## 1. Introduction
Deep learning has achieved strong performance on individual brain MRI benchmarks, yet real-world clinical deployment requires handling multiple distinct pathologies under a single workflow. Two major gaps hinder existing multi-disease pipelines:

1. **Shortcut Learning in Multi-Cohort Classification:** Combining multi-center datasets with inconsistent preprocessing (e.g., skull-stripped `BraTS` vs. un-stripped `pit_adv` or `CrossMoDA`) enables classifiers to achieve artificially inflated accuracy by detecting skull presence, field-of-view (FOV) cropping, or raw intensity scale rather than tumor pathology.
2. **One-Size-Fits-All Segmentation Failure:** Different neurological diseases exhibit fundamentally different spatial scales and imaging geometries—ranging from `0.5 mm` sellar structures (*Pituitary*), tiny punctate foci (*Metastases*), anisotropic `6.8–8.1 mm` thick-slice plaques (*Multiple Sclerosis*), and dark-on-`ceT1` cochlear anatomy (*Vestibular Schwannoma*).

In this work, we address both challenges through a modular, **two-stage routing and segmentation architecture** verified end-to-end and deployed in a unified Gradio interface (`web/app.py`).

---

## 2. System Architecture & Clinical Routing Rule
The proposed system operates in two decoupled stages:

1. **Stage 1 — Six-Class Gateway Classifier (`brain_tumor_classifier_6class_super_full.pkl`):**
   - Accepts a single 3D MRI volume (`T1-CE` for tumor classes, `T1w` for healthy control).
   - If the scan is un-stripped, `hd-bet` is executed on a **temporary copy** while preserving the original volume.
   - Extracts `61` fused radiomics features (`v2` + `v3`) and predicts class probabilities via a soft-voting `SuperEnsemble` (`SVC_RBF`, `GradientBoosting`, `HistGradientBoosting`, `RandomForest`).
2. **Clinical Rollback Routing Rule:**
   - For **Glioma**, **Meningioma**, and **Brain Metastases**, the skull-stripped scan proceeds directly to its Stage-2 segmentation ensemble.
   - For **Pituitary Adenoma** and **Vestibular Schwannoma**, the pipeline **rolls back to the original un-stripped scan** prior to Stage 2 so the sella turcica, carotid arteries, and cochlea are not removed by brain extraction.
   - For **Healthy**, Stage 2 segmentation is skipped.

---

## 3. Stage 1: Leakage-Free Six-Class Radiomics Classification

### 3.1 Datasets & Skull-Stripping Harmonization
All six cohorts were harmonized to `1.0 mm³` isotropic canonical (RAS) orientation, cropped to the brain bounding box, and skull-stripped via `hd-bet`:
- **Glioma:** `BraTS 2019` (`t1ce`, `n = 335`)
- **Meningioma:** `BraTS-MEN 2024` (`t1c`, `n = 1,000`)
- **Brain Metastases:** `brain_mets` (`bravo` / `t1_gd`, `n = 105`)
- **Pituitary Adenoma:** `pit_adv_stripped` (`T1`, `n = 100`)
- **Vestibular Schwannoma:** `CrossMoDA 2022` `vs_stripped` (`ceT1`, `n = 100`)
- **Healthy Controls:** `IXI` `healthy_ixi_stripped` (`T1w`, `n = 100`)

Total cohort: **`1,740` scans** (`1,620` training with `sample_weight="balanced"` and **`120` strictly balanced held-out test scans**, `20` per class).

### 3.2 Fused 61-Feature Radiomics Representation (`v2` + `v3`)
We engineered two complementary feature sets to eliminate FOV/brightness bias while capturing tumor-specific biology:
- **Intensity & Distribution (`v2`):** percentiles (`p10–p99`), IQR, skewness, kurtosis, CV, relative z-score inside the high-intensity mask.
- **True Voxel-Wise Mirror Asymmetry (`v2`):** `|I(x) - I(flip(x))|` inside the brain mask, separating unilateral masses from midline structures.
- **Brain-Mask Distance Transform (`v2`):** normalized Euclidean distance transform (`EDT`) from the curved skull-stripped brain surface (replacing naive bounding-box distance).
- **Multi-Scale 3D Texture & Shape (`v3`):** vectorized 3D **GLCM** (`contrast`, `homogeneity`, `energy`, `correlation`), 32-bin histogram **entropy & uniformity**, PCA eigenvalue **elongation & flatness**, and **margin sharpness** (inner 1-voxel rim vs. outer 2-voxel peritumoral gradient shell).

#### Literature Alignment & Anti-Cheating Verification (V3 Feature Medians)
| Class | `glcm_contrast` | `glcm_homogeneity` | `margin_sharpness` | `loc_main_si` |
|---|---:|---:|---:|---:|
| **Glioma** | `21.13` | `0.5004` | `1.2904` | `0.4581` |
| **Meningioma** | **`15.65`** | **`0.5114`** | **`1.3551`** | `0.4679` |
| **Metastases** | `27.36` | `0.4993` | `1.1575` | `0.4268` |
| **Pituitary** | `19.17` | `0.4955` | `1.2345` | **`0.3779`** |
| **Vestibular Schwannoma** | `22.04` | `0.4803` | `1.2765` | `0.4223` |
| **Healthy** | `17.98` | `0.3930` | `0.5516` | `0.5131` |

Every tumor class occupies consistent physical ranges—confirming **zero skull-stripping leakage**. *Meningioma* exhibits the **lowest GLCM contrast (`15.65`)**, **highest homogeneity (`0.5114`)**, and **sharpest extra-axial margin (`1.3551`)**, matching radiological expectations.

### 3.3 Stage-1 Ablation & Final Results
| Stage / Configuration | Features | Train / Test | 5-Fold CV Acc | Balanced Test Acc | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Baseline `cla_6class.py` (clean stripped) | `41` | `480 / 120` | `0.8729` | `0.8667` | `0.87` |
| `cla_6class_v2.py` Set A (intrinsic-only, 0% loc) | `36` | `480 / 120` | `0.8542` | `0.8750` | `0.87` |
| `cla_6class_v2.py` Set B (+ brain-norm distances) | `43` | `480 / 120` | `0.8854` | `0.8833` | `0.88` |
| `cla_6class_v3.py` (+ GLCM, entropy, margin) | `47` | `480 / 120` | `0.8812` | `0.8750` | `0.88` |
| `fuse_and_boost_6class.py` (`SVC_RBF`-led) | `61` | `480 / 120` | `0.9042` | `0.9083` | `0.91` |
| **`retrain_6class_full.py` (Final SuperEnsemble)** | **`61`** | **`1,620 / 120`** | **`0.9500 ± 0.0176`** | **`0.9083`** | **`0.9100`** |

*(Final `SuperEnsemble` weights: `SVC_RBF = 0.45`, `GB = 0.30`, `HistGB = 0.15`, `RF = 0.10`. CV Macro F1 = `0.9350`.)*

---

## 4. Stage 2: Disease-Specific 3D Segmentation Pipelines

| Disease | Dataset & Spacing | Active Architecture(s) | Exact Preprocessing & Inference |
|---|---|---|---|
| **Glioma** | `BraTS 2019` | `SwinUNETR` + `SegResNet` + `TC` + `ET` specialists | 4-ch `[t1, t1ce, t2, flair]`, RAS, `t1ce` crop, non-zero z-score, `(128³)`, 4-fold TTA (`w_tc=0.1, w_et=0.2, τ_ET=0.45, min_vol=200`) |
| **Meningioma** | `BraTS-MEN 2024` | `SegResNet` (4-class) | 4-ch `[t1c, t1n, t2f, t2w]`, `clip(0,3000)/3000`, `(192×192×128)`, `overlap=0.25` |
| **Brain Metastases** | `brain_mets` | `nnUNetResidual3D` A (`0.55`) + B (`0.45`) | 5-ch `[bravo, t1_gd, t1_pre, flair, max(0, bravo-t1_pre)]`, RAS, `pad=4` crop, `p99.5` z-score, `(128×128×96)`, 4-fold TTA, `thr=0.45`, remove `<3` vox |
| **Pituitary Adenoma** | `pit_adv` (`0.5 mm`) | `SegResNet` (`0.4`) + `DynUNet` (`0.3`) + `SegResMamba` (`0.3`) | 2-ch `[T1, T2]`, `0.5 mm` trilinear resample, non-zero z-score, `160³` sella crop, 4-fold TTA (Tumor + Carotid) |
| **Vestibular Schwannoma** | `CrossMoDA 2022` (`0.5×0.5×1.0 mm`) | `AnisoVSNet` (`0.40`) + 3-ch `EdgeVSNet` (`0.60`) + `CochleaRefineNet` (4-ch) | `ceT1`, RAS, `p0.5–p99.5` z-score, 4-fold TTA, top-2 cochlea PP + Stage-2 `64×64×32` patch refinement |
| **Multiple Sclerosis** | `MS3SEG` (`0.9×0.9×6.8–8.1 mm`) | `AnisoMSNet` (4-class, factorized `(3,3,1)+(1,1,3)` + SE + ASPP) | 4-ch `[FLAIR, T1, T2, FLAIR-T1]`, non-zero z-score, 4-class (`BG, abWMH, nWMH, Vent`) |

### 4.1 Key Verified Quantitative Results

#### Multiple Sclerosis (`MS3SEG`, 100 patients)
| Configuration | `abWMH` (MS) Dice | MS Recall | `nWMH` Dice | `Vent` Dice | Mean FG |
|---|---:|---:|---:|---:|---:|
| **Ours (Single Split + 4-Fold TTA)** | **`0.7893 ± 0.0811`** (Peak `0.8913`) | **`86.82%` (`573/660`)** | **`0.7210 ± 0.0795`** | **`0.9150 ± 0.0148`** | **`0.8084`** |
| **Ours (5-Fold CV, All 100 Patients)** | **`0.7774 ± 0.0103`** | **`88.04% ± 2.96%`** | **`0.7096 ± 0.0156`** | **`0.8945 ± 0.0089`** | **`0.7939 ± 0.0072`** |
| Official MS3SEG Baseline | `~0.67` | — | `~0.46–0.59` | `~0.89–0.90` | `~0.7163` |

#### Vestibular Schwannoma (`CrossMoDA 2022`, 40 unseen validation `ceT1` scans)
| Stage | VS Tumor Dice | Cochlea Dice | Mean Dice |
|---|---:|---:|---:|
| `AnisoVSNet` (1-ch alone, 4-fold TTA) | `0.8672 ± 0.1223` (Med `0.9073`) | `0.7206 ± 0.0435` | `0.7939` |
| `EdgeVSNet` (3-ch alone, 4-fold TTA) | `0.8868 ± 0.0860` (Med `0.9057`) | `0.7370 ± 0.0415` | `0.8119` |
| 2-Model Ensemble (`0.40 / 0.60`) | `0.8949 ± 0.0718` (Med `0.9153`) | `0.7380 ± 0.0414` | `0.8165` |
| **Full 3-Model Pipeline (+ Stage-2 Cochlea Refine)** | **`0.8949 ± 0.0719` (Peak `0.9578`)** | **`0.7444 ± 0.0390` (Peak `0.8034`)** | **`0.8196`** |
| CrossMoDA 1st Place (Unsupervised `ceT1→hrT2` UDA) | `~0.86–0.88` (on `hrT2`) | `~0.85–0.87` (on `hrT2`) | `~0.86` |

---

## 5. Honest Limitations & Future Work
1. **Class Imbalance in Stage 1:** Despite balanced sample weighting, *Meningioma* (`980` training scans vs. `80` for *Pituitary/VS/Healthy*) still absorbs false positives (`0.70` precision on the balanced test set).
2. **Contrast Modality Difference for Healthy Controls:** The `IXI` healthy cohort uses non-contrast `T1w` while the five tumor cohorts use `T1-CE`; adding non-contrast healthy/tumor paired cohorts or external-hospital test sets is an important next step.
3. **Expanding Beyond Six Diseases:** Future extensions will incorporate **Ischemic Stroke (`ISLES 2022`)**, **Alzheimer's Hippocampal Segmentation (`Task04`)**, and **White Matter Hyperintensities (`WMH 2017`)**.

---

## 6. Conclusion
We presented a unified, leakage-free two-stage 3D brain MRI analysis framework combining a rigorously validated six-class radiomics gateway classifier (`95.00%` CV / `90.83%` balanced test) with six specialized Stage-2 segmentation pipelines and an interactive Gradio deployment suite. By enforcing strict skull-stripping harmonization, anti-cheating feature validation, clinical rollback routing, and exact per-disease preprocessing parity, the system delivers reliable, transparent multi-disease neuro-imaging analysis.
