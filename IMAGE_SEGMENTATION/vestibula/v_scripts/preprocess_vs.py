from pathlib import Path
import numpy as np
import nibabel as nib
import scipy.ndimage as ndi
from tqdm import tqdm

SRC_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/vestibular_schwannoma/training_source")
OUT_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/vestibular_schwannoma/preprocessed_05x10")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SPACING = np.array([0.5, 0.5, 1.0], dtype=np.float32)

imgs = sorted(SRC_DIR.glob("*_ceT1.nii.gz"))
print(f"Preprocessing {len(imgs)} CrossMoDA 2022 patients -> {TARGET_SPACING} mm ...")

for ip in tqdm(imgs, desc="Preprocessing VS"):
    pid = ip.name.replace("_ceT1.nii.gz", "")
    out_p = OUT_DIR / f"{pid}.npz"
    if out_p.exists():
        continue
    lp = SRC_DIR / f"{pid}_Label.nii.gz"
    if not lp.exists():
        continue

    ni = nib.as_closest_canonical(nib.load(str(ip)))
    nl = nib.as_closest_canonical(nib.load(str(lp)))
    orig_sp = np.array(ni.header.get_zooms()[:3], dtype=np.float32)
    scale = orig_sp / TARGET_SPACING

    img = ni.get_fdata(dtype=np.float32)
    lbl = np.rint(nl.get_fdata()).astype(np.uint8)

    if not np.allclose(scale, 1.0, atol=0.05):
        img = ndi.zoom(img, scale, order=1).astype(np.float32)
        lbl = ndi.zoom(lbl, scale, order=0).astype(np.uint8)

    # Non-zero percentile clip + z-score normalization
    fg = img > 0
    if np.any(fg):
        p_low, p_high = np.percentile(img[fg], [0.5, 99.5])
        img = np.clip(img, p_low, p_high)
        mean, std = img[fg].mean(), img[fg].std() + 1e-8
        img = (img - mean) / std
        img[~fg] = 0.0

    # Pre-index Tumor & Cochlea coordinates for smart patch sampling
    vs_coords = np.argwhere(lbl == 1)
    co_coords = np.argwhere(lbl == 2)
    vs_center = vs_coords.mean(axis=0).astype(np.int32) if len(vs_coords) > 0 else np.array(img.shape) // 2
    co_center = co_coords.mean(axis=0).astype(np.int32) if len(co_coords) > 0 else vs_center

    np.savez_compressed(
        out_p,
        image=img.astype(np.float16),
        mask=lbl.astype(np.uint8),
        vs_center=vs_center,
        co_center=co_center,
    )

print(f"\n[DONE] Saved {len(list(OUT_DIR.glob('*.npz')))} files to {OUT_DIR}")