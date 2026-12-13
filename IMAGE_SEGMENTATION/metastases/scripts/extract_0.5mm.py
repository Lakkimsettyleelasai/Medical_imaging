import os
import random
from pathlib import Path
import numpy as np
import scipy.ndimage as ndi
from tqdm import tqdm

DATA_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/brain_mets/preprocessed_1mm")
OUT_BASE = Path("/home/23bq1a4293/Personal/project/seg_data/brain_mets/patches_05mm")

TRAIN_OUT = OUT_BASE / "train"
VAL_OUT   = OUT_BASE / "val"
TRAIN_OUT.mkdir(parents=True, exist_ok=True)
VAL_OUT.mkdir(parents=True, exist_ok=True)

# Use exact same 85/20 split (Seed 42)
all_files = sorted(list(DATA_DIR.glob("*.npz")))
random.seed(42)
random.shuffle(all_files)

train_files = all_files[:85]
val_files   = all_files[85:]
print(f"Cohort Partition: {len(train_files)} Train | {len(val_files)} Validation")

# Patch size at 1mm: 32x32x32 mm -> Resampled at 0.5mm: 64x64x64 voxels
BOX_R = 16  # radius = 16 mm (box size = 32 mm)


def extract_patient_patches(npz_path, save_dir, is_train=True):
    patient_id = npz_path.stem
    data = np.load(npz_path)
    image   = data["image"]    # (5, H, W, D)
    mask    = data["mask"]     # (H, W, D)
    centers = data["centers"]  # (N, 3)

    C, H, W, D = image.shape
    extracted_count = 0

    # -------------------------------------------------------------
    # 1. EXTRACT TUMOR PATCHES RESAMPLED TO 0.5mm (8x VOXEL DENSITY)
    # -------------------------------------------------------------
    for idx, center in enumerate(centers):
        cx, cy, cz = center

        # In training, add random jitter (+/- 4 mm) to make model robust
        if is_train:
            cx += random.randint(-4, 4)
            cy += random.randint(-4, 4)
            cz += random.randint(-4, 4)

        x1 = max(0, min(H - 2 * BOX_R, cx - BOX_R))
        y1 = max(0, min(W - 2 * BOX_R, cy - BOX_R))
        z1 = max(0, min(D - 2 * BOX_R, cz - BOX_R))
        x2, y2, z2 = x1 + 2 * BOX_R, y1 + 2 * BOX_R, z1 + 2 * BOX_R

        crop_img  = image[:, x1:x2, y1:y2, z1:z2]  # (5, 32, 32, 32)
        crop_mask = mask[x1:x2, y1:y2, z1:z2]      # (32, 32, 32)

        # Resample by factor of 2.0 to 0.5mm isotropic (64, 64, 64)
        # Order 1 (trilinear) for MRI, Order 0 (nearest) for ground truth
        resampled_channels = []
        for c in range(C):
            ch_resampled = ndi.zoom(crop_img[c], zoom=2.0, order=1)
            resampled_channels.append(ch_resampled)
        resampled_img = np.stack(resampled_channels, axis=0).astype(np.float32)

        resampled_mask = ndi.zoom(crop_mask, zoom=2.0, order=0).astype(np.uint8)

        patch_name = f"{patient_id}_lesion_{idx:03d}.npz"
        np.savez_compressed(
            save_dir / patch_name,
            image=resampled_img,   # (5, 64, 64, 64) at 0.5mm
            mask=resampled_mask     # (64, 64, 64) at 0.5mm
        )
        extracted_count += 1

    # -------------------------------------------------------------
    # 2. EXTRACT NEGATIVE VASCULAR CONTROLS (FALSE POSITIVE REJECTION)
    # -------------------------------------------------------------
    # Extract 2 background brain/vessel patches per patient
    num_neg = 2 if is_train else 1
    for n in range(num_neg):
        rx = random.randint(BOX_R, H - BOX_R)
        ry = random.randint(BOX_R, W - BOX_R)
        rz = random.randint(BOX_R, D - BOX_R)

        neg_mask = mask[rx-BOX_R:rx+BOX_R, ry-BOX_R:ry+BOX_R, rz-BOX_R:rz+BOX_R]
        # Only take if completely free of tumor
        if neg_mask.sum() == 0:
            neg_img = image[:, rx-BOX_R:rx+BOX_R, ry-BOX_R:ry+BOX_R, rz-BOX_R:rz+BOX_R]
            neg_channels = [ndi.zoom(neg_img[c], zoom=2.0, order=1) for c in range(C)]
            neg_res_img = np.stack(neg_channels, axis=0).astype(np.float32)
            neg_res_mask = np.zeros((2 * BOX_R * 2, 2 * BOX_R * 2, 2 * BOX_R * 2), dtype=np.uint8)

            np.savez_compressed(
                save_dir / f"{patient_id}_neg_{n:02d}.npz",
                image=neg_res_img,
                mask=neg_res_mask
            )
            extracted_count += 1

    return extracted_count


print("Extracting 0.5mm Training Patches...")
train_count = sum(extract_patient_patches(f, TRAIN_OUT, is_train=True) for f in tqdm(train_files))

print("Extracting 0.5mm Validation Patches...")
val_count = sum(extract_patient_patches(f, VAL_OUT, is_train=False) for f in tqdm(val_files))

print("\n" + "="*50)
print("     0.5mm SUB-VOXEL DATASET COMPLETE")
print("="*50)
print(f"Total 0.5mm Training Patches   : {train_count}")
print(f"Total 0.5mm Validation Patches : {val_count}")
print(f"Saved into: {OUT_BASE.resolve()}")
print("="*50)