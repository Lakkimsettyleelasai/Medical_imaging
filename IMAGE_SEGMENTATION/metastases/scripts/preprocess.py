import os
import glob
from pathlib import Path
import numpy as np
import nibabel as nib
import scipy.ndimage as ndi
from tqdm import tqdm

# ==============================================================================
# WHERE FILES LIVE AND WHERE PROCESSED FILES WILL GO
# ==============================================================================
RAW_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/brain_mets/train")
OUT_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/brain_mets/preprocessed_1mm")
OUT_DIR.mkdir(parents=True, exist_ok=True)

patient_dirs = sorted([d for d in RAW_DIR.iterdir() if d.is_dir()])
print(f"Total patient folders found: {len(patient_dirs)}")


def preprocess_patient(p_dir):
    """
    This function takes one patient folder and cleans up all its MRI scans 
    so the AI can learn from them easily.
    """
    patient_id = p_dir.name
    
    # -------------------------------------------------------------------------
    # STEP 1: FIND ALL 4 BRAIN PICTURES AND THE DOCTOR'S ANSWER MASK
    # Why? Like putting on 4 different colored glasses. Each MRI sequence 
    # shows something different (water, fat, or glowing blood). We need all of them.
    # -------------------------------------------------------------------------
    paths = {
        "bravo": p_dir / "bravo.nii",
        "t1_gd": p_dir / "t1_gd.nii",
        "t1_pre": p_dir / "t1_pre.nii",
        "flair": p_dir / "flair.nii",
        "seg": p_dir / "seg.nii"
    }
    
    # If any file is missing, we cannot make our full set, so we skip it.
    for key, fpath in paths.items():
        if not fpath.exists():
            print(f"Skipping {patient_id}: missing {key}")
            return None

    # Load the files from disk
    nii_bravo = nib.load(paths["bravo"])
    nii_t1gd  = nib.load(paths["t1_gd"])
    nii_t1pre = nib.load(paths["t1_pre"])
    nii_flair = nib.load(paths["flair"])
    nii_seg   = nib.load(paths["seg"])

    # -------------------------------------------------------------------------
    # STEP 2: MAKE SURE ALL PICTURES FACE THE EXACT SAME WAY (RAS AXES)
    # Why? If one picture is upside down or flipped left-to-right, the AI gets 
    # very confused. This step turns all pictures so the nose points up and 
    # ears point to the sides.
    # -------------------------------------------------------------------------
    nii_bravo = nib.as_closest_canonical(nii_bravo)
    nii_t1gd  = nib.as_closest_canonical(nii_t1gd)
    nii_t1pre = nib.as_closest_canonical(nii_t1pre)
    nii_flair = nib.as_closest_canonical(nii_flair)
    nii_seg   = nib.as_closest_canonical(nii_seg)

    # Convert the 3D pictures into numbers (arrays)
    arr_bravo = nii_bravo.get_fdata().astype(np.float32)
    arr_t1gd  = nii_t1gd.get_fdata().astype(np.float32)
    arr_t1pre = nii_t1pre.get_fdata().astype(np.float32)
    arr_flair = nii_flair.get_fdata().astype(np.float32)
    
    # 1 means cancer spot, 0 means clean brain
    arr_seg   = (nii_seg.get_fdata() > 0).astype(np.uint8)

    # -------------------------------------------------------------------------
    # STEP 3: MAKE THE 5TH MAGIC PICTURE (SUBTRACTION: AFTER minus BEFORE)
    # Why? Like playing 'spot the difference'. Normal fat and bone look bright 
    # even before medicine is injected. When we subtract the BEFORE picture 
    # from the AFTER picture, only the real tumor lights up like a lightbulb.
    # -------------------------------------------------------------------------
    arr_sub = np.maximum(0.0, arr_bravo - arr_t1pre)

    # -------------------------------------------------------------------------
    # STEP 4: CUT AWAY EMPTY BLACK AIR AROUND THE HEAD (TIGHT BOUNDING BOX)
    # Why? Like cutting out a face from a photo and throwing away the empty 
    # background paper. We do not want our computer wasting time and GPU memory 
    # on empty black air where no brain exists.
    # -------------------------------------------------------------------------
    brain_mask = (arr_bravo > 0) | (arr_t1gd > 0) | (arr_flair > 0)
    
    # Find the edges of where the head actually starts and ends
    nonzero_coords = np.argwhere(brain_mask)
    if len(nonzero_coords) == 0:
        return None
        
    min_x, min_y, min_z = nonzero_coords.min(axis=0)
    max_x, max_y, max_z = nonzero_coords.max(axis=0) + 1

    # Add a small 4-pixel border so we don't accidentally cut the skull edge
    pad = 4
    min_x = max(0, min_x - pad)
    min_y = max(0, min_y - pad)
    min_z = max(0, min_z - pad)
    max_x = min(arr_bravo.shape[0], max_x + pad)
    max_y = min(arr_bravo.shape[1], max_y + pad)
    max_z = min(arr_bravo.shape[2], max_z + pad)

    # Crop all 5 pictures and the mask to this exact head box
    c_bravo = arr_bravo[min_x:max_x, min_y:max_y, min_z:max_z]
    c_t1gd  = arr_t1gd[min_x:max_x, min_y:max_y, min_z:max_z]
    c_t1pre = arr_t1pre[min_x:max_x, min_y:max_y, min_z:max_z]
    c_flair = arr_flair[min_x:max_x, min_y:max_y, min_z:max_z]
    c_sub   = arr_sub[min_x:max_x, min_y:max_y, min_z:max_z]
    c_seg   = arr_seg[min_x:max_x, min_y:max_y, min_z:max_z]

    # -------------------------------------------------------------------------
    # STEP 5: FIX THE BRIGHTNESS (Z-SCORE NORMALIZATION)
    # Why? Different hospitals use different camera brightness. If one photo is 
    # super bright and another is dim, the AI thinks they are different diseases. 
    # We turn the dimmer switch so the brain tissue in every scan has a mean of 0 
    # and a spread of 1.
    # -------------------------------------------------------------------------
    def normalize_channel(img):
        # Look only at actual brain voxels, ignore black background
        fg = img[img > 0]
        if len(fg) == 0:
            return img
        # Clip crazy blinding white glare pixels (top 0.5% outliers)
        p99_5 = np.percentile(fg, 99.5)
        img_clipped = np.clip(img, 0, p99_5)
        
        # Recalculate mean and standard deviation on clipped brain
        fg_clipped = img_clipped[img_clipped > 0]
        mean = fg_clipped.mean()
        std = fg_clipped.std() + 1e-8
        
        # Center at 0 and scale spread to 1
        normed = (img_clipped - mean) / std
        # Keep background at 0 so it doesn't become random noise
        normed[img == 0] = 0.0
        return normed

    n_bravo = normalize_channel(c_bravo)
    n_t1gd  = normalize_channel(c_t1gd)
    n_t1pre = normalize_channel(c_t1pre)
    n_flair = normalize_channel(c_flair)
    n_sub   = normalize_channel(c_sub)

    # Stack all 5 pictures into a single multi-channel sandwich (5, H, W, D)
    volume_5ch = np.stack([n_bravo, n_t1gd, n_t1pre, n_flair, n_sub], axis=0).astype(np.float32)

    # -------------------------------------------------------------------------
    # STEP 6: MAKE A TREASURE MAP OF WHERE THE TINY SPOTS LIVE
    # Why? 72% of the tumors are smaller than 5 mm. The brain is huge and tumors 
    # are tiny. If we don't save their exact coordinates, the AI training loop 
    # will crop random empty brain 99.98% of the time and miss the tumors completely.
    # -------------------------------------------------------------------------
    # Group connected tumor voxels into separate numbered spots
    struct = ndi.generate_binary_structure(3, 3)
    labeled, num_features = ndi.label(c_seg, structure=struct)
    
    lesion_centers = []
    if num_features > 0:
        for lesion_id in range(1, num_features + 1):
            lesion_voxels = np.argwhere(labeled == lesion_id)
            # Ignore single stray noise pixels smaller than 3 voxels
            if len(lesion_voxels) >= 3:
                # Find the middle point (center) of this specific tumor spot
                center = lesion_voxels.mean(axis=0).astype(np.int32)
                lesion_centers.append(center)
                
    lesion_centers = np.array(lesion_centers, dtype=np.int32)

    # -------------------------------------------------------------------------
    # STEP 7: SAVE EVERYTHING IN ONE FAST COMPACT BOX (.npz)
    # Why? Reading raw .nii files during training is slow. Storing the ready-to-use 
    # numbers in a compressed box lets the GPU load data in milliseconds.
    # -------------------------------------------------------------------------
    out_file = OUT_DIR / f"{patient_id}.npz"
    np.savez_compressed(
        out_file,
        image=volume_5ch,              # Shape: (5, H, W, D)
        mask=c_seg.astype(np.uint8),    # Shape: (H, W, D)
        centers=lesion_centers          # Shape: (N, 3) coordinates of all spots
    )
    return patient_id


# ==============================================================================
# RUN PREPROCESSING ON THE WHOLE COHORT
# ==============================================================================
print("Starting cohort preprocessing...")
processed_count = 0

for p_dir in tqdm(patient_dirs, desc="Processing Patients"):
    res = preprocess_patient(p_dir)
    if res is not None:
        processed_count += 1

print(f"\nCompleted! Successfully processed and saved {processed_count} / {len(patient_dirs)} patients into:")
print(f"  {OUT_DIR.resolve()}")