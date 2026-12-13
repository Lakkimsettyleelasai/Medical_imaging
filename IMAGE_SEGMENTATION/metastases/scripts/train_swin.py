import os
import random
import time
from pathlib import Path
import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from monai.networks.nets import SwinUNETR
from monai.losses import DiceFocalLoss
from monai.inferers import sliding_window_inference
from tqdm import tqdm

# ==============================================================================
# 1. HARDWARE BINDING & CONFIGURATION
# ==============================================================================
device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
torch.cuda.set_device(device)
torch.cuda.empty_cache()

BASE_DIR  = Path("/home/23bq1a4293/Personal/project/seg_data/brain_mets")
DATA_DIR  = BASE_DIR / "preprocessed_1mm"
MODEL_DIR = Path("/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/metastases/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CKPT_OUT  = MODEL_DIR / "best_swinunetr_3d.pth"

PATCH_SIZE    = (96, 96, 96)
BATCH_SIZE    = 2
NUM_EPOCHS    = 100
LEARNING_RATE = 2e-4
WEIGHT_DECAY  = 1e-5
VAL_INTERVAL  = 5

print(f"Target Device: {device} | Output Checkpoint: {CKPT_OUT}")

# ==============================================================================
# 2. DATASET SPLIT & IN-MEMORY CACHING
# ==============================================================================
all_files = sorted(list(DATA_DIR.glob("Mets_*.npz")))
train_files = all_files[:85]
val_files   = all_files[85:]

print(f"Total Cohort: {len(all_files)} | Training: {len(train_files)} | Validation: {len(val_files)}")


class BrainMetsSwinDataset(Dataset):
    def __init__(self, file_paths, patch_size=(96, 96, 96), samples_per_epoch=400):
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.volumes = []
        self.punctate_pool = []
        self.macro_pool = []
        self.bg_pool = []

        print("Pre-loading training cases into host RAM and indexing lesion coordinates...")
        for idx, f in enumerate(tqdm(file_paths, desc="Caching Volumes")):
            data = np.load(f)
            img = data["image"]  # (5, H, W, D)
            gt  = data["mask"] if "mask" in data else data["label"]  # (H, W, D)
            
            self.volumes.append({"image": img, "mask": gt})
            
            # Map connected components
            lbl_map, num_feats = ndi.label(gt)
            for l in range(1, num_feats + 1):
                lesion = (lbl_map == l)
                sz = lesion.sum()
                coords = np.argwhere(lesion)
                center = coords.mean(axis=0).astype(int)
                
                if sz < 65:  # Punctate micro-metastasis (< 5 mm diameter)
                    self.punctate_pool.append((idx, center))
                else:        # Macro-metastasis
                    self.macro_pool.append((idx, center))
                    
            # Pre-index non-empty brain parenchyma points for background sampling
            brain_mask = (img[0] > -1.0) & (gt == 0)
            brain_coords = np.argwhere(brain_mask)
            if len(brain_coords) > 0:
                selected_bg = brain_coords[np.random.choice(len(brain_coords), size=10, replace=False)]
                for bg_c in selected_bg:
                    self.bg_pool.append((idx, bg_c))

        print(f"  Indexed: {len(self.punctate_pool)} Punctate Targets | {len(self.macro_pool)} Macro Targets")

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, _):
        # Sampling Strategy: 70% Punctate, 20% Macro, 10% Background
        p = random.random()
        if p < 0.70 and len(self.punctate_pool) > 0:
            vol_idx, center = random.choice(self.punctate_pool)
        elif p < 0.90 and len(self.macro_pool) > 0:
            vol_idx, center = random.choice(self.macro_pool)
        elif len(self.bg_pool) > 0:
            vol_idx, center = random.choice(self.bg_pool)
        else:
            vol_idx = random.randint(0, len(self.volumes) - 1)
            center = [s // 2 for s in self.volumes[vol_idx]["mask"].shape]

        vol = self.volumes[vol_idx]
        img = vol["image"]
        mask = vol["mask"]
        _, H, W, D = img.shape
        ph, pw, pd = self.patch_size

        # Jitter crop center by +/- 12 voxels
        cx = int(np.clip(center[0] + random.randint(-12, 12), ph // 2, max(ph // 2, H - ph // 2)))
        cy = int(np.clip(center[1] + random.randint(-12, 12), pw // 2, max(pw // 2, W - pw // 2)))
        cz = int(np.clip(center[2] + random.randint(-12, 12), pd // 2, max(pd // 2, D - pd // 2)))

        sx, ex = cx - ph // 2, cx + ph // 2
        sy, ey = cy - pw // 2, cy + pw // 2
        sz, ez = cz - pd // 2, cz + pd // 2

        img_patch = img[:, sx:ex, sy:ey, sz:ez].copy()
        mask_patch = mask[sx:ex, sy:ey, sz:ez].copy()

        # Spatial data augmentations (flips along spatial dims)
        if random.random() > 0.5:
            img_patch = np.flip(img_patch, axis=1).copy()
            mask_patch = np.flip(mask_patch, axis=0).copy()
        if random.random() > 0.5:
            img_patch = np.flip(img_patch, axis=2).copy()
            mask_patch = np.flip(mask_patch, axis=1).copy()
        if random.random() > 0.5:
            img_patch = np.flip(img_patch, axis=3).copy()
            mask_patch = np.flip(mask_patch, axis=2).copy()

        return (
            torch.from_numpy(img_patch).float(),
            torch.from_numpy(mask_patch).float().unsqueeze(0)
        )


train_dataset = BrainMetsSwinDataset(train_files, patch_size=PATCH_SIZE, samples_per_epoch=400)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

# Pre-load validation cohort into memory
val_cache = []
for vf in val_files:
    d = np.load(vf)
    v_img = torch.from_numpy(d["image"]).unsqueeze(0)
    v_gt  = d["mask"] if "mask" in d else d["label"]
    val_cache.append((vf.stem, v_img, v_gt))

# ==============================================================================
# 3. SWINUNETR 3D ARCHITECTURE (MONAI >= 1.5 Compatible)
# ==============================================================================
print("Initializing 3D SwinUNETR with Shifted-Window Attention...")
model = SwinUNETR(
    in_channels=5,
    out_channels=1,
    feature_size=48,
    use_checkpoint=True,
    spatial_dims=3,
).to(device)

loss_fn = DiceFocalLoss(
    sigmoid=True,
    gamma=2.0,
    lambda_dice=1.0,
    lambda_focal=1.0
)

optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

# ==============================================================================
# 4. TRAINING & VALIDATION LOOP
# ==============================================================================
best_val_dice = 0.0

print("\n" + "=" * 70)
print("STARTING SWINUNETR 3D TRAINING (100 EPOCHS)")
print("=" * 70)

for epoch in range(1, NUM_EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    start_t = time.time()

    for images, masks in train_loader:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, masks)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        epoch_loss += loss.item()

    scheduler.step()
    epoch_loss /= len(train_loader)
    elapsed = time.time() - start_t

    print(f"Epoch {epoch:03d}/{NUM_EPOCHS:03d} | Loss: {epoch_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f} | Time: {elapsed:.1f}s")

    # Run validation every VAL_INTERVAL epochs
    if epoch % VAL_INTERVAL == 0 or epoch == NUM_EPOCHS:
        model.eval()
        val_dices = []
        
        with torch.no_grad():
            for pid, v_img, v_gt in val_cache:
                v_img = v_img.to(device)
                prob = sliding_window_inference(
                    v_img, roi_size=PATCH_SIZE, sw_batch_size=2,
                    predictor=model, overlap=0.5
                ).sigmoid().squeeze().cpu().numpy()

                pred = prob >= 0.55
                inter = np.logical_and(pred, v_gt).sum()
                dice = (2.0 * inter) / (pred.sum() + v_gt.sum() + 1e-8)
                val_dices.append(dice)

        mean_val = np.mean(val_dices)
        print(f"  --> Validation Mean Dice (tau=0.55): {mean_val:.4f}")

        if mean_val > best_val_dice:
            best_val_dice = mean_val
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_dice": best_val_dice,
            }, CKPT_OUT)
            print(f"  [SAVED] New Best SwinUNETR Checkpoint! (Dice: {best_val_dice:.4f}) -> {CKPT_OUT}")

print("\n" + "=" * 70)
print(f"SwinUNETR Training Complete! Best Validation Dice: {best_val_dice:.4f}")
print(f"Model saved at: {CKPT_OUT}")
print("=" * 70)