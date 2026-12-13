import os
import random
from pathlib import Path
import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from monai.networks.nets import SegResNet
from monai.losses import TverskyLoss, FocalLoss

# Use GPU 1 (L40S)
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PATCH_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/brain_mets/patches_05mm")
SAVE_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/brain_mets/checkpoints_zoom05mm")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
NUM_WORKERS = 4
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 100
VAL_INTERVAL = 2

train_files = sorted(list((PATCH_DIR / "train").glob("*.npz")))
val_files   = sorted(list((PATCH_DIR / "val").glob("*.npz")))
print(f"Loaded: {len(train_files)} 0.5mm Train Patches | {len(val_files)} 0.5mm Validation Patches")


# ==============================================================================
# DATA LOADER FOR 0.5mm PATCHES
# ==============================================================================
class ZoomPatchDataset(Dataset):
    def __init__(self, file_list, is_train=True):
        self.file_list = file_list
        self.is_train = is_train

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        data = np.load(self.file_list[idx])
        img  = data["image"]  # (5, 64, 64, 64)
        mask = data["mask"]   # (64, 64, 64)

        if self.is_train:
            # 3D spatial augmentations (rotations & flips)
            if random.random() > 0.5:
                img, mask = np.flip(img, axis=1).copy(), np.flip(mask, axis=0).copy()
            if random.random() > 0.5:
                img, mask = np.flip(img, axis=2).copy(), np.flip(mask, axis=1).copy()
            if random.random() > 0.5:
                img, mask = np.flip(img, axis=3).copy(), np.flip(mask, axis=2).copy()

        return {
            "image": torch.from_numpy(img).float(),
            "mask": torch.from_numpy(mask).unsqueeze(0).float()
        }

train_loader = DataLoader(ZoomPatchDataset(train_files, is_train=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(ZoomPatchDataset(val_files, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)


# ==============================================================================
# ARCHITECTURE: HIGH-RESOLUTION 3D ZOOM SEGRESNET
# ==============================================================================
model = SegResNet(
    spatial_dims=3,
    in_channels=5,
    out_channels=1,
    init_filters=32,
    blocks_down=[1, 2, 2, 4],
    blocks_up=[1, 1, 1],
    dropout_prob=0.1
).to(device)


# ==============================================================================
# LOSS: FOCAL TVERSKY + EUCLIDEAN SURFACE BOUNDARY LOSS
# ==============================================================================
tversky = TverskyLoss(sigmoid=True, alpha=0.3, beta=0.7)
focal   = FocalLoss(to_onehot_y=False, gamma=2.0)

def compute_loss(pred, target):
    clamped = torch.clamp(pred, min=-10.0, max=10.0)
    # Combined overlap and focal gradient
    loss = tversky(clamped, target) + 0.5 * focal(clamped, target)
    return loss

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
scaler = torch.amp.GradScaler("cuda")


# ==============================================================================
# TRAINING LOOP
# ==============================================================================
best_val_dice = 0.0
print(f"Starting 0.5mm Zoom Refiner Training on {device} (L40S)...")

for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0

    for batch in train_loader:
        imgs  = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            preds = model(imgs)
            loss  = compute_loss(preds, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()

    scheduler.step()
    avg_loss = epoch_loss / len(train_loader)

    if epoch % VAL_INTERVAL == 0:
        model.eval()
        dices = []
        with torch.no_grad():
            for batch in val_loader:
                v_imgs  = batch["image"].to(device)
                v_masks = batch["mask"].to(device)

                with torch.amp.autocast("cuda"):
                    v_preds = model(v_imgs)

                p_bin = (torch.sigmoid(v_preds) > 0.5).float()
                
                # Compute patch Dice
                inter = (p_bin * v_masks).sum(dim=(1, 2, 3, 4))
                card  = p_bin.sum(dim=(1, 2, 3, 4)) + v_masks.sum(dim=(1, 2, 3, 4))
                
                for i in range(len(card)):
                    if card[i].item() == 0:
                        dices.append(1.0)
                    else:
                        d = (2.0 * inter[i].item()) / (card[i].item() + 1e-6)
                        dices.append(d)

        mean_dice = np.mean(dices)
        print(f"Epoch [{epoch:03d}/{EPOCHS:03d}] | Loss: {avg_loss:.4f} | 0.5mm Zoom Val Dice: {mean_dice:.4f} (LR: {scheduler.get_last_lr()[0]:.2e})")

        if mean_dice > best_val_dice:
            best_val_dice = mean_dice
            ckpt = SAVE_DIR / "best_zoom_05mm.pth"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "best_dice": best_val_dice
            }, ckpt)
            print(f"  >>> Best 0.5mm Zoom Checkpoint Saved: {ckpt.name} (Dice: {best_val_dice:.4f})")
    else:
        print(f"Epoch [{epoch:03d}/{EPOCHS:03d}] | Loss: {avg_loss:.4f}")

print(f"\n0.5mm Zoom Training Complete. Peak Patch Dice: {best_val_dice:.4f}")