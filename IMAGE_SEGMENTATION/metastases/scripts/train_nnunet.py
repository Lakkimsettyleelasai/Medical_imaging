import os
import random
import time
from pathlib import Path
import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from monai.inferers import sliding_window_inference

# ------------------------------------------------------------------------------
# 1. HARDWARE BINDING & CONFIGURATION
# ------------------------------------------------------------------------------
if torch.cuda.device_count() > 1:
    device = torch.device("cuda:1")
else:
    device = torch.device("cuda:1")

torch.cuda.set_device(device)
torch.cuda.empty_cache()

DATA_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/brain_mets/preprocessed_1mm")
SAVE_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/brain_mets/checkpoints_nnunet_v2")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Training Hyperparameters for 48GB NVIDIA L40S
PATCH_SIZE = (128, 128, 96)
BATCH_SIZE = 4
CROPS_PER_SUBJECT = 8
EPOCHS = 150
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
VAL_INTERVAL = 2

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

all_files = sorted(list(DATA_DIR.glob("*.npz")))
random.seed(SEED)
random.shuffle(all_files)
train_files = all_files[:85]
val_files = all_files[85:]
print(f"Partition: {len(train_files)} Train | {len(val_files)} Validation on {device}")


# ------------------------------------------------------------------------------
# 2. nnU-Net v2 RESIDUAL ENCODER ARCHITECTURE
# ------------------------------------------------------------------------------
class ResidualUnit3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.skip = (
            nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x):
        return self.act(self.norm2(self.conv2(self.act(self.norm1(self.conv1(x))))) + self.skip(x))


class nnUNetResidual3D_SOTA(nn.Module):
    def __init__(self, in_channels=5, out_channels=1, base_filters=32):
        super().__init__()
        f = [base_filters, base_filters * 2, base_filters * 4, base_filters * 8, base_filters * 10]

        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, f[0], 3, padding=1, bias=False),
            nn.InstanceNorm3d(f[0], affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.enc0 = ResidualUnit3D(f[0], f[0], 1)
        self.enc1 = ResidualUnit3D(f[0], f[1], 2)
        self.enc2 = ResidualUnit3D(f[1], f[2], 2)
        self.enc3 = ResidualUnit3D(f[2], f[3], 2)
        self.enc4 = ResidualUnit3D(f[3], f[4], 2)

        self.up3 = nn.ConvTranspose3d(f[4], f[3], 2, stride=2, bias=False)
        self.dec3 = nn.Sequential(ResidualUnit3D(f[3] * 2, f[3]), ResidualUnit3D(f[3], f[3]))
        self.up2 = nn.ConvTranspose3d(f[3], f[2], 2, stride=2, bias=False)
        self.dec2 = nn.Sequential(ResidualUnit3D(f[2] * 2, f[2]), ResidualUnit3D(f[2], f[2]))
        self.up1 = nn.ConvTranspose3d(f[2], f[1], 2, stride=2, bias=False)
        self.dec1 = nn.Sequential(ResidualUnit3D(f[1] * 2, f[1]), ResidualUnit3D(f[1], f[1]))
        self.up0 = nn.ConvTranspose3d(f[1], f[0], 2, stride=2, bias=False)
        self.dec0 = nn.Sequential(ResidualUnit3D(f[0] * 2, f[0]), ResidualUnit3D(f[0], f[0]))

        self.ds3 = nn.Conv3d(f[3], out_channels, 1)
        self.ds2 = nn.Conv3d(f[2], out_channels, 1)
        self.ds1 = nn.Conv3d(f[1], out_channels, 1)
        self.ds0 = nn.Conv3d(f[0], out_channels, 1)

    def forward(self, x):
        x0 = self.enc0(self.stem(x))
        x1 = self.enc1(x0)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)

        d3 = self.dec3(torch.cat([self.up3(x4), x3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), x2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), x1], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), x0], dim=1))

        if self.training:
            return self.ds0(d0), self.ds1(d1), self.ds2(d2), self.ds3(d3)
        return self.ds0(d0)


# ------------------------------------------------------------------------------
# 3. RAM-SPEED PUNCTATE-STRATIFIED DATASET (PRE-INDEXED)
# ------------------------------------------------------------------------------
class PunctateStratifiedDataset(Dataset):
    def __init__(self, file_list, patch_size=PATCH_SIZE, is_train=True):
        self.file_list = file_list
        self.patch_size = patch_size
        self.is_train = is_train
        self.lesion_cache = {}

        if self.is_train:
            t_start = time.time()
            print(f"Pre-indexing punctate coordinates across {len(file_list)} training scans...")
            struct = ndi.generate_binary_structure(3, 3)
            total_punctate = 0
            total_macro = 0

            for f in file_list:
                data = np.load(f)
                mask = data["mask"]
                labeled, num_features = ndi.label(mask, structure=struct)
                p_c, m_c = [], []
                if num_features > 0:
                    sizes = ndi.sum(mask, labeled, range(1, num_features + 1))
                    for i, sz in enumerate(sizes, start=1):
                        loc = ndi.center_of_mass(labeled == i)
                        c_int = [int(round(coord)) for coord in loc]
                        if sz <= 65:  # Punctate: <= 5mm equivalent
                            p_c.append(c_int)
                        else:
                            m_c.append(c_int)
                self.lesion_cache[f.stem] = (p_c, m_c)
                total_punctate += len(p_c)
                total_macro += len(m_c)

            elapsed_idx = time.time() - t_start
            print(
                f"Indexing finished in {elapsed_idx:.1f}s. "
                f"Cached {total_punctate} punctate and {total_macro} macro lesion centers. "
                f"All batches will now execute at pure RAM speed."
            )

    def __len__(self):
        return len(self.file_list) * CROPS_PER_SUBJECT if self.is_train else len(self.file_list)

    def __getitem__(self, idx):
        file_idx = idx % len(self.file_list)
        fpath = self.file_list[file_idx]
        data = np.load(fpath)
        image, mask = data["image"], data["mask"]

        if not self.is_train:
            return {
                "image": torch.from_numpy(image).float(),
                "mask": torch.from_numpy(mask).unsqueeze(0).float(),
                "patient": fpath.stem,
            }

        C, H, W, D = image.shape
        ph, pw, pd = self.patch_size

        pad_h = max(0, ph - H)
        pad_w = max(0, pw - W)
        pad_d = max(0, pd - D)
        if pad_h > 0 or pad_w > 0 or pad_d > 0:
            image = np.pad(image, ((0, 0), (0, pad_h), (0, pad_w), (0, pad_d)), mode="constant")
            mask = np.pad(mask, ((0, pad_h), (0, pad_w), (0, pad_d)), mode="constant")
            H, W, D = mask.shape

        punctate_centers, macro_centers = self.lesion_cache[fpath.stem]

        # 65% Punctate (<5mm), 20% Macro, 15% Background
        p = random.random()
        if p < 0.65 and len(punctate_centers) > 0:
            target = random.choice(punctate_centers)
            center = target + np.random.randint(-4, 5, size=3)
        elif p < 0.85 and len(macro_centers) > 0:
            target = random.choice(macro_centers)
            center = target + np.random.randint(-6, 7, size=3)
        elif (len(punctate_centers) + len(macro_centers)) > 0 and p < 0.85:
            all_c = punctate_centers + macro_centers
            center = random.choice(all_c) + np.random.randint(-4, 5, size=3)
        else:
            center = [
                random.randint(ph // 2, max(ph // 2, H - ph // 2)),
                random.randint(pw // 2, max(pw // 2, W - pw // 2)),
                random.randint(pd // 2, max(pd // 2, D - pd // 2)),
            ]

        x1 = max(0, min(H - ph, center[0] - ph // 2))
        y1 = max(0, min(W - pw, center[1] - pw // 2))
        z1 = max(0, min(D - pd, center[2] - pd // 2))

        p_img = image[:, x1 : x1 + ph, y1 : y1 + pw, z1 : z1 + pd]
        p_mask = mask[x1 : x1 + ph, y1 : y1 + pw, z1 : z1 + pd]

        # 3D spatial flip augmentations
        if random.random() > 0.5:
            p_img = np.flip(p_img, axis=1).copy()
            p_mask = np.flip(p_mask, axis=0).copy()
        if random.random() > 0.5:
            p_img = np.flip(p_img, axis=2).copy()
            p_mask = np.flip(p_mask, axis=1).copy()
        if random.random() > 0.5:
            p_img = np.flip(p_img, axis=3).copy()
            p_mask = np.flip(p_mask, axis=2).copy()

        return {
            "image": torch.from_numpy(p_img).float(),
            "mask": torch.from_numpy(p_mask).unsqueeze(0).float(),
        }


train_loader = DataLoader(
    PunctateStratifiedDataset(train_files, is_train=True),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
)
val_loader = DataLoader(
    PunctateStratifiedDataset(val_files, is_train=False),
    batch_size=1,
    shuffle=False,
    num_workers=2,
)


# ------------------------------------------------------------------------------
# 4. FOCAL TVERSKY + HARD-BCE LOSS FORMULATION
# ------------------------------------------------------------------------------
class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, gamma=1.33, smooth=1e-5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        p_flat = probs.view(-1)
        t_flat = targets.view(-1)

        tp = (p_flat * t_flat).sum()
        fp = (p_flat * (1.0 - t_flat)).sum()
        fn = ((1.0 - p_flat) * t_flat).sum()

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return torch.pow(torch.clamp(1.0 - tversky, min=0.0, max=1.0), self.gamma)


model = nnUNetResidual3D_SOTA(in_channels=5, out_channels=1, base_filters=32).to(device)

criterion_tversky = FocalTverskyLoss(alpha=0.3, beta=0.7, gamma=1.33)
criterion_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([25.0], device=device))

def compute_loss(pred, target):
    clamped = torch.clamp(pred, min=-10.0, max=10.0)
    return criterion_tversky(clamped, target) + 0.5 * criterion_bce(clamped, target)

# Deep supervision downsampling using max_pool3d to guarantee punctate retention
def deep_supervision_loss(preds, target):
    w = [1.0, 0.5, 0.25, 0.125]
    total_loss = w[0] * compute_loss(preds[0], target)
    for i in range(1, len(preds)):
        stride = 2 ** i
        down_target = F.max_pool3d(target, kernel_size=stride, stride=stride)
        total_loss += w[i] * compute_loss(preds[i], down_target)
    return total_loss

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
scaler = torch.amp.GradScaler("cuda")


# ------------------------------------------------------------------------------
# 5. TRAINING AND VALIDATION LOOP
# ------------------------------------------------------------------------------
best_val_dice = 0.0
print(f"\nStarting SOTA nnU-Net Punctate Retraining for {EPOCHS} epochs...")
print("-" * 75)

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    epoch_loss = 0.0

    for batch in train_loader:
        imgs = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            preds = model(imgs)
            loss = deep_supervision_loss(preds, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()

    scheduler.step()
    avg_loss = epoch_loss / len(train_loader)
    elapsed = time.time() - t0

    if epoch % VAL_INTERVAL == 0 or epoch == EPOCHS:
        model.eval()
        dices = []
        with torch.no_grad():
            for batch in val_loader:
                v_img = batch["image"].to(device)
                v_mask = batch["mask"].to(device)

                with torch.amp.autocast("cuda"):
                    v_pred = sliding_window_inference(
                        v_img,
                        roi_size=PATCH_SIZE,
                        sw_batch_size=2,
                        predictor=model,
                        overlap=0.5,
                        mode="gaussian",
                    )
                b_pred = (torch.sigmoid(v_pred) > 0.35).float()
                inter = (b_pred * v_mask).sum().item()
                card = b_pred.sum().item() + v_mask.sum().item()
                d = 1.0 if card == 0 else (2.0 * inter) / (card + 1e-6)
                dices.append(d)

                del v_img, v_mask, v_pred, b_pred
                torch.cuda.empty_cache()

        mean_dice = np.mean(dices)
        is_best = mean_dice > best_val_dice
        if is_best:
            best_val_dice = mean_dice
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "best_dice": best_val_dice,
                    "optimizer_state": optimizer.state_dict(),
                },
                SAVE_DIR / "best_nnunet_punctate.pth",
            )
            marker = ">>> [NEW BEST CHECKPOINT SAVED] <<<"
        else:
            marker = ""

        print(
            f"Epoch [{epoch:03d}/{EPOCHS}] | Time: {elapsed:.1f}s | "
            f"Train Loss: {avg_loss:.4f} | Val Dice (tau=0.35): {mean_dice:.4f} {marker}"
        )
    else:
        print(f"Epoch [{epoch:03d}/{EPOCHS}] | Time: {elapsed:.1f}s | Train Loss: {avg_loss:.4f}")

print("\n" + "=" * 75)
print(f"RETRAINING COMPLETE. Peak Validation Dice: {best_val_dice:.4f}")
print(f"Model saved to: {SAVE_DIR / 'best_nnunet_punctate.pth'}")
print("=" * 75)