import os
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from monai.losses import TverskyLoss, FocalLoss
from monai.inferers import sliding_window_inference

# ==============================================================================
# 1. HARDWARE & PATH CONFIGURATION
# ==============================================================================
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/brain_mets/preprocessed_1mm")
SAVE_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/brain_mets/checkpoints_mamba")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

PATCH_SIZE = (96, 96, 96)
BATCH_SIZE = 2
NUM_WORKERS = 4
LEARNING_RATE = 1.5e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 150
VAL_INTERVAL = 2

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


# ==============================================================================
# 2. NUMERICALLY STABLE AXIAL SLICE-SSM (RECURRENCE ENFORCED IN FP32)
# ==============================================================================
class AxialSliceSSM(nn.Module):
    def __init__(self, dim, d_state=16):
        super().__init__()
        self.dim = dim
        self.d_state = d_state

        self.norm = nn.GroupNorm(8, dim)
        self.in_proj = nn.Conv3d(dim, dim * 2, 1, bias=False)
        self.dw_conv = nn.Conv3d(dim, dim, 3, padding=1, groups=dim, bias=False)

        # State space parameters
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(dim, 1)))
        self.D = nn.Parameter(torch.ones(dim))
        
        self.delta_proj = nn.Conv3d(dim, dim, 1, bias=False)
        self.B_proj = nn.Conv3d(dim, d_state, 1, bias=False)
        self.C_proj = nn.Conv3d(dim, d_state, 1, bias=False)
        self.out_proj = nn.Conv3d(dim, dim, 1, bias=False)

    def _scan(self, u, delta, B_mat, C_mat, reverse=False):
        # FIX 1: Run recurrence strictly in FP32 to prevent exponent underflow/overflow
        u = u.float()
        delta = delta.float()
        B_mat = B_mat.float()
        C_mat = C_mat.float()

        if reverse:
            u = torch.flip(u, dims=[-1])
            delta = torch.flip(delta, dims=[-1])
            B_mat = torch.flip(B_mat, dims=[-1])
            C_mat = torch.flip(C_mat, dims=[-1])

        B_sz, C_sz, H_sz, W_sz, D_sz = u.shape
        A = -torch.exp(self.A_log.float())

        h = torch.zeros(B_sz, C_sz, self.d_state, H_sz, W_sz, device=u.device, dtype=torch.float32)
        y_slices = []

        for d in range(D_sz):
            u_d = u[..., d]
            # Bounded delta to prevent explosion
            dt_d = torch.clamp(F.softplus(delta[..., d]), min=1e-4, max=10.0)
            B_d = B_mat[..., d]
            C_d = C_mat[..., d]

            dA = torch.exp(dt_d.unsqueeze(2) * A.view(1, C_sz, self.d_state, 1, 1))
            dB = dt_d.unsqueeze(2) * B_d.unsqueeze(1)
            
            h = h * dA + u_d.unsqueeze(2) * dB
            y_d = torch.sum(h * C_d.unsqueeze(1), dim=2) + u_d * self.D.float().view(1, -1, 1, 1)
            y_slices.append(y_d)

        y = torch.stack(y_slices, dim=-1)
        if reverse:
            y = torch.flip(y, dims=[-1])
        return y

    def forward(self, x):
        residual = x
        normed = self.norm(x)
        u, gate = self.in_proj(normed).chunk(2, dim=1)
        u = F.silu(self.dw_conv(u))

        delta = self.delta_proj(u)
        B_mat = self.B_proj(u)
        C_mat = self.C_proj(u)

        # Enforce FP32 within the recurrent scan
        with torch.amp.autocast("cuda", enabled=False):
            y_fwd = self._scan(u, delta, B_mat, C_mat, reverse=False)
            y_bwd = self._scan(u, delta, B_mat, C_mat, reverse=True)
            y = 0.5 * (y_fwd + y_bwd)

        out = self.out_proj((y * F.silu(gate.float())).to(x.dtype))
        return out + residual


# ==============================================================================
# 3. HYBRID SEGRESMAMBA NETWORK
# ==============================================================================
class ResBlock3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(channels)
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.norm2(self.conv2(self.act(self.norm1(self.conv1(x))))) + x)


class FastHybridSegResMamba(nn.Module):
    def __init__(self, in_channels=5, out_channels=1, init_filters=32):
        super().__init__()
        
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, init_filters, 3, padding=1, bias=False),
            nn.InstanceNorm3d(init_filters),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.enc1 = ResBlock3D(init_filters)

        self.down1 = nn.Conv3d(init_filters, init_filters * 2, 3, stride=2, padding=1)
        self.enc2 = ResBlock3D(init_filters * 2)

        self.down2 = nn.Conv3d(init_filters * 2, init_filters * 4, 3, stride=2, padding=1)
        self.enc3_conv = ResBlock3D(init_filters * 4)
        self.enc3_mamba = AxialSliceSSM(init_filters * 4)

        self.down3 = nn.Conv3d(init_filters * 4, init_filters * 8, 3, stride=2, padding=1)
        self.bottleneck_conv = ResBlock3D(init_filters * 8)
        self.bottleneck_mamba = AxialSliceSSM(init_filters * 8)

        self.up3 = nn.ConvTranspose3d(init_filters * 8, init_filters * 4, 2, stride=2)
        self.dec3 = ResBlock3D(init_filters * 4)

        self.up2 = nn.ConvTranspose3d(init_filters * 4, init_filters * 2, 2, stride=2)
        self.dec2 = ResBlock3D(init_filters * 2)

        self.up1 = nn.ConvTranspose3d(init_filters * 2, init_filters, 2, stride=2)
        self.dec1 = ResBlock3D(init_filters)

        self.head_scale4 = nn.Conv3d(init_filters * 4, out_channels, 1)
        self.head_scale2 = nn.Conv3d(init_filters * 2, out_channels, 1)
        self.head_scale1 = nn.Conv3d(init_filters, out_channels, 1)

    def forward(self, x):
        x1 = self.enc1(self.stem(x))
        x2 = self.enc2(self.down1(x1))
        x3 = self.enc3_mamba(self.enc3_conv(self.down2(x2)))
        x4 = self.bottleneck_mamba(self.bottleneck_conv(self.down3(x3)))

        d3 = self.dec3(self.up3(x4) + x3)
        out4 = self.head_scale4(d3)

        d2 = self.dec2(self.up2(d3) + x2)
        out2 = self.head_scale2(d2)

        d1 = self.dec1(self.up1(d2) + x1)
        out1 = self.head_scale1(d1)

        if self.training:
            return out1, out2, out4
        return out1


# ==============================================================================
# 4. DATA LOADER
# ==============================================================================
all_files = sorted(list(DATA_DIR.glob("*.npz")))
random.shuffle(all_files)
train_files = all_files[:85]
val_files = all_files[85:]
print(f"Partition: {len(train_files)} Train | {len(val_files)} Validation")

class BrainMetsDataset(Dataset):
    def __init__(self, file_list, patch_size=PATCH_SIZE, is_train=True):
        self.file_list = file_list
        self.patch_size = patch_size
        self.is_train = is_train

    def __len__(self):
        return len(self.file_list) * 4 if self.is_train else len(self.file_list)

    def __getitem__(self, idx):
        file_idx = idx % len(self.file_list)
        data = np.load(self.file_list[file_idx])
        image, mask, centers = data["image"], data["mask"], data["centers"]

        if not self.is_train:
            return {
                "image": torch.from_numpy(image).float(),
                "mask": torch.from_numpy(mask).unsqueeze(0).float(),
                "patient": self.file_list[file_idx].stem
            }

        H, W, D = mask.shape
        ph, pw, pd = self.patch_size

        if len(centers) > 0 and random.random() < 0.75:
            target = centers[random.randint(0, len(centers) - 1)]
            center = target + np.random.randint(-8, 9, size=3)
        else:
            center = [
                random.randint(ph // 2, max(ph // 2, H - ph // 2)),
                random.randint(pw // 2, max(pw // 2, W - pw // 2)),
                random.randint(pd // 2, max(pd // 2, D - pd // 2))
            ]

        x1 = max(0, min(H - ph, center[0] - ph // 2))
        y1 = max(0, min(W - pw, center[1] - pw // 2))
        z1 = max(0, min(D - pd, center[2] - pd // 2))

        p_img = image[:, x1:x1+ph, y1:y1+pw, z1:z1+pd]
        p_mask = mask[x1:x1+ph, y1:y1+pw, z1:z1+pd]

        if random.random() > 0.5:
            p_img, p_mask = np.flip(p_img, axis=1).copy(), np.flip(p_mask, axis=0).copy()
        if random.random() > 0.5:
            p_img, p_mask = np.flip(p_img, axis=2).copy(), np.flip(p_mask, axis=1).copy()

        return {
            "image": torch.from_numpy(p_img).float(),
            "mask": torch.from_numpy(p_mask).unsqueeze(0).float()
        }

train_loader = DataLoader(BrainMetsDataset(train_files, is_train=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(BrainMetsDataset(val_files, is_train=False), batch_size=1, shuffle=False, num_workers=2)


# ==============================================================================
# 5. LOSS FUNCTION WITH LOGIT CLAMPING (PREVENTS LOG(0) = NaN)
# ==============================================================================
model = FastHybridSegResMamba(in_channels=5, out_channels=1, init_filters=32).to(device)

# Load existing checkpoint if available
ckpt_path = SAVE_DIR / "best_segresmamba.pth"
start_epoch = 1
best_val_dice = 0.0

if ckpt_path.exists():
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    best_val_dice = checkpoint.get("best_dice", 0.6270)
    start_epoch = checkpoint.get("epoch", 48) + 1
    print(f"Resuming from verified checkpoint: {ckpt_path.name} (Epoch {start_epoch-1}, Best Val Dice: {best_val_dice:.4f})")

tversky = TverskyLoss(sigmoid=True, alpha=0.3, beta=0.7)
focal = FocalLoss(to_onehot_y=False, gamma=2.0)

def loss_fn(pred, target):
    # FIX 2: Clamp logits to [-10, 10] to prevent sigmoid(pred) == 0.0 or 1.0 -> log(0) NaN
    clamped_pred = torch.clamp(pred, min=-10.0, max=10.0)
    return tversky(clamped_pred, target) + 0.5 * focal(clamped_pred, target)

def deep_supervision_loss(preds, target):
    pred1, pred2, pred4 = preds
    t2 = F.interpolate(target, size=pred2.shape[2:], mode="nearest")
    t4 = F.interpolate(target, size=pred4.shape[2:], mode="nearest")
    return loss_fn(pred1, target) + 0.5 * loss_fn(pred2, t2) + 0.25 * loss_fn(pred4, t4)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
scaler = torch.amp.GradScaler("cuda")


# ==============================================================================
# 6. TRAINING LOOP WITH GRADIENT CLIPPING
# ==============================================================================
print(f"Starting Robust SegResMamba training on {device} ({torch.cuda.get_device_name(0)})...")

for epoch in range(start_epoch, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0

    for batch in train_loader:
        imgs = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            outputs = model(imgs)
            loss = deep_supervision_loss(outputs, masks)

        scaler.scale(loss).backward()
        
        # FIX 3: Gradient clipping to prevent sudden explosive gradient spikes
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
                v_img, v_mask = batch["image"].to(device), batch["mask"].to(device)
                with torch.amp.autocast("cuda"):
                    v_pred = sliding_window_inference(v_img, roi_size=PATCH_SIZE, sw_batch_size=4, predictor=model, overlap=0.5, mode="gaussian")

                binary_pred = (torch.sigmoid(v_pred) > 0.5).float()
                inter = (binary_pred * v_mask).sum().item()
                card = binary_pred.sum().item() + v_mask.sum().item()
                dice = 1.0 if card == 0 else (2.0 * inter) / (card + 1e-6)
                dices.append(dice)

        mean_dice = np.mean(dices)
        print(f"Epoch [{epoch:03d}/{EPOCHS:03d}] | Loss: {avg_loss:.4f} | Val Dice: {mean_dice:.4f} (LR: {scheduler.get_last_lr()[0]:.2e})")

        if mean_dice > best_val_dice:
            best_val_dice = mean_dice
            ckpt_path = SAVE_DIR / "best_segresmamba.pth"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_dice": best_val_dice
            }, ckpt_path)
            print(f"  >>> Best Checkpoint Saved: {ckpt_path.name} (Val Dice: {best_val_dice:.4f})")
    else:
        print(f"Epoch [{epoch:03d}/{EPOCHS:03d}] | Loss: {avg_loss:.4f}")

print(f"\nTraining Complete. Peak Validation Dice: {best_val_dice:.4f}")