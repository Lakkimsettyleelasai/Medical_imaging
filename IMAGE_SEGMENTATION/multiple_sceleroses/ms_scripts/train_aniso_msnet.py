import random
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ==============================================================================
# 1. CONFIG
# ==============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
torch.cuda.set_device(DEVICE)

DATA_DIR   = Path("/home/23bq1a4293/Personal/project/seg_data/multiple_Scelerosis/preprocessed_ms3seg")
MODELS_DIR = Path("/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/multiple_sceleroses/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
BEST_CKPT  = MODELS_DIR / "best_aniso_msnet_4class.pth"

BATCH_SIZE = 2
EPOCHS     = 200
LR         = 3e-4
VAL_EVERY  = 5
STRUCT_3D  = ndi.generate_binary_structure(3, 3)


# ==============================================================================
# 2. FULL-BRAIN DATASET (WITH INTENSITY & SPATIAL AUGMENTATIONS)
# ==============================================================================
class MS3SEGFullDataset(Dataset):
    def __init__(self, files, is_train=True):
        self.files = files
        self.is_train = is_train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        d = np.load(self.files[idx])
        img  = d["image"].astype(np.float32)  # (4, 256, 256, 24)
        mask = d["mask"].astype(np.int64)     # (256, 256, 24) classes: 0,1,2,3

        if self.is_train:
            # In-plane flips & 90° rotations (preserves thick Z geometry)
            if random.random() < 0.5:
                img  = img[:, ::-1, :, :].copy()
                mask = mask[::-1, :, :].copy()
            if random.random() < 0.5:
                img  = img[:, :, ::-1, :].copy()
                mask = mask[:, ::-1, :].copy()
            if random.random() < 0.5:
                k = random.randint(1, 3)
                img  = np.rot90(img, k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k, axes=(0, 1)).copy()
            # Random Z flip
            if random.random() < 0.3:
                img  = img[:, :, :, ::-1].copy()
                mask = mask[:, :, ::-1].copy()
            # Mild intensity scale + shift (robustness to scanner contrast)
            if random.random() < 0.5:
                scale = random.uniform(0.88, 1.12)
                shift = random.uniform(-0.08, 0.08)
                fg = img != 0
                img[fg] = img[fg] * scale + shift

        return torch.from_numpy(img), torch.from_numpy(mask)


# ==============================================================================
# 3. CUSTOM ARCHITECTURE: AnisoMSNet (4-Class Anisotropic SE-ResUNet + ASPP)
# ==============================================================================
class SEBlock3D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(ch, max(8, ch // r), 1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(max(8, ch // r), ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class AnisoResBlock(nn.Module):
    """Factorized anisotropic residual block: (3,3,1) in-plane + optional (1,1,3) Z-context + SE."""
    def __init__(self, in_ch, out_ch, use_z=True):
        super().__init__()
        self.conv_xy1 = nn.Conv3d(in_ch, out_ch, kernel_size=(3, 3, 1), padding=(1, 1, 0), bias=False)
        self.norm1    = nn.InstanceNorm3d(out_ch, affine=True)
        self.conv_xy2 = nn.Conv3d(out_ch, out_ch, kernel_size=(3, 3, 1), padding=(1, 1, 0), bias=False)
        self.norm2    = nn.InstanceNorm3d(out_ch, affine=True)
        self.use_z    = use_z
        if use_z:
            self.conv_z = nn.Conv3d(out_ch, out_ch, kernel_size=(1, 1, 3), padding=(0, 0, 1), bias=False)
            self.norm_z = nn.InstanceNorm3d(out_ch, affine=True)
        self.se  = SEBlock3D(out_ch)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.skip = (
            nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.InstanceNorm3d(out_ch, affine=True))
            if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x):
        h = self.act(self.norm1(self.conv_xy1(x)))
        h = self.norm2(self.conv_xy2(h))
        if self.use_z:
            h = self.norm_z(self.conv_z(self.act(h)))
        h = self.se(h)
        return self.act(h + self.skip(x))


class AnisoASPP(nn.Module):
    """Multi-scale in-plane dilated context for ventricular/periventricular layout."""
    def __init__(self, ch):
        super().__init__()
        mid = ch // 4
        self.b1 = nn.Sequential(nn.Conv3d(ch, mid, 1, bias=False), nn.InstanceNorm3d(mid, affine=True), nn.LeakyReLU(0.01, True))
        self.b2 = nn.Sequential(nn.Conv3d(ch, mid, (3, 3, 1), padding=(2, 2, 0), dilation=(2, 2, 1), bias=False), nn.InstanceNorm3d(mid, affine=True), nn.LeakyReLU(0.01, True))
        self.b3 = nn.Sequential(nn.Conv3d(ch, mid, (3, 3, 1), padding=(4, 4, 0), dilation=(4, 4, 1), bias=False), nn.InstanceNorm3d(mid, affine=True), nn.LeakyReLU(0.01, True))
        self.b4 = nn.Sequential(nn.Conv3d(ch, mid, (1, 1, 3), padding=(0, 0, 1), bias=False), nn.InstanceNorm3d(mid, affine=True), nn.LeakyReLU(0.01, True))
        self.proj = nn.Sequential(nn.Conv3d(mid * 4, ch, 1, bias=False), nn.InstanceNorm3d(ch, affine=True), nn.LeakyReLU(0.01, True))

    def forward(self, x):
        return self.proj(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)) + x


class AnisoMSNet(nn.Module):
    def __init__(self, in_ch=4, num_classes=4, base=32):
        super().__init__()
        f = [base, base * 2, base * 4, base * 8, base * 12]
        # Encoder: downsample ONLY in X,Y to preserve thick Z slices (24 -> 24 -> 24 -> 12 -> 6)
        self.enc0 = AnisoResBlock(in_ch, f[0], use_z=False)
        self.pool0 = nn.Conv3d(f[0], f[0], kernel_size=(2, 2, 1), stride=(2, 2, 1), bias=False)
        self.enc1 = AnisoResBlock(f[0], f[1], use_z=False)
        self.pool1 = nn.Conv3d(f[1], f[1], kernel_size=(2, 2, 1), stride=(2, 2, 1), bias=False)
        self.enc2 = AnisoResBlock(f[1], f[2], use_z=True)
        self.pool2 = nn.Conv3d(f[2], f[2], kernel_size=(2, 2, 2), stride=(2, 2, 2), bias=False)
        self.enc3 = AnisoResBlock(f[2], f[3], use_z=True)
        self.pool3 = nn.Conv3d(f[3], f[3], kernel_size=(2, 2, 2), stride=(2, 2, 2), bias=False)

        self.bot  = nn.Sequential(AnisoResBlock(f[3], f[4], use_z=True), AnisoASPP(f[4]))

        # Decoder
        self.up3  = nn.ConvTranspose3d(f[4], f[3], kernel_size=(2, 2, 2), stride=(2, 2, 2), bias=False)
        self.dec3 = AnisoResBlock(f[3] * 2, f[3], use_z=True)
        self.up2  = nn.ConvTranspose3d(f[3], f[2], kernel_size=(2, 2, 2), stride=(2, 2, 2), bias=False)
        self.dec2 = AnisoResBlock(f[2] * 2, f[2], use_z=True)
        self.up1  = nn.ConvTranspose3d(f[2], f[1], kernel_size=(2, 2, 1), stride=(2, 2, 1), bias=False)
        self.dec1 = AnisoResBlock(f[1] * 2, f[1], use_z=False)
        self.up0  = nn.ConvTranspose3d(f[1], f[0], kernel_size=(2, 2, 1), stride=(2, 2, 1), bias=False)
        self.dec0 = AnisoResBlock(f[0] * 2, f[0], use_z=False)

        # Deep supervision heads
        self.ds2 = nn.Conv3d(f[2], num_classes, 1)
        self.ds1 = nn.Conv3d(f[1], num_classes, 1)
        self.ds0 = nn.Conv3d(f[0], num_classes, 1)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool0(e0))
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b  = self.bot(self.pool3(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], dim=1))

        if self.training:
            return self.ds0(d0), self.ds1(d1), self.ds2(d2)
        return self.ds0(d0)


# ==============================================================================
# 4. HYBRID LOSS: Weighted CE + Multi-Class Dice + abWMH Focal-Tversky
# ==============================================================================
CLASS_W = torch.tensor([0.1, 5.0, 3.0, 1.0], device=DEVICE)

def ms_hybrid_loss(logits, target):
    ce = F.cross_entropy(logits, target, weight=CLASS_W)
    probs = F.softmax(logits, dim=1)
    oh = F.one_hot(target, num_classes=4).permute(0, 4, 1, 2, 3).float()

    # Soft Dice across foreground classes (1, 2, 3)
    inter = (probs[:, 1:] * oh[:, 1:]).sum(dim=(2, 3, 4))
    card  = probs[:, 1:].sum(dim=(2, 3, 4)) + oh[:, 1:].sum(dim=(2, 3, 4))
    dice_loss = 1.0 - ((2.0 * inter + 1e-5) / (card + 1e-5)).mean()

    # Focal-Tversky specifically on class 1 (abWMH = true MS lesions; alpha=0.35 FP, beta=0.65 FN for punctate recall)
    p1, g1 = probs[:, 1], oh[:, 1]
    tp = (p1 * g1).sum(dim=(1, 2, 3))
    fp = (p1 * (1 - g1)).sum(dim=(1, 2, 3))
    fn = ((1 - p1) * g1).sum(dim=(1, 2, 3))
    ti = (tp + 1e-5) / (tp + 0.35 * fp + 0.65 * fn + 1e-5)
    ft_loss = torch.pow(1.0 - ti, 0.75).mean()

    return 0.35 * ce + 0.35 * dice_loss + 0.30 * ft_loss


# ==============================================================================
# 5. VALIDATION (Voxel Dice + Punctate Lesion Recall + nWMH/Vent Dice)
# ==============================================================================
@torch.no_grad()
def validate(model, val_dl):
    model.eval()
    ms_dices, nwmh_dices, vent_dices, recalls = [], [], [], []
    for x, y in val_dl:
        x = x.to(DEVICE)
        with torch.amp.autocast("cuda"):
            logits = model(x)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        gts   = y.numpy()
        for p, g in zip(preds, gts):
            for c, arr in [(1, ms_dices), (2, nwmh_dices), (3, vent_dices)]:
                pm, gm = (p == c), (g == c)
                card = pm.sum() + gm.sum()
                arr.append(1.0 if card == 0 else float(2.0 * (pm & gm).sum() / (card + 1e-8)))
            # Lesion-wise recall on abWMH
            gt_lbl, n_gt = ndi.label(g == 1, structure=STRUCT_3D)
            if n_gt > 0:
                caught = sum(1 for l in range(1, n_gt + 1) if (p[gt_lbl == l] == 1).sum() > 0)
                recalls.append(caught / n_gt)
    return (float(np.mean(ms_dices)), float(np.mean(recalls)),
            float(np.mean(nwmh_dices)), float(np.mean(vent_dices)))


def main():
    all_files = sorted(list(DATA_DIR.glob("MS_*.npz")))
    random.shuffle(all_files)
    train_files, val_files = all_files[:80], all_files[80:]
    print(f"AnisoMSNet 4-Class | {len(train_files)} Train | {len(val_files)} Val | Device: {DEVICE}")

    train_dl = DataLoader(MS3SEGFullDataset(train_files, True), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_dl   = DataLoader(MS3SEGFullDataset(val_files, False), batch_size=1, shuffle=False, num_workers=2)

    model  = AnisoMSNet(in_ch=4, num_classes=4, base=32).to(DEVICE)
    opt    = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                l0, l1, l2 = model(x)
                y1 = F.interpolate(y.unsqueeze(1).float(), size=l1.shape[2:], mode="nearest").squeeze(1).long()
                y2 = F.interpolate(y.unsqueeze(1).float(), size=l2.shape[2:], mode="nearest").squeeze(1).long()
                loss = 0.6 * ms_hybrid_loss(l0, y) + 0.25 * ms_hybrid_loss(l1, y1) + 0.15 * ms_hybrid_loss(l2, y2)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item()
        sched.step()

        if ep % VAL_EVERY == 0 or ep == 1:
            ms_d, ms_r, nwmh_d, vent_d = validate(model, val_dl)
            score = 0.65 * ms_d + 0.35 * ms_r  # balanced MS Dice + Lesion Recall
            mark = ""
            if score > best_score:
                best_score = score
                torch.save({
                    "epoch": ep, "model_state": model.state_dict(),
                    "ms_dice": ms_d, "ms_recall": ms_r, "nwmh_dice": nwmh_d, "vent_dice": vent_d,
                }, BEST_CKPT)
                mark = "  <-- BEST SAVED"
            print(f"[Ep {ep:03d}/{EPOCHS}] Loss: {tot_loss/len(train_dl):.4f} | MS Dice: {ms_d:.4f} | MS Recall: {ms_r:.4f} | nWMH: {nwmh_d:.4f} | Vent: {vent_d:.4f} | {time.time()-t0:.0f}s{mark}")

    print(f"\n[DONE] Best Composite Score: {best_score:.4f} | Saved: {BEST_CKPT}")


if __name__ == "__main__":
    main()