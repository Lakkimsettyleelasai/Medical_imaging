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

# ==============================================================================
# 1. CONFIG
# ==============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
torch.cuda.set_device(DEVICE)

DATA_DIR   = Path("/home/23bq1a4293/Personal/project/seg_data/vestibular_schwannoma/preprocessed_05x10")
MODELS_DIR = Path("/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/vestibular_schwannoma/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
BEST_CKPT  = MODELS_DIR / "best_edge_vsnet_3ch.pth"

PATCH_SIZE = (128, 128, 48)
BATCH_SIZE = 4
EPOCHS     = 160
LR         = 3e-4
VAL_EVERY  = 10
SAMPLES_PER_PATIENT = 2
STRUCT_3D  = ndi.generate_binary_structure(3, 3)


def make_3ch(vol_np: np.ndarray) -> np.ndarray:
    """Build 3 channels on-the-fly: [ceT1, LocalContrast (ceT1 - blur), GradMag]."""
    blur = ndi.gaussian_filter(vol_np, sigma=(2.0, 2.0, 1.0))
    local_c = np.clip((vol_np - blur) * 3.0, -5.0, 5.0)
    gx, gy, gz = np.gradient(vol_np)
    grad = np.clip(np.sqrt(gx**2 + gy**2 + gz**2) * 2.0, 0.0, 5.0)
    return np.stack([vol_np, local_c, grad], axis=0).astype(np.float32)


def keep_top2_cochlea(pred: np.ndarray) -> np.ndarray:
    """Keep only the 2 largest connected components (left + right cochlea)."""
    co = (pred == 2)
    lbl, n_c = ndi.label(co, structure=STRUCT_3D)
    if n_c <= 2:
        return pred
    sizes = ndi.sum(co, lbl, range(1, n_c + 1))
    top2 = np.argsort(sizes)[-2:] + 1
    out = pred.copy()
    out[co & (~np.isin(lbl, top2))] = 0
    return out


# ==============================================================================
# 2. DATASET
# ==============================================================================
class EdgeVSDataset(Dataset):
    def __init__(self, files, patch_size=PATCH_SIZE, spp=SAMPLES_PER_PATIENT):
        self.files = files
        self.px, self.py, self.pz = patch_size
        self.spp = spp

    def __len__(self):
        return len(self.files) * self.spp

    def _crop(self, img, mask, cx, cy, cz):
        H, W, D = img.shape
        x1 = max(0, min(H - self.px, cx - self.px // 2))
        y1 = max(0, min(W - self.py, cy - self.py // 2))
        z1 = max(0, min(D - self.pz, cz - self.pz // 2))
        ci = img[x1:x1+self.px, y1:y1+self.py, z1:z1+self.pz]
        cm = mask[x1:x1+self.px, y1:y1+self.py, z1:z1+self.pz]
        pad_x = max(0, self.px - ci.shape[0])
        pad_y = max(0, self.py - ci.shape[1])
        pad_z = max(0, self.pz - ci.shape[2])
        if pad_x or pad_y or pad_z:
            ci = np.pad(ci, ((0, pad_x), (0, pad_y), (0, pad_z)), mode="constant")
            cm = np.pad(cm, ((0, pad_x), (0, pad_y), (0, pad_z)), mode="constant")
        return ci, cm

    def __getitem__(self, idx):
        d = np.load(self.files[idx % len(self.files)])
        img  = d["image"].astype(np.float32)
        mask = d["mask"].astype(np.int64)
        vs_c, co_c = d["vs_center"], d["co_center"]
        H, W, D = img.shape

        r = random.random()
        if r < 0.45:
            cx, cy, cz = int(vs_c[0]) + random.randint(-16, 16), int(vs_c[1]) + random.randint(-16, 16), int(vs_c[2]) + random.randint(-8, 8)
        elif r < 0.85:
            cx, cy, cz = int(co_c[0]) + random.randint(-16, 16), int(co_c[1]) + random.randint(-16, 16), int(co_c[2]) + random.randint(-8, 8)
        else:
            cx, cy, cz = random.randint(0, H - 1), random.randint(0, W - 1), random.randint(0, D - 1)

        ci, cm = self._crop(img, mask, cx, cy, cz)
        if random.random() < 0.5:
            ci = ci[::-1, :, :].copy(); cm = cm[::-1, :, :].copy()
        if random.random() < 0.5:
            ci = ci[:, ::-1, :].copy(); cm = cm[:, ::-1, :].copy()
        if random.random() < 0.3:
            ci = ci[:, :, ::-1].copy(); cm = cm[:, :, ::-1].copy()
        if random.random() < 0.5:
            fg = ci != 0
            ci[fg] = ci[fg] * random.uniform(0.88, 1.12) + random.uniform(-0.08, 0.08)

        return torch.from_numpy(make_3ch(ci)), torch.from_numpy(cm)


# ==============================================================================
# 3. ARCHITECTURE: EdgeVSNet (3-Channel Anisotropic Res-SE U-Net)
# ==============================================================================
class SEBlock3D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Conv3d(ch, max(8, ch // r), 1),
            nn.LeakyReLU(0.01, True), nn.Conv3d(max(8, ch // r), ch, 1), nn.Sigmoid(),
        )
    def forward(self, x):
        return x * self.fc(x)


class ResSEBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=(3, 3, 3), p=(1, 1, 1)):
        super().__init__()
        self.c1, self.n1 = nn.Conv3d(in_ch, out_ch, k, padding=p, bias=False), nn.InstanceNorm3d(out_ch, affine=True)
        self.c2, self.n2 = nn.Conv3d(out_ch, out_ch, k, padding=p, bias=False), nn.InstanceNorm3d(out_ch, affine=True)
        self.se, self.act = SEBlock3D(out_ch), nn.LeakyReLU(0.01, True)
        self.skip = nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.InstanceNorm3d(out_ch, affine=True)) if in_ch != out_ch else nn.Identity()
    def forward(self, x):
        return self.act(self.se(self.n2(self.c2(self.act(self.n1(self.c1(x)))))) + self.skip(x))


class EdgeVSNet(nn.Module):
    def __init__(self, in_ch=3, num_classes=3, base=32):
        super().__init__()
        f = [base, base * 2, base * 4, base * 8, base * 10]
        self.enc0, self.p0 = ResSEBlock(in_ch, f[0], (3, 3, 1), (1, 1, 0)), nn.Conv3d(f[0], f[0], (2, 2, 1), (2, 2, 1), bias=False)
        self.enc1, self.p1 = ResSEBlock(f[0], f[1]), nn.Conv3d(f[1], f[1], 2, 2, bias=False)
        self.enc2, self.p2 = ResSEBlock(f[1], f[2]), nn.Conv3d(f[2], f[2], 2, 2, bias=False)
        self.enc3, self.p3 = ResSEBlock(f[2], f[3]), nn.Conv3d(f[3], f[3], 2, 2, bias=False)
        self.bot = ResSEBlock(f[3], f[4])
        self.u3, self.d3 = nn.ConvTranspose3d(f[4], f[3], 2, 2, bias=False), ResSEBlock(f[3] * 2, f[3])
        self.u2, self.d2 = nn.ConvTranspose3d(f[3], f[2], 2, 2, bias=False), ResSEBlock(f[2] * 2, f[2])
        self.u1, self.d1 = nn.ConvTranspose3d(f[2], f[1], 2, 2, bias=False), ResSEBlock(f[1] * 2, f[1])
        self.u0, self.d0 = nn.ConvTranspose3d(f[1], f[0], (2, 2, 1), (2, 2, 1), bias=False), ResSEBlock(f[0] * 2, f[0], (3, 3, 1), (1, 1, 0))
        self.ds2, self.ds1, self.ds0 = nn.Conv3d(f[2], num_classes, 1), nn.Conv3d(f[1], num_classes, 1), nn.Conv3d(f[0], num_classes, 1)

    def forward(self, x):
        e0 = self.enc0(x); e1 = self.enc1(self.p0(e0)); e2 = self.enc2(self.p1(e1)); e3 = self.enc3(self.p2(e2))
        b = self.bot(self.p3(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        d0 = self.d0(torch.cat([self.u0(d1), e0], 1))
        if self.training:
            return self.ds0(d0), self.ds1(d1), self.ds2(d2)
        return self.ds0(d0)


# ==============================================================================
# 4. LOSS (Balanced CE + Dice + Precision-Biased Cochlea Tversky)
# ==============================================================================
CLASS_W = torch.tensor([0.1, 4.0, 4.0], device=DEVICE)

def edge_vs_loss(logits, target):
    ce = F.cross_entropy(logits, target, weight=CLASS_W)
    probs = F.softmax(logits, dim=1)
    oh = F.one_hot(target, num_classes=3).permute(0, 4, 1, 2, 3).float()

    inter = (probs[:, 1:] * oh[:, 1:]).sum(dim=(2, 3, 4))
    card  = probs[:, 1:].sum(dim=(2, 3, 4)) + oh[:, 1:].sum(dim=(2, 3, 4))
    dice_l = 1.0 - ((2.0 * inter + 1e-5) / (card + 1e-5)).mean()

    # Precision-biased Tversky on Cochlea (alpha=0.60 penalizes FP more than FN)
    p2, g2 = probs[:, 2], oh[:, 2]
    tp = (p2 * g2).sum(dim=(1, 2, 3))
    fp = (p2 * (1 - g2)).sum(dim=(1, 2, 3))
    fn = ((1 - p2) * g2).sum(dim=(1, 2, 3))
    ti = (tp + 1e-5) / (tp + 0.60 * fp + 0.40 * fn + 1e-5)
    tv_l = (1.0 - ti).mean()

    return 0.35 * ce + 0.40 * dice_l + 0.25 * tv_l


@torch.no_grad()
def validate(model, val_files):
    model.eval()
    vs_dices, co_dices = [], []
    for fpath in val_files:
        d = np.load(fpath)
        img_3ch = make_3ch(d["image"].astype(np.float32))
        img_t = torch.from_numpy(img_3ch).unsqueeze(0).to(DEVICE)
        gt = d["mask"].astype(np.uint8)
        with torch.amp.autocast("cuda"):
            logits = sliding_window_inference(img_t, PATCH_SIZE, 4, model, overlap=0.5, mode="gaussian")
        pred = keep_top2_cochlea(torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8))
        for c, arr in [(1, vs_dices), (2, co_dices)]:
            pm, gm = (pred == c), (gt == c)
            card = pm.sum() + gm.sum()
            arr.append(1.0 if card == 0 else float(2.0 * (pm & gm).sum() / (card + 1e-8)))
    return float(np.mean(vs_dices)), float(np.mean(co_dices))


def main():
    all_files = sorted(list(DATA_DIR.glob("*.npz")))
    random.shuffle(all_files)
    train_files, val_files = all_files[:170], all_files[170:]
    print(f"EdgeVSNet 3-Channel | {len(train_files)} Train | {len(val_files)} Val | Device: {DEVICE}")

    train_dl = DataLoader(EdgeVSDataset(train_files), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    model  = EdgeVSNet(3, 3, 32).to(DEVICE)
    opt    = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    best_mean = -1.0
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
                loss = 0.6 * edge_vs_loss(l0, y) + 0.25 * edge_vs_loss(l1, y1) + 0.15 * edge_vs_loss(l2, y2)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item()
        sched.step()

        if ep % VAL_EVERY == 0 or ep == 1:
            vs_d, co_d = validate(model, val_files)
            mean_d = 0.50 * vs_d + 0.50 * co_d
            mark = ""
            if mean_d > best_mean:
                best_mean = mean_d
                torch.save({"epoch": ep, "model_state": model.state_dict(), "vs_dice": vs_d, "cochlea_dice": co_d}, BEST_CKPT)
                mark = "  <-- BEST SAVED"
            print(f"[Ep {ep:03d}/{EPOCHS}] Loss: {tot_loss/len(train_dl):.4f} | VS Dice: {vs_d:.4f} | Cochlea Dice: {co_d:.4f} | Mean: {mean_d:.4f} | {time.time()-t0:.0f}s{mark}")

    print(f"\n[DONE] Best Mean Score: {best_mean:.4f} | Saved: {BEST_CKPT}")


if __name__ == "__main__":
    main()