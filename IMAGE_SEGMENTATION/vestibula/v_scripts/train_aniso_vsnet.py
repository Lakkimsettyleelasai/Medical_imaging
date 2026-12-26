import random
import time
from pathlib import Path

import numpy as np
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
BEST_CKPT  = MODELS_DIR / "best_aniso_vsnet_3class.pth"

PATCH_SIZE = (128, 128, 48)
BATCH_SIZE = 4
EPOCHS     = 160
LR         = 3e-4
VAL_EVERY  = 10
SAMPLES_PER_PATIENT = 2


# ==============================================================================
# 2. DATASET (VS TUMOR + COCHLEA CENTERED SAMPLING)
# ==============================================================================
class VSDataset(Dataset):
    def __init__(self, files, patch_size=PATCH_SIZE, samples_per_patient=2):
        self.files = files
        self.px, self.py, self.pz = patch_size
        self.spp = samples_per_patient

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
        vs_c = d["vs_center"]
        co_c = d["co_center"]
        H, W, D = img.shape

        r = random.random()
        if r < 0.50:
            cx, cy, cz = int(vs_c[0]) + random.randint(-16, 16), int(vs_c[1]) + random.randint(-16, 16), int(vs_c[2]) + random.randint(-8, 8)
        elif r < 0.80:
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
            scale = random.uniform(0.85, 1.15)
            shift = random.uniform(-0.1, 0.1)
            fg = ci != 0
            ci[fg] = ci[fg] * scale + shift

        return torch.from_numpy(ci).unsqueeze(0), torch.from_numpy(cm)


# ==============================================================================
# 3. ARCHITECTURE: AnisoVSNet (0.5x0.5x1.0mm Res-SE U-Net + ASPP)
# ==============================================================================
class SEBlock3D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Conv3d(ch, max(8, ch // r), 1),
            nn.LeakyReLU(0.01, inplace=True), nn.Conv3d(max(8, ch // r), ch, 1), nn.Sigmoid(),
        )
    def forward(self, x):
        return x * self.fc(x)


class ResSEBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=(3, 3, 3), p=(1, 1, 1)):
        super().__init__()
        self.c1 = nn.Conv3d(in_ch, out_ch, k, padding=p, bias=False)
        self.n1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.c2 = nn.Conv3d(out_ch, out_ch, k, padding=p, bias=False)
        self.n2 = nn.InstanceNorm3d(out_ch, affine=True)
        self.se = SEBlock3D(out_ch)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.skip = nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.InstanceNorm3d(out_ch, affine=True)) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.n2(self.c2(self.act(self.n1(self.c1(x)))))
        return self.act(self.se(h) + self.skip(x))


class AnisoVSNet(nn.Module):
    def __init__(self, in_ch=1, num_classes=3, base=32):
        super().__init__()
        f = [base, base * 2, base * 4, base * 8, base * 10]
        # Stage 0: anisotropic (3,3,1) + (2,2,1) downsample to match 0.5x0.5x1.0mm
        self.enc0 = ResSEBlock(in_ch, f[0], k=(3, 3, 1), p=(1, 1, 0))
        self.p0   = nn.Conv3d(f[0], f[0], (2, 2, 1), (2, 2, 1), bias=False)
        self.enc1 = ResSEBlock(f[0], f[1])
        self.p1   = nn.Conv3d(f[1], f[1], 2, 2, bias=False)
        self.enc2 = ResSEBlock(f[1], f[2])
        self.p2   = nn.Conv3d(f[2], f[2], 2, 2, bias=False)
        self.enc3 = ResSEBlock(f[2], f[3])
        self.p3   = nn.Conv3d(f[3], f[3], 2, 2, bias=False)
        self.bot  = ResSEBlock(f[3], f[4])

        self.u3, self.d3 = nn.ConvTranspose3d(f[4], f[3], 2, 2, bias=False), ResSEBlock(f[3] * 2, f[3])
        self.u2, self.d2 = nn.ConvTranspose3d(f[3], f[2], 2, 2, bias=False), ResSEBlock(f[2] * 2, f[2])
        self.u1, self.d1 = nn.ConvTranspose3d(f[2], f[1], 2, 2, bias=False), ResSEBlock(f[1] * 2, f[1])
        self.u0, self.d0 = nn.ConvTranspose3d(f[1], f[0], (2, 2, 1), (2, 2, 1), bias=False), ResSEBlock(f[0] * 2, f[0], k=(3, 3, 1), p=(1, 1, 0))

        self.ds2 = nn.Conv3d(f[2], num_classes, 1)
        self.ds1 = nn.Conv3d(f[1], num_classes, 1)
        self.ds0 = nn.Conv3d(f[0], num_classes, 1)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(self.p0(e0))
        e2 = self.enc2(self.p1(e1))
        e3 = self.enc3(self.p2(e2))
        b  = self.bot(self.p3(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        d0 = self.d0(torch.cat([self.u0(d1), e0], 1))
        if self.training:
            return self.ds0(d0), self.ds1(d1), self.ds2(d2)
        return self.ds0(d0)


# ==============================================================================
# 4. LOSS & VALIDATION
# ==============================================================================
CLASS_W = torch.tensor([0.1, 4.0, 8.0], device=DEVICE)

def vs_hybrid_loss(logits, target):
    ce = F.cross_entropy(logits, target, weight=CLASS_W)
    probs = F.softmax(logits, dim=1)
    oh = F.one_hot(target, num_classes=3).permute(0, 4, 1, 2, 3).float()
    inter = (probs[:, 1:] * oh[:, 1:]).sum(dim=(2, 3, 4))
    card  = probs[:, 1:].sum(dim=(2, 3, 4)) + oh[:, 1:].sum(dim=(2, 3, 4))
    dice_loss = 1.0 - ((2.0 * inter + 1e-5) / (card + 1e-5)).mean()
    return 0.4 * ce + 0.6 * dice_loss


@torch.no_grad()
def validate(model, val_files):
    model.eval()
    vs_dices, co_dices = [], []
    for fpath in val_files:
        d = np.load(fpath)
        img_t = torch.from_numpy(d["image"].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(DEVICE)
        gt = d["mask"].astype(np.uint8)
        with torch.amp.autocast("cuda"):
            logits = sliding_window_inference(
                img_t, roi_size=PATCH_SIZE, sw_batch_size=4,
                predictor=model, overlap=0.5, mode="gaussian"
            )
        pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
        for c, arr in [(1, vs_dices), (2, co_dices)]:
            pm, gm = (pred == c), (gt == c)
            card = pm.sum() + gm.sum()
            arr.append(1.0 if card == 0 else float(2.0 * (pm & gm).sum() / (card + 1e-8)))
    return float(np.mean(vs_dices)), float(np.mean(co_dices))


def main():
    all_files = sorted(list(DATA_DIR.glob("*.npz")))
    random.shuffle(all_files)
    train_files, val_files = all_files[:170], all_files[170:]
    print(f"AnisoVSNet 3-Class | {len(train_files)} Train | {len(val_files)} Val | Device: {DEVICE}")

    train_dl = DataLoader(VSDataset(train_files), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    model  = AnisoVSNet(1, 3, 32).to(DEVICE)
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
                loss = 0.6 * vs_hybrid_loss(l0, y) + 0.25 * vs_hybrid_loss(l1, y1) + 0.15 * vs_hybrid_loss(l2, y2)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item()
        sched.step()

        if ep % VAL_EVERY == 0 or ep == 1:
            vs_d, co_d = validate(model, val_files)
            mean_d = 0.55 * vs_d + 0.45 * co_d
            mark = ""
            if mean_d > best_mean:
                best_mean = mean_d
                torch.save({"epoch": ep, "model_state": model.state_dict(), "vs_dice": vs_d, "cochlea_dice": co_d}, BEST_CKPT)
                mark = "  <-- BEST SAVED"
            print(f"[Ep {ep:03d}/{EPOCHS}] Loss: {tot_loss/len(train_dl):.4f} | VS Dice: {vs_d:.4f} | Cochlea Dice: {co_d:.4f} | Mean: {mean_d:.4f} | {time.time()-t0:.0f}s{mark}")

    print(f"\n[DONE] Best Mean Score: {best_mean:.4f} | Saved: {BEST_CKPT}")


if __name__ == "__main__":
    main()