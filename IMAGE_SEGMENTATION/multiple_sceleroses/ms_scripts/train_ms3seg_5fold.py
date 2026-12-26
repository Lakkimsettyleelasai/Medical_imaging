import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
torch.cuda.set_device(DEVICE)

DATA_DIR   = Path("/home/23bq1a4293/Personal/project/seg_data/multiple_Scelerosis/preprocessed_ms3seg")
MODELS_DIR = Path("/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/multiple_sceleroses/models_5fold")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV    = MODELS_DIR / "ms3seg_5fold_summary.csv"

BATCH_SIZE = 2
EPOCHS     = 100
LR         = 3e-4
VAL_EVERY  = 10
N_FOLDS    = 5
STRUCT_3D  = ndi.generate_binary_structure(3, 3)


class MS3SEGFullDataset(Dataset):
    def __init__(self, files, is_train=True):
        self.files, self.is_train = files, is_train
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        d = np.load(self.files[idx])
        img  = d["image"].astype(np.float32)
        mask = d["mask"].astype(np.int64)
        if self.is_train:
            if random.random() < 0.5: img, mask = img[:, ::-1].copy(), mask[::-1].copy()
            if random.random() < 0.5: img, mask = img[:, :, ::-1].copy(), mask[:, ::-1].copy()
            if random.random() < 0.5:
                k = random.randint(1, 3)
                img  = np.rot90(img, k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k, axes=(0, 1)).copy()
            if random.random() < 0.3: img, mask = img[:, :, :, ::-1].copy(), mask[:, :, ::-1].copy()
            if random.random() < 0.5:
                fg = img != 0
                img[fg] = img[fg] * random.uniform(0.88, 1.12) + random.uniform(-0.08, 0.08)
        return torch.from_numpy(img), torch.from_numpy(mask)


class SEBlock3D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Conv3d(ch, max(8, ch//r), 1), nn.LeakyReLU(0.01, True), nn.Conv3d(max(8, ch//r), ch, 1), nn.Sigmoid())
    def forward(self, x): return x * self.fc(x)


class AnisoResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_z=True):
        super().__init__()
        self.conv_xy1, self.norm1 = nn.Conv3d(in_ch, out_ch, (3,3,1), padding=(1,1,0), bias=False), nn.InstanceNorm3d(out_ch, affine=True)
        self.conv_xy2, self.norm2 = nn.Conv3d(out_ch, out_ch, (3,3,1), padding=(1,1,0), bias=False), nn.InstanceNorm3d(out_ch, affine=True)
        self.use_z = use_z
        if use_z:
            self.conv_z, self.norm_z = nn.Conv3d(out_ch, out_ch, (1,1,3), padding=(0,0,1), bias=False), nn.InstanceNorm3d(out_ch, affine=True)
        self.se, self.act = SEBlock3D(out_ch), nn.LeakyReLU(0.01, True)
        self.skip = nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.InstanceNorm3d(out_ch, affine=True)) if in_ch != out_ch else nn.Identity()
    def forward(self, x):
        h = self.norm2(self.conv_xy2(self.act(self.norm1(self.conv_xy1(x)))))
        if self.use_z: h = self.norm_z(self.conv_z(self.act(h)))
        return self.act(self.se(h) + self.skip(x))


class AnisoASPP(nn.Module):
    def __init__(self, ch):
        super().__init__()
        m = ch // 4
        self.b1 = nn.Sequential(nn.Conv3d(ch, m, 1, bias=False), nn.InstanceNorm3d(m, affine=True), nn.LeakyReLU(0.01, True))
        self.b2 = nn.Sequential(nn.Conv3d(ch, m, (3,3,1), padding=(2,2,0), dilation=(2,2,1), bias=False), nn.InstanceNorm3d(m, affine=True), nn.LeakyReLU(0.01, True))
        self.b3 = nn.Sequential(nn.Conv3d(ch, m, (3,3,1), padding=(4,4,0), dilation=(4,4,1), bias=False), nn.InstanceNorm3d(m, affine=True), nn.LeakyReLU(0.01, True))
        self.b4 = nn.Sequential(nn.Conv3d(ch, m, (1,1,3), padding=(0,0,1), bias=False), nn.InstanceNorm3d(m, affine=True), nn.LeakyReLU(0.01, True))
        self.proj = nn.Sequential(nn.Conv3d(m*4, ch, 1, bias=False), nn.InstanceNorm3d(ch, affine=True), nn.LeakyReLU(0.01, True))
    def forward(self, x): return self.proj(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], 1)) + x


class AnisoMSNet(nn.Module):
    def __init__(self, in_ch=4, num_classes=4, base=32):
        super().__init__()
        f = [base, base*2, base*4, base*8, base*12]
        self.enc0, self.pool0 = AnisoResBlock(in_ch, f[0], False), nn.Conv3d(f[0], f[0], (2,2,1), (2,2,1), bias=False)
        self.enc1, self.pool1 = AnisoResBlock(f[0], f[1], False),  nn.Conv3d(f[1], f[1], (2,2,1), (2,2,1), bias=False)
        self.enc2, self.pool2 = AnisoResBlock(f[1], f[2], True),   nn.Conv3d(f[2], f[2], (2,2,2), (2,2,2), bias=False)
        self.enc3, self.pool3 = AnisoResBlock(f[2], f[3], True),   nn.Conv3d(f[3], f[3], (2,2,2), (2,2,2), bias=False)
        self.bot = nn.Sequential(AnisoResBlock(f[3], f[4], True), AnisoASPP(f[4]))
        self.up3, self.dec3 = nn.ConvTranspose3d(f[4], f[3], (2,2,2), (2,2,2), bias=False), AnisoResBlock(f[3]*2, f[3], True)
        self.up2, self.dec2 = nn.ConvTranspose3d(f[3], f[2], (2,2,2), (2,2,2), bias=False), AnisoResBlock(f[2]*2, f[2], True)
        self.up1, self.dec1 = nn.ConvTranspose3d(f[2], f[1], (2,2,1), (2,2,1), bias=False), AnisoResBlock(f[1]*2, f[1], False)
        self.up0, self.dec0 = nn.ConvTranspose3d(f[1], f[0], (2,2,1), (2,2,1), bias=False), AnisoResBlock(f[0]*2, f[0], False)
        self.ds2, self.ds1, self.ds0 = nn.Conv3d(f[2], num_classes, 1), nn.Conv3d(f[1], num_classes, 1), nn.Conv3d(f[0], num_classes, 1)
    def forward(self, x):
        e0 = self.enc0(x); e1 = self.enc1(self.pool0(e0)); e2 = self.enc2(self.pool1(e1)); e3 = self.enc3(self.pool2(e2))
        b = self.bot(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1)); d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1)); d0 = self.dec0(torch.cat([self.up0(d1), e0], 1))
        return (self.ds0(d0), self.ds1(d1), self.ds2(d2)) if self.training else self.ds0(d0)


CLASS_W = torch.tensor([0.1, 5.0, 3.0, 1.0], device=DEVICE)

def ms_hybrid_loss(logits, target):
    ce = F.cross_entropy(logits, target, weight=CLASS_W)
    probs = F.softmax(logits, dim=1)
    oh = F.one_hot(target, num_classes=4).permute(0, 4, 1, 2, 3).float()
    inter = (probs[:, 1:] * oh[:, 1:]).sum(dim=(2, 3, 4))
    card  = probs[:, 1:].sum(dim=(2, 3, 4)) + oh[:, 1:].sum(dim=(2, 3, 4))
    dice_l = 1.0 - ((2.0 * inter + 1e-5) / (card + 1e-5)).mean()
    p1, g1 = probs[:, 1], oh[:, 1]
    tp = (p1 * g1).sum(dim=(1, 2, 3))
    fp, fn = (p1 * (1 - g1)).sum(dim=(1, 2, 3)), ((1 - p1) * g1).sum(dim=(1, 2, 3))
    ft_l = torch.pow(1.0 - (tp + 1e-5) / (tp + 0.35*fp + 0.65*fn + 1e-5), 0.75).mean()
    return 0.35 * ce + 0.35 * dice_l + 0.30 * ft_l


@torch.no_grad()
def validate(model, val_dl):
    model.eval()
    ms_d, nwmh_d, vent_d, recs = [], [], [], []
    for x, y in val_dl:
        with torch.amp.autocast("cuda"):
            preds = torch.argmax(model(x.to(DEVICE)), dim=1).cpu().numpy()
        for p, g in zip(preds, y.numpy()):
            for c, arr in [(1, ms_d), (2, nwmh_d), (3, vent_d)]:
                pm, gm = (p == c), (g == c); card = pm.sum() + gm.sum()
                arr.append(1.0 if card == 0 else float(2.0 * (pm & gm).sum() / (card + 1e-8)))
            gt_lbl, n_gt = ndi.label(g == 1, structure=STRUCT_3D)
            if n_gt > 0:
                recs.append(sum(1 for l in range(1, n_gt + 1) if (p[gt_lbl == l] == 1).sum() > 0) / n_gt)
    return float(np.mean(ms_d)), float(np.mean(recs)), float(np.mean(nwmh_d)), float(np.mean(vent_d))


def main():
    all_files = np.array(sorted(list(DATA_DIR.glob("MS_*.npz"))))
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_rows = []
    t0 = time.time()

    for fold, (tr_idx, va_idx) in enumerate(kf.split(all_files), start=1):
        print(f"\n{'='*65}\nMS3SEG 5-FOLD CV | FOLD {fold}/{N_FOLDS} ({len(tr_idx)} Train / {len(va_idx)} Val)\n{'='*65}")
        tr_dl = DataLoader(MS3SEGFullDataset(all_files[tr_idx], True), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
        va_dl = DataLoader(MS3SEGFullDataset(all_files[va_idx], False), batch_size=1, shuffle=False, num_workers=2)

        model  = AnisoMSNet(4, 4, 32).to(DEVICE)
        opt    = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda")

        best_score, best_m = -1.0, None
        ckpt_p = MODELS_DIR / f"best_aniso_msnet_fold{fold}.pth"

        for ep in range(1, EPOCHS + 1):
            model.train()
            for x, y in tr_dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                opt.zero_grad()
                with torch.amp.autocast("cuda"):
                    l0, l1, l2 = model(x)
                    y1 = F.interpolate(y.unsqueeze(1).float(), size=l1.shape[2:], mode="nearest").squeeze(1).long()
                    y2 = F.interpolate(y.unsqueeze(1).float(), size=l2.shape[2:], mode="nearest").squeeze(1).long()
                    loss = 0.6 * ms_hybrid_loss(l0, y) + 0.25 * ms_hybrid_loss(l1, y1) + 0.15 * ms_hybrid_loss(l2, y2)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step()

            if ep % VAL_EVERY == 0 or ep == EPOCHS:
                ms_d, ms_r, nwmh_d, vent_d = validate(model, va_dl)
                score = 0.65 * ms_d + 0.35 * ms_r
                mark = ""
                if score > best_score:
                    best_score = score
                    best_m = (ms_d, ms_r, nwmh_d, vent_d)
                    torch.save({"fold": fold, "epoch": ep, "model_state": model.state_dict()}, ckpt_p)
                    mark = "  <-- BEST"
                print(f"[F{fold} Ep {ep:03d}] MS Dice: {ms_d:.4f} | Recall: {ms_r:.4f} | nWMH: {nwmh_d:.4f} | Vent: {vent_d:.4f} | {time.time()-t0:.0f}s{mark}")

        fold_rows.append({
            "Fold": fold, "MS_Dice": round(best_m[0], 4), "MS_Recall": round(best_m[1], 4),
            "nWMH_Dice": round(best_m[2], 4), "Vent_Dice": round(best_m[3], 4),
            "Mean_FG": round((best_m[0] + best_m[2] + best_m[3]) / 3.0, 4),
        })

    df = pd.DataFrame(fold_rows)
    df.to_csv(OUT_CSV, index=False)
    print("\n" + "=" * 65)
    print("MS3SEG 5-FOLD CROSS-VALIDATION SUMMARY (ALL 100 PATIENTS)")
    print("=" * 65)
    for col in ["MS_Dice", "MS_Recall", "nWMH_Dice", "Vent_Dice", "Mean_FG"]:
        print(f"  {col:<12}: {df[col].mean():.4f} ± {df[col].std():.4f}")
    print(f"  Saved CSV   : {OUT_CSV}")
    print("=" * 65)


if __name__ == "__main__":
    main()