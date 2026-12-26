import random
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import torch
import torch.nn as nn

SEED = 42
DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
DATA_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/multiple_Scelerosis/preprocessed_ms3seg")
CKPT = Path("/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/multiple_sceleroses/models/best_aniso_msnet_4class.pth")
OUT_CSV = CKPT.parent / "ms3seg_val_tta_summary.csv"
STRUCT_3D = ndi.generate_binary_structure(3, 3)


class SEBlock3D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Conv3d(ch, max(8, ch // r), 1),
            nn.LeakyReLU(0.01, inplace=True), nn.Conv3d(max(8, ch // r), ch, 1), nn.Sigmoid(),
        )
    def forward(self, x):
        return x * self.fc(x)

class AnisoResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_z=True):
        super().__init__()
        self.conv_xy1 = nn.Conv3d(in_ch, out_ch, (3, 3, 1), padding=(1, 1, 0), bias=False)
        self.norm1    = nn.InstanceNorm3d(out_ch, affine=True)
        self.conv_xy2 = nn.Conv3d(out_ch, out_ch, (3, 3, 1), padding=(1, 1, 0), bias=False)
        self.norm2    = nn.InstanceNorm3d(out_ch, affine=True)
        self.use_z    = use_z
        if use_z:
            self.conv_z = nn.Conv3d(out_ch, out_ch, (1, 1, 3), padding=(0, 0, 1), bias=False)
            self.norm_z = nn.InstanceNorm3d(out_ch, affine=True)
        self.se, self.act = SEBlock3D(out_ch), nn.LeakyReLU(0.01, inplace=True)
        self.skip = nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.InstanceNorm3d(out_ch, affine=True)) if in_ch != out_ch else nn.Identity()
    def forward(self, x):
        h = self.norm2(self.conv_xy2(self.act(self.norm1(self.conv_xy1(x)))))
        if self.use_z:
            h = self.norm_z(self.conv_z(self.act(h)))
        return self.act(self.se(h) + self.skip(x))

class AnisoASPP(nn.Module):
    def __init__(self, ch):
        super().__init__()
        m = ch // 4
        self.b1 = nn.Sequential(nn.Conv3d(ch, m, 1, bias=False), nn.InstanceNorm3d(m, affine=True), nn.LeakyReLU(0.01, True))
        self.b2 = nn.Sequential(nn.Conv3d(ch, m, (3, 3, 1), padding=(2, 2, 0), dilation=(2, 2, 1), bias=False), nn.InstanceNorm3d(m, affine=True), nn.LeakyReLU(0.01, True))
        self.b3 = nn.Sequential(nn.Conv3d(ch, m, (3, 3, 1), padding=(4, 4, 0), dilation=(4, 4, 1), bias=False), nn.InstanceNorm3d(m, affine=True), nn.LeakyReLU(0.01, True))
        self.b4 = nn.Sequential(nn.Conv3d(ch, m, (1, 1, 3), padding=(0, 0, 1), bias=False), nn.InstanceNorm3d(m, affine=True), nn.LeakyReLU(0.01, True))
        self.proj = nn.Sequential(nn.Conv3d(m * 4, ch, 1, bias=False), nn.InstanceNorm3d(ch, affine=True), nn.LeakyReLU(0.01, True))
    def forward(self, x):
        return self.proj(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)) + x

class AnisoMSNet(nn.Module):
    def __init__(self, in_ch=4, num_classes=4, base=32):
        super().__init__()
        f = [base, base*2, base*4, base*8, base*12]
        self.enc0, self.pool0 = AnisoResBlock(in_ch, f[0], False), nn.Conv3d(f[0], f[0], (2,2,1), (2,2,1), bias=False)
        self.enc1, self.pool1 = AnisoResBlock(f[0], f[1], False),  nn.Conv3d(f[1], f[1], (2,2,1), (2,2,1), bias=False)
        self.enc2, self.pool2 = AnisoResBlock(f[1], f[2], True),   nn.Conv3d(f[2], f[2], (2,2,2), (2,2,2), bias=False)
        self.enc3, self.pool3 = AnisoResBlock(f[2], f[3], True),   nn.Conv3d(f[3], f[3], (2,2,2), (2,2,2), bias=False)
        self.bot  = nn.Sequential(AnisoResBlock(f[3], f[4], True), AnisoASPP(f[4]))
        self.up3, self.dec3 = nn.ConvTranspose3d(f[4], f[3], (2,2,2), (2,2,2), bias=False), AnisoResBlock(f[3]*2, f[3], True)
        self.up2, self.dec2 = nn.ConvTranspose3d(f[3], f[2], (2,2,2), (2,2,2), bias=False), AnisoResBlock(f[2]*2, f[2], True)
        self.up1, self.dec1 = nn.ConvTranspose3d(f[2], f[1], (2,2,1), (2,2,1), bias=False), AnisoResBlock(f[1]*2, f[1], False)
        self.up0, self.dec0 = nn.ConvTranspose3d(f[1], f[0], (2,2,1), (2,2,1), bias=False), AnisoResBlock(f[0]*2, f[0], False)
        self.ds0 = nn.Conv3d(f[0], num_classes, 1)
    def forward(self, x):
        e0 = self.enc0(x); e1 = self.enc1(self.pool0(e0)); e2 = self.enc2(self.pool1(e1)); e3 = self.enc3(self.pool2(e2))
        b = self.bot(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.ds0(self.dec0(torch.cat([self.up0(d1), e0], 1)))


def dice_of(p, g, c):
    pm, gm = (p == c), (g == c)
    card = pm.sum() + gm.sum()
    return 1.0 if card == 0 else float(2.0 * (pm & gm).sum() / (card + 1e-8))


@torch.no_grad()
def predict_tta(model, img_t):
    flips = [(), (2,), (3,), (2, 3)]  # 4-fold in-plane TTA
    acc = None
    for axes in flips:
        inp = torch.flip(img_t, dims=axes) if axes else img_t
        with torch.amp.autocast("cuda"):
            p = torch.softmax(model(inp), dim=1)
        p = torch.flip(p, dims=axes) if axes else p
        acc = p if acc is None else (acc + p)
    return torch.argmax(acc / len(flips), dim=1)[0].cpu().numpy().astype(np.uint8)


def main():
    model = AnisoMSNet(4, 4, 32).to(DEVICE)
    ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=False)
    model.eval()

    all_files = sorted(list(DATA_DIR.glob("MS_*.npz")))
    random.seed(SEED)
    random.shuffle(all_files)
    val_files = sorted(all_files[80:])

    rows = []
    for fpath in val_files:
        d = np.load(fpath)
        img_t = torch.from_numpy(d["image"].astype(np.float32)).unsqueeze(0).to(DEVICE)
        gt = d["mask"].astype(np.uint8)
        pred = predict_tta(model, img_t)

        gt_lbl, n_gt = ndi.label(gt == 1, structure=STRUCT_3D)
        caught = sum(1 for l in range(1, n_gt + 1) if (pred[gt_lbl == l] == 1).sum() > 0)
        rec = (caught / n_gt) if n_gt > 0 else 1.0

        row = {
            "Patient": fpath.stem,
            "MS_Dice": round(dice_of(pred, gt, 1), 4),
            "MS_Recall": round(rec, 4),
            "Caught": caught,
            "GT_Lesions": n_gt,
            "nWMH_Dice": round(dice_of(pred, gt, 2), 4),
            "Vent_Dice": round(dice_of(pred, gt, 3), 4),
        }
        rows.append(row)
        print(f"{row['Patient']} | MS Dice: {row['MS_Dice']:.4f} | Recall: {caught:2d}/{n_gt:2d} ({rec:.2f}) | nWMH: {row['nWMH_Dice']:.4f} | Vent: {row['Vent_Dice']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    mean_fg = (df["MS_Dice"].mean() + df["nWMH_Dice"].mean() + df["Vent_Dice"].mean()) / 3.0
    print("\n" + "=" * 65)
    print(f"MS3SEG 20-PATIENT UNSEEN VAL SUMMARY (4-Fold TTA | Epoch {ckpt['epoch']})")
    print("=" * 65)
    print(f"  abWMH (MS) Dice  : {df['MS_Dice'].mean():.4f} ± {df['MS_Dice'].std():.4f}  (Peak: {df['MS_Dice'].max():.4f})")
    print(f"  MS Lesion Recall : {df['Caught'].sum()}/{df['GT_Lesions'].sum()} ({100*df['Caught'].sum()/max(1,df['GT_Lesions'].sum()):.2f}%)")
    print(f"  nWMH Dice        : {df['nWMH_Dice'].mean():.4f} ± {df['nWMH_Dice'].std():.4f}")
    print(f"  Ventricles Dice  : {df['Vent_Dice'].mean():.4f} ± {df['Vent_Dice'].std():.4f}")
    print(f"  Mean FG Dice     : {mean_fg:.4f}")
    print(f"  Saved CSV        : {OUT_CSV}")
    print("=" * 65)


if __name__ == "__main__":
    main()