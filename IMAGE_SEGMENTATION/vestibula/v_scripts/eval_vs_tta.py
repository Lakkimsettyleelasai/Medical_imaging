import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from monai.inferers import sliding_window_inference

SEED = 42
DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
DATA_DIR = Path("/home/23bq1a4293/Personal/project/seg_data/vestibular_schwannoma/preprocessed_05x10")
CKPT = Path("/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/vestibular_schwannoma/models/best_aniso_vsnet_3class.pth")
OUT_CSV = CKPT.parent / "vs_val_tta_summary.csv"
PATCH_SIZE = (128, 128, 48)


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
        self.ds0 = nn.Conv3d(f[0], num_classes, 1)
    def forward(self, x):
        e0 = self.enc0(x); e1 = self.enc1(self.p0(e0)); e2 = self.enc2(self.p1(e1)); e3 = self.enc3(self.p2(e2))
        b  = self.bot(self.p3(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.ds0(self.d0(torch.cat([self.u0(d1), e0], 1)))


def dice_of(p, g, c):
    pm, gm = (p == c), (g == c)
    card = pm.sum() + gm.sum()
    return 1.0 if card == 0 else float(2.0 * (pm & gm).sum() / (card + 1e-8))


@torch.no_grad()
def predict_tta(model, img_t):
    flips = [(), (2,), (3,), (2, 3)]
    acc = None
    for axes in flips:
        inp = torch.flip(img_t, dims=axes) if axes else img_t
        with torch.amp.autocast("cuda"):
            logits = sliding_window_inference(inp, PATCH_SIZE, 4, model, overlap=0.5, mode="gaussian")
            p = torch.softmax(logits, dim=1)
        p = torch.flip(p, dims=axes) if axes else p
        acc = p if acc is None else (acc + p)
    return torch.argmax(acc / len(flips), dim=1)[0].cpu().numpy().astype(np.uint8)


def main():
    model = AnisoVSNet(1, 3, 32).to(DEVICE)
    ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=False)
    model.eval()

    all_files = sorted(list(DATA_DIR.glob("*.npz")))
    random.seed(SEED)
    random.shuffle(all_files)
    val_files = sorted(all_files[170:])

    rows = []
    for fpath in val_files:
        d = np.load(fpath)
        img_t = torch.from_numpy(d["image"].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(DEVICE)
        gt = d["mask"].astype(np.uint8)
        pred = predict_tta(model, img_t)
        vs_d = dice_of(pred, gt, 1)
        co_d = dice_of(pred, gt, 2)
        rows.append({"Patient": fpath.stem, "VS_Dice": round(vs_d, 4), "Cochlea_Dice": round(co_d, 4)})
        print(f"{fpath.stem} | VS Dice: {vs_d:.4f} | Cochlea Dice: {co_d:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print("\n" + "=" * 60)
    print(f"VS 40-PATIENT UNSEEN VAL SUMMARY (4-Fold TTA | Epoch {ckpt['epoch']})")
    print("=" * 60)
    print(f"  VS Tumor Dice : {df['VS_Dice'].mean():.4f} ± {df['VS_Dice'].std():.4f}  (Median: {df['VS_Dice'].median():.4f} | Peak: {df['VS_Dice'].max():.4f})")
    print(f"  Cochlea Dice  : {df['Cochlea_Dice'].mean():.4f} ± {df['Cochlea_Dice'].std():.4f}  (Median: {df['Cochlea_Dice'].median():.4f} | Peak: {df['Cochlea_Dice'].max():.4f})")
    print(f"  Mean Dice     : {((df['VS_Dice'].mean() + df['Cochlea_Dice'].mean()) / 2):.4f}")
    print(f"  Saved CSV     : {OUT_CSV}")
    print("=" * 60)


if __name__ == "__main__":
    main()