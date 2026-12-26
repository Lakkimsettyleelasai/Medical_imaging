import random
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import torch
import torch.nn as nn
from monai.inferers import sliding_window_inference

SEED = 42
DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
DATA_DIR   = Path("/home/23bq1a4293/Personal/project/seg_data/vestibular_schwannoma/preprocessed_05x10")
MODELS_DIR = Path("/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/vestibular_schwannoma/models")
CKPT_A = MODELS_DIR / "best_aniso_vsnet_3class.pth"
CKPT_B = MODELS_DIR / "best_edge_vsnet_3ch.pth"
CKPT_C = MODELS_DIR / "best_cochlea_refine_4ch.pth"
OUT_CSV = MODELS_DIR / "vs_3model_all40_summary.csv"
PATCH_BIG = (128, 128, 48)
PATCH_REF = (64, 64, 32)
STRUCT_3D = ndi.generate_binary_structure(3, 3)


def make_3ch(vol_np):
    blur = ndi.gaussian_filter(vol_np, sigma=(2.0, 2.0, 1.0))
    local_c = np.clip((vol_np - blur) * 3.0, -5.0, 5.0)
    gx, gy, gz = np.gradient(vol_np)
    grad = np.clip(np.sqrt(gx**2 + gy**2 + gz**2) * 2.0, 0.0, 5.0)
    return np.stack([vol_np, local_c, grad], axis=0).astype(np.float32)


def keep_top2_cochlea(pred):
    co = (pred == 2)
    lbl, n_c = ndi.label(co, structure=STRUCT_3D)
    if n_c <= 2:
        return pred
    sizes = ndi.sum(co, lbl, range(1, n_c + 1))
    top2 = np.argsort(sizes)[-2:] + 1
    out = pred.copy()
    out[co & (~np.isin(lbl, top2))] = 0
    return out


def get_centers(mask_bin):
    lbl, n_c = ndi.label(mask_bin, structure=STRUCT_3D)
    centers = []
    if n_c > 0:
        sizes = ndi.sum(mask_bin, lbl, range(1, n_c + 1))
        for cid in (np.argsort(sizes)[-2:] + 1):
            coords = np.argwhere(lbl == cid)
            if len(coords) > 0:
                centers.append(coords.mean(axis=0).astype(np.int32))
    return centers


class SEBlock3D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Conv3d(ch, max(8, ch//r), 1), nn.LeakyReLU(0.01, True), nn.Conv3d(max(8, ch//r), ch, 1), nn.Sigmoid())
    def forward(self, x): return x * self.fc(x)


class ResSEBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=(3,3,3), p=(1,1,1)):
        super().__init__()
        self.c1, self.n1 = nn.Conv3d(in_ch, out_ch, k, padding=p, bias=False), nn.InstanceNorm3d(out_ch, affine=True)
        self.c2, self.n2 = nn.Conv3d(out_ch, out_ch, k, padding=p, bias=False), nn.InstanceNorm3d(out_ch, affine=True)
        self.se, self.act = SEBlock3D(out_ch), nn.LeakyReLU(0.01, True)
        self.skip = nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.InstanceNorm3d(out_ch, affine=True)) if in_ch != out_ch else nn.Identity()
    def forward(self, x): return self.act(self.se(self.n2(self.c2(self.act(self.n1(self.c1(x)))))) + self.skip(x))


class VSNet(nn.Module):
    def __init__(self, in_ch=1, num_classes=3, base=32):
        super().__init__()
        f = [base, base*2, base*4, base*8, base*10]
        self.enc0, self.p0 = ResSEBlock(in_ch, f[0], (3,3,1), (1,1,0)), nn.Conv3d(f[0], f[0], (2,2,1), (2,2,1), bias=False)
        self.enc1, self.p1 = ResSEBlock(f[0], f[1]), nn.Conv3d(f[1], f[1], 2, 2, bias=False)
        self.enc2, self.p2 = ResSEBlock(f[1], f[2]), nn.Conv3d(f[2], f[2], 2, 2, bias=False)
        self.enc3, self.p3 = ResSEBlock(f[2], f[3]), nn.Conv3d(f[3], f[3], 2, 2, bias=False)
        self.bot = ResSEBlock(f[3], f[4])
        self.u3, self.d3 = nn.ConvTranspose3d(f[4], f[3], 2, 2, bias=False), ResSEBlock(f[3]*2, f[3])
        self.u2, self.d2 = nn.ConvTranspose3d(f[3], f[2], 2, 2, bias=False), ResSEBlock(f[2]*2, f[2])
        self.u1, self.d1 = nn.ConvTranspose3d(f[2], f[1], 2, 2, bias=False), ResSEBlock(f[1]*2, f[1])
        self.u0, self.d0 = nn.ConvTranspose3d(f[1], f[0], (2,2,1), (2,2,1), bias=False), ResSEBlock(f[0]*2, f[0], (3,3,1), (1,1,0))
        self.ds0 = nn.Conv3d(f[0], num_classes, 1)
    def forward(self, x):
        e0 = self.enc0(x); e1 = self.enc1(self.p0(e0)); e2 = self.enc2(self.p1(e1)); e3 = self.enc3(self.p2(e2))
        b = self.bot(self.p3(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1)); d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.ds0(self.d0(torch.cat([self.u0(d1), e0], 1)))


class CochleaRefineNet(nn.Module):
    def __init__(self, in_ch=4, base=32):
        super().__init__()
        f = [base, base*2, base*4, base*8]
        self.enc0, self.p0 = ResSEBlock(in_ch, f[0], (3,3,1), (1,1,0)), nn.Conv3d(f[0], f[0], (2,2,1), (2,2,1), bias=False)
        self.enc1, self.p1 = ResSEBlock(f[0], f[1]), nn.Conv3d(f[1], f[1], 2, 2, bias=False)
        self.enc2, self.p2 = ResSEBlock(f[1], f[2]), nn.Conv3d(f[2], f[2], 2, 2, bias=False)
        self.bot = ResSEBlock(f[2], f[3])
        self.u2, self.d2 = nn.ConvTranspose3d(f[3], f[2], 2, 2, bias=False), ResSEBlock(f[2]*2, f[2])
        self.u1, self.d1 = nn.ConvTranspose3d(f[2], f[1], 2, 2, bias=False), ResSEBlock(f[1]*2, f[1])
        self.u0, self.d0 = nn.ConvTranspose3d(f[1], f[0], (2,2,1), (2,2,1), bias=False), ResSEBlock(f[0]*2, f[0], (3,3,1), (1,1,0))
        self.out = nn.Conv3d(f[0], 1, 1)
    def forward(self, x):
        e0 = self.enc0(x); e1 = self.enc1(self.p0(e0)); e2 = self.enc2(self.p1(e1))
        b = self.bot(self.p2(e2))
        d2 = self.d2(torch.cat([self.u2(b), e2], 1)); d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(self.d0(torch.cat([self.u0(d1), e0], 1)))


def dice_of(p, g, c):
    pm, gm = (p == c), (g == c)
    card = pm.sum() + gm.sum()
    return 1.0 if card == 0 else float(2.0 * (pm & gm).sum() / (card + 1e-8))


@torch.no_grad()
def predict_probs_tta(model, img_t):
    acc = None
    for axes in [(), (2,), (3,), (2, 3)]:
        inp = torch.flip(img_t, dims=axes) if axes else img_t
        with torch.amp.autocast("cuda"):
            p = torch.softmax(sliding_window_inference(inp, PATCH_BIG, 4, model, overlap=0.5, mode="gaussian"), dim=1)
        p = torch.flip(p, dims=axes) if axes else p
        acc = p if acc is None else (acc + p)
    return (acc / 4.0)[0].cpu().numpy()


def main():
    m_a = VSNet(1, 3, 32).to(DEVICE); m_a.load_state_dict(torch.load(CKPT_A, map_location=DEVICE, weights_only=False)["model_state"], strict=False); m_a.eval()
    m_b = VSNet(3, 3, 32).to(DEVICE); m_b.load_state_dict(torch.load(CKPT_B, map_location=DEVICE, weights_only=False)["model_state"], strict=False); m_b.eval()
    m_c = CochleaRefineNet(4, 32).to(DEVICE); m_c.load_state_dict(torch.load(CKPT_C, map_location=DEVICE, weights_only=False)["model_state"], strict=False); m_c.eval()

    all_files = sorted(list(DATA_DIR.glob("*.npz")))
    random.seed(SEED); random.shuffle(all_files)
    val_files = sorted(all_files[170:])

    rows = []
    for fp in val_files:
        d = np.load(fp)
        img_1 = d["image"].astype(np.float32)
        gt = d["mask"].astype(np.uint8)

        pa = predict_probs_tta(m_a, torch.from_numpy(img_1).unsqueeze(0).unsqueeze(0).to(DEVICE))
        pb = predict_probs_tta(m_b, torch.from_numpy(make_3ch(img_1)).unsqueeze(0).to(DEVICE))
        pred = keep_top2_cochlea(np.argmax(0.40 * pa + 0.60 * pb, axis=0).astype(np.uint8))

        vs_pred = (pred == 1).astype(np.float32)
        co_ref = np.zeros_like(gt, dtype=np.uint8)
        px, py, pz = PATCH_REF
        H, W, D = img_1.shape
        for c in get_centers(pred == 2):
            x1 = max(0, min(H - px, int(c[0]) - px // 2))
            y1 = max(0, min(W - py, int(c[1]) - py // 2))
            z1 = max(0, min(D - pz, int(c[2]) - pz // 2))
            ci = img_1[x1:x1+px, y1:y1+py, z1:z1+pz]
            cv = vs_pred[x1:x1+px, y1:y1+py, z1:z1+pz]
            x4 = np.concatenate([make_3ch(ci), cv[None]], axis=0)
            with torch.no_grad(), torch.amp.autocast("cuda"):
                pr = (torch.sigmoid(m_c(torch.from_numpy(x4).unsqueeze(0).to(DEVICE))).squeeze().cpu().numpy() >= 0.5).astype(np.uint8)
            co_ref[x1:x1+px, y1:y1+py, z1:z1+pz] |= pr[:H-x1, :W-y1, :D-z1]

        pred_final = pred.copy()
        if co_ref.sum() > 0:
            pred_final[pred_final == 2] = 0
            pred_final[co_ref == 1] = 2

        row = {
            "Patient": fp.stem,
            "VS_Dice": round(dice_of(pred_final, gt, 1), 4),
            "Co_Ens_Dice": round(dice_of(pred, gt, 2), 4),
            "Co_Ref_Dice": round(dice_of(pred_final, gt, 2), 4),
        }
        rows.append(row)
        print(f"{row['Patient']:<24} | VS: {row['VS_Dice']:.4f} | Co(Ens): {row['Co_Ens_Dice']:.4f} -> Co(Ref): {row['Co_Ref_Dice']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print("\n" + "=" * 70)
    print("VS 40-PATIENT UNSEEN VAL SUMMARY (3-MODEL PIPELINE + 4-FOLD TTA)")
    print("=" * 70)
    print(f"  VS Tumor Dice        : {df['VS_Dice'].mean():.4f} ± {df['VS_Dice'].std():.4f} (Med {df['VS_Dice'].median():.4f} | Peak {df['VS_Dice'].max():.4f})")
    print(f"  Cochlea (Ensemble)   : {df['Co_Ens_Dice'].mean():.4f} ± {df['Co_Ens_Dice'].std():.4f} (Med {df['Co_Ens_Dice'].median():.4f})")
    print(f"  Cochlea (Refined)    : {df['Co_Ref_Dice'].mean():.4f} ± {df['Co_Ref_Dice'].std():.4f} (Med {df['Co_Ref_Dice'].median():.4f} | Peak {df['Co_Ref_Dice'].max():.4f})")
    print(f"  Final 2-Class Mean   : {((df['VS_Dice'].mean() + df['Co_Ref_Dice'].mean()) / 2):.4f}")
    print(f"  Saved CSV            : {OUT_CSV}")
    print("=" * 70)


if __name__ == "__main__":
    main()