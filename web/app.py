"""
Unified Multi-Disease 3D Brain MRI Analysis Suite (Gradio)
----------------------------------------------------------
Single source of truth for Stage-1 Gateway Classification + all 6 Stage-2
3D Segmentation pipelines, using the exact preprocessing, architectures,
4-fold TTA, and post-processing from each disease's training/eval scripts.

Uses the unified models/ hierarchy on BOTH local (D:\final_year_project\models)
and remote (~/Personal/project/models).

Run:
    python app.py
"""

import sys
from pathlib import Path
import joblib
import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from monai.inferers import sliding_window_inference
from monai.networks.nets import SwinUNETR, SegResNet, DynUNet

# =====================================================================
# CONFIG — auto-detects project root (works on Windows & Linux server)
# =====================================================================
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
CLF_DIR = MODELS_DIR / "Classification"
SEG_DIR = MODELS_DIR / "Segmentation"

sys.path.insert(0, str(ROOT / "IMAGE_CLASSIFICATION" / "Classification_Scripts"))
from cla_6class_v2 import extract_features_v2
from cla_6class_v3 import extract_features_v3

DEVICE = torch.device(
    "cuda:1" if torch.cuda.device_count() > 1
    else ("cuda:0" if torch.cuda.is_available() else "cpu")
)
STRUCT_3D = ndi.generate_binary_structure(3, 3)

PATHS = {
    "clf_6class": CLF_DIR / "brain_tumor_classifier_6class_super_full.pkl",
    "glioma_swin": SEG_DIR / "glioma" / "swin_best_mean.pth",
    "glioma_seg": SEG_DIR / "glioma" / "segresnet_best_mean.pth",
    "glioma_tc": SEG_DIR / "glioma" / "segresnet_tc_et_specialist.pth",
    "glioma_et": SEG_DIR / "glioma" / "segresnet_et_only.pth",
    "men_seg": SEG_DIR / "men" / "best_model_smoothed_4class.pth",
    "ms_net": SEG_DIR / "multiple_sclerosis" / "best_aniso_msnet_4class.pth",
    "mets_a": SEG_DIR / "metastases" / "best_nnunet_punctate_sota.pth",
    "mets_b": SEG_DIR / "metastases" / "best_nnunet_macro_resenc.pth",
    "pit_seg": SEG_DIR / "pituitary" / "best_pituitary_sella_zoom_05mm.pth",
    "pit_dyn": SEG_DIR / "pituitary" / "best_pituitary_dynunet_tumor_specialist.pth",
    "pit_mam": SEG_DIR / "pituitary" / "best_pituitary_segresmamba_tumor.pth",
    "vs_a": SEG_DIR / "vestibular_schwannoma" / "best_aniso_vsnet_3class.pth",
    "vs_b": SEG_DIR / "vestibular_schwannoma" / "best_edge_vsnet_3ch.pth",
    "vs_c": SEG_DIR / "vestibular_schwannoma" / "best_cochlea_refine_4ch.pth",
}

MODEL_CACHE = {}


# =====================================================================
# MODEL ARCHITECTURES
# =====================================================================
class SEBlock3D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Conv3d(ch, max(8, ch // r), 1),
            nn.LeakyReLU(0.01, True), nn.Conv3d(max(8, ch // r), ch, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class AnisoResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_z=True):
        super().__init__()
        self.conv_xy1 = nn.Conv3d(in_ch, out_ch, (3, 3, 1), padding=(1, 1, 0), bias=False)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.conv_xy2 = nn.Conv3d(out_ch, out_ch, (3, 3, 1), padding=(1, 1, 0), bias=False)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True)
        self.use_z = use_z
        if use_z:
            self.conv_z = nn.Conv3d(out_ch, out_ch, (1, 1, 3), padding=(0, 0, 1), bias=False)
            self.norm_z = nn.InstanceNorm3d(out_ch, affine=True)
        self.se, self.act = SEBlock3D(out_ch), nn.LeakyReLU(0.01, True)
        self.skip = (
            nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.InstanceNorm3d(out_ch, affine=True))
            if in_ch != out_ch else nn.Identity()
        )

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
        f = [base, base * 2, base * 4, base * 8, base * 12]
        self.enc0, self.pool0 = AnisoResBlock(in_ch, f[0], False), nn.Conv3d(f[0], f[0], (2, 2, 1), (2, 2, 1), bias=False)
        self.enc1, self.pool1 = AnisoResBlock(f[0], f[1], False), nn.Conv3d(f[1], f[1], (2, 2, 1), (2, 2, 1), bias=False)
        self.enc2, self.pool2 = AnisoResBlock(f[1], f[2], True), nn.Conv3d(f[2], f[2], (2, 2, 2), (2, 2, 2), bias=False)
        self.enc3, self.pool3 = AnisoResBlock(f[2], f[3], True), nn.Conv3d(f[3], f[3], (2, 2, 2), (2, 2, 2), bias=False)
        self.bot = nn.Sequential(AnisoResBlock(f[3], f[4], True), AnisoASPP(f[4]))
        self.up3, self.dec3 = nn.ConvTranspose3d(f[4], f[3], (2, 2, 2), (2, 2, 2), bias=False), AnisoResBlock(f[3] * 2, f[3], True)
        self.up2, self.dec2 = nn.ConvTranspose3d(f[3], f[2], (2, 2, 2), (2, 2, 2), bias=False), AnisoResBlock(f[2] * 2, f[2], True)
        self.up1, self.dec1 = nn.ConvTranspose3d(f[2], f[1], (2, 2, 1), (2, 2, 1), bias=False), AnisoResBlock(f[1] * 2, f[1], False)
        self.up0, self.dec0 = nn.ConvTranspose3d(f[1], f[0], (2, 2, 1), (2, 2, 1), bias=False), AnisoResBlock(f[0] * 2, f[0], False)
        self.ds0 = nn.Conv3d(f[0], num_classes, 1)

    def forward(self, x):
        e0 = self.enc0(x); e1 = self.enc1(self.pool0(e0)); e2 = self.enc2(self.pool1(e1)); e3 = self.enc3(self.pool2(e2))
        b = self.bot(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1)); d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.ds0(self.dec0(torch.cat([self.up0(d1), e0], 1)))


class ResidualUnit3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.01, True)
        self.skip = (
            nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False), nn.InstanceNorm3d(out_ch, affine=True))
            if (stride != 1 or in_ch != out_ch) else nn.Identity()
        )

    def forward(self, x):
        return self.act(self.norm2(self.conv2(self.act(self.norm1(self.conv1(x))))) + self.skip(x))


class nnUNetResidual3D(nn.Module):
    def __init__(self, in_channels=5, out_channels=1, base_filters=32):
        super().__init__()
        f = [base_filters, base_filters * 2, base_filters * 4, base_filters * 8, base_filters * 10]
        self.stem = nn.Sequential(nn.Conv3d(in_channels, f[0], 3, padding=1, bias=False), nn.InstanceNorm3d(f[0], affine=True), nn.LeakyReLU(0.01, True))
        self.enc0, self.enc1, self.enc2, self.enc3, self.enc4 = ResidualUnit3D(f[0], f[0], 1), ResidualUnit3D(f[0], f[1], 2), ResidualUnit3D(f[1], f[2], 2), ResidualUnit3D(f[2], f[3], 2), ResidualUnit3D(f[3], f[4], 2)
        self.up3, self.dec3 = nn.ConvTranspose3d(f[4], f[3], 2, stride=2, bias=False), nn.Sequential(ResidualUnit3D(f[3] * 2, f[3]), ResidualUnit3D(f[3], f[3]))
        self.up2, self.dec2 = nn.ConvTranspose3d(f[3], f[2], 2, stride=2, bias=False), nn.Sequential(ResidualUnit3D(f[2] * 2, f[2]), ResidualUnit3D(f[2], f[2]))
        self.up1, self.dec1 = nn.ConvTranspose3d(f[2], f[1], 2, stride=2, bias=False), nn.Sequential(ResidualUnit3D(f[1] * 2, f[1]), ResidualUnit3D(f[1], f[1]))
        self.up0, self.dec0 = nn.ConvTranspose3d(f[1], f[0], 2, stride=2, bias=False), nn.Sequential(ResidualUnit3D(f[0] * 2, f[0]), ResidualUnit3D(f[0], f[0]))
        self.ds0 = nn.Conv3d(f[0], out_channels, 1)

    def forward(self, x):
        x0 = self.enc0(self.stem(x)); x1 = self.enc1(x0); x2 = self.enc2(x1); x3 = self.enc3(x2); x4 = self.enc4(x3)
        d3 = self.dec3(torch.cat([self.up3(x4), x3], 1)); d2 = self.dec2(torch.cat([self.up2(d3), x2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), x1], 1))
        return self.ds0(self.dec0(torch.cat([self.up0(d1), x0], 1)))


class ResBlock3D(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.InstanceNorm3d(ch), nn.SiLU(True), nn.Conv3d(ch, ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(ch), nn.SiLU(True), nn.Conv3d(ch, ch, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.net(x)


class GatedSSM3D(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm, self.in_proj, self.dw_conv = nn.LayerNorm(ch), nn.Linear(ch, ch * 2), nn.Conv1d(ch, ch, 7, padding=3, groups=ch)
        self.act, self.out_proj = nn.SiLU(), nn.Linear(ch, ch)

    def forward(self, x):
        B, C, H, W, D = x.shape
        t = x.flatten(2).transpose(1, 2)
        u, g = self.in_proj(self.norm(t)).chunk(2, dim=-1)
        u_fwd = self.dw_conv(u.transpose(1, 2)).transpose(1, 2)
        u_bwd = torch.flip(self.dw_conv(torch.flip(u, [1]).transpose(1, 2)).transpose(1, 2), [1])
        return x + self.out_proj((u_fwd + u_bwd) * self.act(g)).transpose(1, 2).view(B, C, H, W, D)


class SegResMamba(nn.Module):
    def __init__(self, in_ch=2, base=32):
        super().__init__()
        self.stem = nn.Conv3d(in_ch, base, 3, padding=1, bias=False)
        self.enc1, self.down1 = ResBlock3D(base), nn.Conv3d(base, base * 2, 2, stride=2, bias=False)
        self.enc2, self.down2 = ResBlock3D(base * 2), nn.Conv3d(base * 2, base * 4, 2, stride=2, bias=False)
        self.enc3, self.down3 = ResBlock3D(base * 4), nn.Conv3d(base * 4, base * 8, 2, stride=2, bias=False)
        self.bottleneck = nn.Sequential(ResBlock3D(base * 8), GatedSSM3D(base * 8), ResBlock3D(base * 8))
        self.up3, self.dec3 = nn.ConvTranspose3d(base * 8, base * 4, 2, stride=2), ResBlock3D(base * 4)
        self.up2, self.dec2 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2), ResBlock3D(base * 2)
        self.up1, self.dec1 = nn.ConvTranspose3d(base * 2, base, 2, stride=2), ResBlock3D(base)
        self.head = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(self.stem(x)); e2 = self.enc2(self.down1(e1)); e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))
        d3 = self.dec3(self.up3(b) + e3); d2 = self.dec2(self.up2(d3) + e2); d1 = self.dec1(self.up1(d2) + e1)
        return self.head(d1)


class ResSEBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=(3, 3, 3), p=(1, 1, 1)):
        super().__init__()
        self.c1, self.n1 = nn.Conv3d(in_ch, out_ch, k, padding=p, bias=False), nn.InstanceNorm3d(out_ch, affine=True)
        self.c2, self.n2 = nn.Conv3d(out_ch, out_ch, k, padding=p, bias=False), nn.InstanceNorm3d(out_ch, affine=True)
        self.se, self.act = SEBlock3D(out_ch), nn.LeakyReLU(0.01, True)
        self.skip = nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.InstanceNorm3d(out_ch, affine=True)) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return self.act(self.se(self.n2(self.c2(self.act(self.n1(self.c1(x)))))) + self.skip(x))


class VSNet(nn.Module):
    def __init__(self, in_ch=1, num_classes=3, base=32):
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
        f = [base, base * 2, base * 4, base * 8]
        self.enc0, self.p0 = ResSEBlock(in_ch, f[0], (3, 3, 1), (1, 1, 0)), nn.Conv3d(f[0], f[0], (2, 2, 1), (2, 2, 1), bias=False)
        self.enc1, self.p1 = ResSEBlock(f[0], f[1]), nn.Conv3d(f[1], f[1], 2, 2, bias=False)
        self.enc2, self.p2 = ResSEBlock(f[1], f[2]), nn.Conv3d(f[2], f[2], 2, 2, bias=False)
        self.bot = ResSEBlock(f[2], f[3])
        self.u2, self.d2 = nn.ConvTranspose3d(f[3], f[2], 2, 2, bias=False), ResSEBlock(f[2] * 2, f[2])
        self.u1, self.d1 = nn.ConvTranspose3d(f[2], f[1], 2, 2, bias=False), ResSEBlock(f[1] * 2, f[1])
        self.u0, self.d0 = nn.ConvTranspose3d(f[1], f[0], (2, 2, 1), (2, 2, 1), bias=False), ResSEBlock(f[0] * 2, f[0], (3, 3, 1), (1, 1, 0))
        self.out = nn.Conv3d(f[0], 1, 1)

    def forward(self, x):
        e0 = self.enc0(x); e1 = self.enc1(self.p0(e0)); e2 = self.enc2(self.p1(e1))
        b = self.bot(self.p2(e2))
        d2 = self.d2(torch.cat([self.u2(b), e2], 1)); d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(self.d0(torch.cat([self.u0(d1), e0], 1)))


# =====================================================================
# EXACT DISEASE-SPECIFIC PREPROCESSING (matches training scripts 1:1)
# =====================================================================
def _read_nii_ras(fp):
    nii = nib.as_closest_canonical(nib.load(str(fp)))
    return nii.get_fdata(dtype=np.float32), np.array(nii.header.get_zooms()[:3], dtype=np.float32)


def _zscore_nonzero(v, clip_p=None):
    fg = v > 0
    if not np.any(fg):
        return np.zeros_like(v, dtype=np.float32)
    if clip_p is not None:
        lo, hi = (0.0, np.percentile(v[fg], clip_p[1])) if clip_p[0] is None else np.percentile(v[fg], clip_p)
        v = np.clip(v, lo, hi)
        fg = v > 0
    out = np.zeros_like(v, dtype=np.float32)
    out[fg] = (v[fg] - v[fg].mean()) / (v[fg].std() + 1e-8)
    return out


def load_patient_input(disease, files):
    if not files:
        return None, "Please upload a patient folder or preprocessed `.npz` / `.pt` file."
    paths = [Path(f) for f in (files if isinstance(files, list) else [files])]

    # Direct preprocessed .npz / .pt support
    for fp in paths:
        if fp.suffix == ".npz":
            d = np.load(fp)
            return (d["image"] if "image" in d else d["volume"]).astype(np.float32), None
        if fp.suffix == ".pt":
            d = torch.load(fp, weights_only=False)
            return (d["image"] if isinstance(d, dict) else d[0]).numpy().astype(np.float32), None

    niis = [fp for fp in paths if fp.name.lower().endswith((".nii", ".nii.gz"))]
    niis = [fp for fp in niis if not any(k in fp.name.lower() for k in ("seg", "mask", "label", "groundtruth"))]
    if not niis:
        return None, "No `.nii`, `.nii.gz`, `.npz`, or `.pt` files found."

    def find_mod(patterns):
        for pat in patterns:
            for fp in niis:
                if pat in fp.name.lower():
                    return fp
        return None

    # 1. GLIOMA (BraTS 2019: [t1, t1ce, t2, flair], RAS, tight crop on t1ce, channel-wise non-zero z-score)
    if disease == "Glioma":
        f_t1 = find_mod(["_t1.nii", "-t1n.nii"])
        f_t1ce = find_mod(["_t1ce.nii", "-t1c.nii"])
        f_t2 = find_mod(["_t2.nii", "-t2w.nii"])
        f_fl = find_mod(["_flair.nii", "-t2f.nii"])
        if not all([f_t1, f_t1ce, f_t2, f_fl]):
            return None, f"Glioma needs t1, t1ce, t2, flair. Found: {[x.name for x in niis]}"
        vols = [_read_nii_ras(f)[0] for f in (f_t1, f_t1ce, f_t2, f_fl)]
        coords = np.argwhere(vols[1] > 0)
        mn, mx = coords.min(axis=0), coords.max(axis=0) + 1
        cropped = [v[mn[0]:mx[0], mn[1]:mx[1], mn[2]:mx[2]] for v in vols]
        return np.stack([_zscore_nonzero(c) for c in cropped], axis=0).astype(np.float32), None

    # 2. MENINGIOMA (BraTS-MEN: [t1c, t1n, t2f, t2w], clip(0, 3000) / 3000.0)
    if disease == "Meningioma":
        f_t1c = find_mod(["-t1c.nii", "t1ce.nii"])
        f_t1n = find_mod(["-t1n.nii", "_t1.nii"])
        f_t2f = find_mod(["-t2f.nii", "flair.nii"])
        f_t2w = find_mod(["-t2w.nii", "_t2.nii"])
        if not all([f_t1c, f_t1n, f_t2f, f_t2w]):
            return None, f"Meningioma needs t1c, t1n, t2f, t2w. Found: {[x.name for x in niis]}"
        vols = [np.clip(nib.load(str(f)).get_fdata(dtype=np.float32), 0, 3000) / 3000.0 for f in (f_t1c, f_t1n, f_t2f, f_t2w)]
        return np.stack(vols, axis=0).astype(np.float32), None

    # 3. MULTIPLE SCLEROSIS (MS3SEG: [FLAIR, T1, T2, FLAIR-T1], non-zero z-score)
    if disease == "Multiple Sclerosis":
        f_fl, f_t1, f_t2 = find_mod(["flair"]), find_mod(["t1"]), find_mod(["t2"])
        if not all([f_fl, f_t1, f_t2]):
            return None, f"MS needs FLAIR, T1, T2. Found: {[x.name for x in niis]}"
        fl_a = _zscore_nonzero(_read_nii_ras(f_fl)[0])
        t1_a = _zscore_nonzero(_read_nii_ras(f_t1)[0])
        t2_a = _zscore_nonzero(_read_nii_ras(f_t2)[0])
        return np.stack([fl_a, t1_a, t2_a, fl_a - t1_a], axis=0).astype(np.float32), None

    # 4. BRAIN METASTASES (exact preprocess.py: [bravo, t1_gd, t1_pre, flair, max(0, bravo-t1_pre)], pad=4 crop, p99.5 z-score)
    if disease == "Brain Metastases":
        f_bravo = find_mod(["bravo"])
        f_t1gd = find_mod(["t1_gd", "t1gd"])
        f_t1pre = find_mod(["t1_pre", "t1pre"])
        f_flair = find_mod(["flair"])
        if not all([f_bravo, f_t1gd, f_t1pre, f_flair]):
            return None, f"Metastases needs bravo, t1_gd, t1_pre, flair. Found: {[x.name for x in niis]}"
        b, _ = _read_nii_ras(f_bravo)
        g, _ = _read_nii_ras(f_t1gd)
        p, _ = _read_nii_ras(f_t1pre)
        fl, _ = _read_nii_ras(f_flair)
        sub = np.maximum(0.0, b - p)
        coords = np.argwhere((b > 0) | (g > 0) | (fl > 0))
        if len(coords) == 0:
            return None, "Empty brain volume."
        pad = 4
        mn = np.maximum(0, coords.min(axis=0) - pad)
        mx = np.minimum(b.shape, coords.max(axis=0) + 1 + pad)
        cropped = [c[mn[0]:mx[0], mn[1]:mx[1], mn[2]:mx[2]] for c in (b, g, p, fl, sub)]
        return np.stack([_zscore_nonzero(c, (None, 99.5)) for c in cropped], axis=0).astype(np.float32), None

    # 5. PITUITARY (0.5mm Sella-Zoom: [T1, T2], non-zero z-score, 160^3 crop)
    if disease == "Pituitary":
        f_t1 = find_mod(["t1"]) or niis[0]
        f_t2 = find_mod(["t2"]) or f_t1
        t1_a, sp = _read_nii_ras(f_t1)
        t2_a, _ = _read_nii_ras(f_t2)
        scale = [float(o) / 0.5 for o in sp]
        if not np.allclose(scale, 1.0, atol=1e-2):
            t1_a = F.interpolate(torch.from_numpy(t1_a)[None, None], scale_factor=scale, mode="trilinear", align_corners=False)[0, 0].numpy()
            t2_a = F.interpolate(torch.from_numpy(t2_a)[None, None], scale_factor=scale, mode="trilinear", align_corners=False)[0, 0].numpy()
        t1_a, t2_a = _zscore_nonzero(t1_a), _zscore_nonzero(t2_a)
        cx, cy, cz = t1_a.shape[0] // 2, t1_a.shape[1] // 2, int(t1_a.shape[2] * 0.35)
        h = 80
        x0, y0, z0 = max(0, cx - h), max(0, cy - h), max(0, cz - h)
        return np.stack([t1_a[x0:x0+160, y0:y0+160, z0:z0+160], t2_a[x0:x0+160, y0:y0+160, z0:z0+160]], axis=0).astype(np.float32), None

    # 6. VESTIBULAR SCHWANNOMA (exact preprocess_vs.py: ceT1, RAS, (0.5, 0.5, 1.0)mm, p0.5-p99.5 z-score)
    f_vs = find_mod(["cet1", "t1c", "t1"]) or niis[0]
    img, orig_sp = _read_nii_ras(f_vs)
    scale = orig_sp / np.array([0.5, 0.5, 1.0], dtype=np.float32)
    if not np.allclose(scale, 1.0, atol=0.05):
        img = ndi.zoom(img, scale, order=1).astype(np.float32)
    return _zscore_nonzero(img, (0.5, 99.5)), None


def make_3ch_vs(vol_np):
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
    top2 = np.argsort(ndi.sum(co, lbl, range(1, n_c + 1)))[-2:] + 1
    out = pred.copy()
    out[co & (~np.isin(lbl, top2))] = 0
    return out


def get_centers(mask_bin):
    lbl, n_c = ndi.label(mask_bin, structure=STRUCT_3D)
    centers = []
    if n_c > 0:
        for cid in (np.argsort(ndi.sum(mask_bin, lbl, range(1, n_c + 1)))[-2:] + 1):
            coords = np.argwhere(lbl == cid)
            if len(coords) > 0:
                centers.append(coords.mean(axis=0).astype(np.int32))
    return centers


# =====================================================================
# LAZY MODEL LOADERS
# =====================================================================
def get_classifier():
    if "clf" not in MODEL_CACHE:
        MODEL_CACHE["clf"] = joblib.load(PATHS["clf_6class"])
    return MODEL_CACHE["clf"]


def get_glioma():
    if "glioma" not in MODEL_CACHE:
        swin = SwinUNETR(in_channels=4, out_channels=3, feature_size=48, use_checkpoint=True).to(DEVICE)
        swin.load_state_dict(torch.load(PATHS["glioma_swin"], map_location=DEVICE, weights_only=True)); swin.eval()
        seg = SegResNet(blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=16, in_channels=4, out_channels=3, dropout_prob=0.2).to(DEVICE)
        seg.load_state_dict(torch.load(PATHS["glioma_seg"], map_location=DEVICE, weights_only=True)); seg.eval()
        tc = SegResNet(blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=32, in_channels=4, out_channels=2, dropout_prob=0.2).to(DEVICE)
        tc.load_state_dict(torch.load(PATHS["glioma_tc"], map_location=DEVICE, weights_only=True)); tc.eval()
        et = SegResNet(blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=16, in_channels=4, out_channels=1, dropout_prob=0.2).to(DEVICE)
        et.load_state_dict(torch.load(PATHS["glioma_et"], map_location=DEVICE, weights_only=True)); et.eval()
        MODEL_CACHE["glioma"] = (swin, seg, tc, et)
    return MODEL_CACHE["glioma"]


def get_meningioma():
    if "men" not in MODEL_CACHE:
        m = SegResNet(spatial_dims=3, in_channels=4, out_channels=4, init_filters=32).to(DEVICE)
        m.load_state_dict(torch.load(PATHS["men_seg"], map_location=DEVICE, weights_only=True)); m.eval()
        MODEL_CACHE["men"] = m
    return MODEL_CACHE["men"]


def get_ms():
    if "ms" not in MODEL_CACHE:
        m = AnisoMSNet(4, 4, 32).to(DEVICE)
        m.load_state_dict(torch.load(PATHS["ms_net"], map_location=DEVICE, weights_only=False)["model_state"], strict=False); m.eval()
        MODEL_CACHE["ms"] = m
    return MODEL_CACHE["ms"]


def get_mets():
    if "mets" not in MODEL_CACHE:
        ma = nnUNetResidual3D(5, 1, 32).to(DEVICE); ma.load_state_dict(torch.load(PATHS["mets_a"], map_location=DEVICE, weights_only=False)["model_state"], strict=False); ma.eval()
        mb = nnUNetResidual3D(5, 1, 32).to(DEVICE); mb.load_state_dict(torch.load(PATHS["mets_b"], map_location=DEVICE, weights_only=False)["model_state"], strict=False); mb.eval()
        MODEL_CACHE["mets"] = (ma, mb)
    return MODEL_CACHE["mets"]


def get_pituitary(in_ch=2):
    key = f"pit_{in_ch}"
    if key not in MODEL_CACHE:
        seg = SegResNet(spatial_dims=3, in_channels=in_ch, out_channels=3, init_filters=32).to(DEVICE)
        ckpt = torch.load(PATHS["pit_seg"], map_location=DEVICE, weights_only=False)
        seg.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt); seg.eval()
        dyn = DynUNet(spatial_dims=3, in_channels=in_ch, out_channels=1, kernel_size=[[3, 3, 3]] * 5, strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]], upsample_kernel_size=[[2, 2, 2]] * 4, filters=[32, 64, 128, 256, 320], norm_name="INSTANCE", deep_supervision=False, res_block=True).to(DEVICE)
        dyn.load_state_dict(torch.load(PATHS["pit_dyn"], map_location=DEVICE, weights_only=True)); dyn.eval()
        mam = SegResMamba(in_ch=in_ch, base=32).to(DEVICE); mam.load_state_dict(torch.load(PATHS["pit_mam"], map_location=DEVICE, weights_only=True)); mam.eval()
        MODEL_CACHE[key] = (seg, dyn, mam)
    return MODEL_CACHE[key]


def get_vs():
    if "vs" not in MODEL_CACHE:
        ma = VSNet(1, 3, 32).to(DEVICE); ma.load_state_dict(torch.load(PATHS["vs_a"], map_location=DEVICE, weights_only=False)["model_state"], strict=False); ma.eval()
        mb = VSNet(3, 3, 32).to(DEVICE); mb.load_state_dict(torch.load(PATHS["vs_b"], map_location=DEVICE, weights_only=False)["model_state"], strict=False); mb.eval()
        mc = CochleaRefineNet(4, 32).to(DEVICE); mc.load_state_dict(torch.load(PATHS["vs_c"], map_location=DEVICE, weights_only=False)["model_state"], strict=False); mc.eval()
        MODEL_CACHE["vs"] = (ma, mb, mc)
    return MODEL_CACHE["vs"]


# =====================================================================
# STAGE 1 & STAGE 2 INFERENCE
# =====================================================================
def classify_scan(file_path):
    if file_path is None:
        return None, "Please upload a **skull-stripped** `.nii.gz` or `.npz` scan.", gr.update()
    if file_path.endswith(".npz"):
        d = np.load(file_path)
        vol = d["volume"] if "volume" in d else (d["image"][0] if d["image"].ndim == 4 else d["image"])
    else:
        arr, zooms = _read_nii_ras(file_path)
        if not np.allclose(zooms, (1.0, 1.0, 1.0), atol=0.05):
            arr = ndi.zoom(arr, zooms, order=1)
        coords = np.argwhere(arr > 0)
        mn = np.maximum(0, coords.min(axis=0) - 2)
        mx = np.minimum(arr.shape, coords.max(axis=0) + 3)
        arr = arr[mn[0]:mx[0], mn[1]:mx[1], mn[2]:mx[2]]
        p99 = np.percentile(arr[arr > 0], 99.5)
        vol = np.clip(arr, 0, p99) / (p99 + 1e-8)

    f2, f3 = extract_features_v2(vol), extract_features_v3(vol)
    if not f2 or not f3:
        return None, "Could not extract features from scan.", gr.update()
    merged = {**f2, **{k: v for k, v in f3.items() if k not in f2}}
    bundle = get_classifier()
    x_vec = np.array([[merged.get(c, 0.0) for c in bundle["feature_cols"]]], dtype=np.float64)
    x_sc = bundle["scaler"].transform(bundle["imputer"].transform(x_vec))
    probs = sum(w * bundle["models"][n].predict_proba(x_sc) for n, w in bundle["weights"].items())[0]
    classes = list(bundle["label_encoder"].classes_)
    prob_dict = {cls: float(pr) for cls, pr in zip(classes, probs)}
    pred_cls = classes[int(np.argmax(probs))]

    map_dd = {
        "glioma": "Glioma",
        "meningioma": "Meningioma",
        "metastases": "Brain Metastases",
        "pituitary": "Pituitary",
        "vestibular_schwannoma": "Vestibular Schwannoma",
    }
    if pred_cls == "healthy":
        return prob_dict, f"### Predicted: **HEALTHY** (`{prob_dict[pred_cls]*100:.1f}%`)\nNo Stage-2 segmentation required.", gr.update()
    if pred_cls in ("pituitary", "vestibular_schwannoma"):
        msg = (
            f"### Predicted: **{pred_cls.upper()}** (`{prob_dict[pred_cls]*100:.1f}%`)\n"
            f"⚠️ **Clinical Rollback Rule:** Switch to **Tab 2** and upload the **ORIGINAL un-stripped scan** so the sella/cochlea stay intact!"
        )
        return prob_dict, msg, gr.update(value=map_dd[pred_cls])
    return prob_dict, f"### Predicted: **{pred_cls.upper()}** (`{prob_dict[pred_cls]*100:.1f}%`)\nAuto-selected **{map_dd[pred_cls]}** in Tab 2.", gr.update(value=map_dd[pred_cls])


@torch.no_grad()
def infer_glioma(arr, w_et=0.2):
    swin, seg, tc, et = get_glioma()
    x = torch.from_numpy(arr).float().unsqueeze(0).to(DEVICE)

    def tta(model):
        acc = 0
        for dims in [None, [2], [3], [4]]:
            inp = torch.flip(x, dims=dims) if dims else x
            p = torch.sigmoid(sliding_window_inference(inp, (128, 128, 128), 1, model, overlap=0.5))
            acc += torch.flip(p, dims=dims) if dims else p
        return acc / 4.0

    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
        p_base = ((tta(swin) + tta(seg)) / 2.0).squeeze(0).cpu().numpy()
        p_tc = tta(tc)[:, 0].squeeze(0).cpu().numpy()
        p_et = tta(et)[:, 0].squeeze(0).cpu().numpy()
    pred_wt = (p_base[1] > 0.5).astype(np.uint8)
    pred_tc = ((0.9 * p_base[0] + 0.1 * p_tc) > 0.5).astype(np.uint8)
    pred_et = (((1.0 - w_et) * p_base[2] + w_et * p_et) > 0.45).astype(np.uint8)
    if np.sum(pred_et) < 200:
        pred_et[:] = 0
    mask = np.zeros_like(pred_wt, dtype=np.uint8)
    mask[pred_wt == 1] = 2; mask[pred_tc == 1] = 1; mask[pred_et == 1] = 3
    return mask, {1: ("Tumor Core", "#ff3b3b"), 2: ("Edema (WT)", "#2ecc71"), 3: ("Enhancing (ET)", "#ffd900")}


@torch.no_grad()
def infer_meningioma(arr):
    out = sliding_window_inference(torch.from_numpy(arr).float().unsqueeze(0).to(DEVICE), (192, 192, 128), 1, get_meningioma(), overlap=0.25)
    return torch.argmax(out, dim=1)[0].cpu().numpy().astype(np.uint8), {1: ("Necrotic Core", "#ff3b3b"), 2: ("Edema", "#2ecc71"), 3: ("Enhancing Tumor", "#ffd900")}


@torch.no_grad()
def infer_ms(arr):
    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
        mask = torch.argmax(get_ms()(torch.from_numpy(arr).float().unsqueeze(0).to(DEVICE)), dim=1)[0].cpu().numpy().astype(np.uint8)
    return mask, {1: ("abWMH (MS Lesion)", "#ff2626"), 2: ("nWMH", "#ffd900"), 3: ("Ventricles", "#2699ff")}


@torch.no_grad()
def infer_mets(arr):
    ma, mb = get_mets()
    x = torch.from_numpy(arr).float().unsqueeze(0).to(DEVICE)

    def tta(model):
        acc = None
        for axes in [(), (2,), (3,), (4,)]:
            inp = torch.flip(x, dims=axes) if axes else x
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                p = torch.sigmoid(sliding_window_inference(inp, (128, 128, 96), 2, model, overlap=0.5, mode="gaussian"))
            p = torch.flip(p, dims=axes) if axes else p
            acc = p if acc is None else (acc + p)
        return (acc / 4.0).squeeze().cpu().numpy()

    pred = (0.55 * tta(ma) + 0.45 * tta(mb) >= 0.45).astype(np.uint8)
    lbl, n_c = ndi.label(pred, structure=STRUCT_3D)
    if n_c > 0:
        noise = np.where(ndi.sum(pred, lbl, range(1, n_c + 1)) < 3)[0] + 1
        if len(noise) > 0:
            pred[np.isin(lbl, noise)] = 0
    return pred, {1: ("Metastasis Lesion", "#ff3b3b")}


@torch.no_grad()
def infer_pituitary(arr, ws=0.4, wd=0.3, wm=0.3):
    seg, dyn, mam = get_pituitary(in_ch=arr.shape[0])
    x = torch.from_numpy(arr).float().unsqueeze(0).to(DEVICE)

    def tta(model, softmax=False):
        acc = 0
        for dims in [None, [2], [3], [4]]:
            inp = torch.flip(x, dims=dims) if dims else x
            p = torch.softmax(model(inp), dim=1) if softmax else torch.sigmoid(model(inp))
            acc += torch.flip(p, dims=dims) if dims else p
        return acc / 4.0

    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
        p_seg = tta(seg, True).squeeze(0).cpu().numpy()
        p_dyn = tta(dyn, False).squeeze().cpu().numpy()
        p_mam = tta(mam, False).squeeze().cpu().numpy()
    mask = np.zeros_like(p_dyn, dtype=np.uint8)
    mask[(p_seg[2] > 0.5)] = 2
    mask[((ws * p_seg[1] + wd * p_dyn + wm * p_mam) > 0.5)] = 1
    return mask, {1: ("Pituitary Tumor", "#ff3b3b"), 2: ("Carotid Artery", "#2699ff")}


@torch.no_grad()
def infer_vs(arr):
    ma, mb, mc = get_vs()

    def tta(model, inp_t):
        acc = None
        for axes in [(), (2,), (3,), (2, 3)]:
            inp = torch.flip(inp_t, dims=axes) if axes else inp_t
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                p = torch.softmax(sliding_window_inference(inp, (128, 128, 48), 4, model, overlap=0.5, mode="gaussian"), dim=1)
            p = torch.flip(p, dims=axes) if axes else p
            acc = p if acc is None else (acc + p)
        return (acc / 4.0)[0].cpu().numpy()

    pa = tta(ma, torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(DEVICE))
    pb = tta(mb, torch.from_numpy(make_3ch_vs(arr)).unsqueeze(0).to(DEVICE))
    pred = keep_top2_cochlea(np.argmax(0.40 * pa + 0.60 * pb, axis=0).astype(np.uint8))
    vs_pred = (pred == 1).astype(np.float32)
    co_ref = np.zeros_like(pred, dtype=np.uint8)
    px, py, pz = (64, 64, 32); H, W, D = arr.shape
    for c in get_centers(pred == 2):
        x1 = max(0, min(H - px, int(c[0]) - px // 2))
        y1 = max(0, min(W - py, int(c[1]) - py // 2))
        z1 = max(0, min(D - pz, int(c[2]) - pz // 2))
        x4 = np.concatenate([make_3ch_vs(arr[x1:x1+px, y1:y1+py, z1:z1+pz]), vs_pred[x1:x1+px, y1:y1+py, z1:z1+pz][None]], axis=0)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            pr = (torch.sigmoid(mc(torch.from_numpy(x4).unsqueeze(0).to(DEVICE))).squeeze().cpu().numpy() >= 0.5).astype(np.uint8)
        co_ref[x1:x1+px, y1:y1+py, z1:z1+pz] |= pr[:H-x1, :W-y1, :D-z1]
    if co_ref.sum() > 0:
        pred[pred == 2] = 0; pred[co_ref == 1] = 2
    return pred, {1: ("VS Tumor", "#ff2626"), 2: ("Cochlea", "#2699ff")}


def render_slice(state, z):
    if state is None:
        return None
    dis, bg_vol, mask, legend_map = state
    z = int(np.clip(z, 0, mask.shape[2] - 1))
    bg, pr = bg_vol[:, :, z].T, mask[:, :, z].T
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(bg, cmap="gray", origin="lower"); axes[0].set_title(f"{dis} MRI (Z={z})"); axes[0].axis("off")
    ov = np.zeros((*pr.shape, 4), dtype=np.float32); patches = []
    for cls_id, (name, hex_c) in legend_map.items():
        rgb = tuple(int(hex_c.lstrip("#")[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        ov[pr == cls_id] = (*rgb, 0.75)
        patches.append(mpatches.Patch(color=hex_c, label=f"{name} ({int((mask == cls_id).sum())} vox)"))
    axes[1].imshow(bg, cmap="gray", origin="lower"); axes[1].imshow(ov, origin="lower"); axes[1].set_title("Predicted Overlay"); axes[1].axis("off")
    axes[2].set_facecolor("black"); axes[2].imshow(ov, origin="lower"); axes[2].set_title("Segmentation Mask"); axes[2].axis("off")
    fig.legend(handles=patches, loc="lower center", ncol=len(patches), frameon=True)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    return fig


def run_pipeline(disease, files):
    arr, err = load_patient_input(disease, files)
    if arr is None:
        return None, None, gr.update(maximum=100, value=50), err
    if disease == "Glioma": mask, lmap = infer_glioma(arr); bg_vol = arr[1] if arr.ndim == 4 else arr
    elif disease == "Meningioma": mask, lmap = infer_meningioma(arr); bg_vol = arr[0]
    elif disease == "Multiple Sclerosis": mask, lmap = infer_ms(arr); bg_vol = arr[0]
    elif disease == "Brain Metastases": mask, lmap = infer_mets(arr); bg_vol = arr[0]
    elif disease == "Pituitary": mask, lmap = infer_pituitary(arr); bg_vol = arr[0]
    else: mask, lmap = infer_vs(arr); bg_vol = arr
    best_z = int(np.argmax((mask > 0).sum(axis=(0, 1)))) if mask.sum() > 0 else mask.shape[2] // 2
    state = (disease, bg_vol, mask, lmap)
    summary = " | ".join(f"**{name}:** `{int((mask == cid).sum())}` vox" for cid, (name, _) in lmap.items())
    return state, render_slice(state, best_z), gr.update(maximum=mask.shape[2] - 1, value=best_z), summary


with gr.Blocks(title="Multi-Disease 3D Brain MRI Suite") as demo:
    gr.Markdown(f"# Multi-Disease 3D Brain MRI Analysis Suite\n`ROOT={ROOT}` | `DEVICE={DEVICE}`")
    with gr.Tabs():
        with gr.Tab("1. Stage-1 Gateway Classifier (6-Class)"):
            gr.Markdown("Upload a **skull-stripped** scan (`.nii.gz` or `.npz`) to run the `95.0% CV / 90.8% Test` **SuperEnsemble**.")
            with gr.Row():
                clf_in = gr.File(label="Skull-Stripped Scan (.nii.gz / .npz)", file_types=[".nii", ".gz", ".npz"])
                clf_btn = gr.Button("Classify Scan (Stage 1)", variant="primary")
            clf_msg = gr.Markdown("")
            clf_probs = gr.Label(num_top_classes=6, label="6-Class Probabilities")

        with gr.Tab("2. Stage-2 3D Segmentation"):
            state = gr.State(None)
            with gr.Row():
                disease_dd = gr.Dropdown(["Glioma", "Meningioma", "Multiple Sclerosis", "Brain Metastases", "Pituitary", "Vestibular Schwannoma"], value="Glioma", label="Stage-2 Disease Pipeline")
                file_in = gr.File(label="Upload Whole Patient Folder (NIfTI / .npz / .pt)", file_count="directory")
                run_btn = gr.Button("Run Segmentation", variant="primary")
            info_md = gr.Markdown("")
            z_slider = gr.Slider(0, 100, value=50, step=1, label="Axial Z-Slice")
            plot_out = gr.Plot(label="Segmentation Viewer")
            run_btn.click(run_pipeline, [disease_dd, file_in], [state, plot_out, z_slider, info_md])
            z_slider.change(render_slice, [state, z_slider], [plot_out])

    clf_btn.click(classify_scan, [clf_in], [clf_probs, clf_msg, disease_dd])

if __name__ == "__main__":
    demo.launch(share=True)
