import random
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
torch.cuda.set_device(DEVICE)

DATA_DIR   = Path("/home/23bq1a4293/Personal/project/seg_data/vestibular_schwannoma/preprocessed_05x10")
MODELS_DIR = Path("/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/vestibular_schwannoma/models")
BEST_CKPT  = MODELS_DIR / "best_cochlea_refine_4ch.pth"

PATCH_SIZE = (64, 64, 32)
BATCH_SIZE = 8
EPOCHS     = 120
LR         = 3e-4
VAL_EVERY  = 10
STRUCT_3D  = ndi.generate_binary_structure(3, 3)


def make_4ch(vol_np: np.ndarray, vs_mask: np.ndarray) -> np.ndarray:
    """[ceT1, LocalContrast, GradMag, VS_Landmark]."""
    blur = ndi.gaussian_filter(vol_np, sigma=(2.0, 2.0, 1.0))
    local_c = np.clip((vol_np - blur) * 3.0, -5.0, 5.0)
    gx, gy, gz = np.gradient(vol_np)
    grad = np.clip(np.sqrt(gx**2 + gy**2 + gz**2) * 2.0, 0.0, 5.0)
    return np.stack([vol_np, local_c, grad, vs_mask.astype(np.float32)], axis=0).astype(np.float32)


def get_cochlea_centers(mask: np.ndarray):
    """Return centroid of each cochlea component (left & right)."""
    co = (mask == 2)
    lbl, n_c = ndi.label(co, structure=STRUCT_3D)
    centers = []
    if n_c > 0:
        sizes = ndi.sum(co, lbl, range(1, n_c + 1))
        top2 = np.argsort(sizes)[-2:] + 1
        for cid in top2:
            coords = np.argwhere(lbl == cid)
            if len(coords) > 0:
                centers.append(coords.mean(axis=0).astype(np.int32))
    return centers


def crop_patch(arr, mask, cx, cy, cz, ps=PATCH_SIZE):
    px, py, pz = ps
    H, W, D = arr.shape
    x1 = max(0, min(H - px, cx - px // 2))
    y1 = max(0, min(W - py, cy - py // 2))
    z1 = max(0, min(D - pz, cz - pz // 2))
    ci = arr[x1:x1+px, y1:y1+py, z1:z1+pz]
    cm = mask[x1:x1+px, y1:y1+py, z1:z1+pz]
    pxp, pyp, pzp = max(0, px - ci.shape[0]), max(0, py - ci.shape[1]), max(0, pz - ci.shape[2])
    if pxp or pyp or pzp:
        ci = np.pad(ci, ((0, pxp), (0, pyp), (0, pzp)), mode="constant")
        cm = np.pad(cm, ((0, pxp), (0, pyp), (0, pzp)), mode="constant")
    return ci, cm


class CochleaRefineDataset(Dataset):
    def __init__(self, files, is_train=True):
        self.files = files
        self.is_train = is_train

    def __len__(self):
        return len(self.files) * (4 if self.is_train else 1)

    def __getitem__(self, idx):
        d = np.load(self.files[idx % len(self.files)])
        img  = d["image"].astype(np.float32)
        mask = d["mask"].astype(np.uint8)
        centers = get_cochlea_centers(mask)
        if not centers:
            centers = [d["co_center"]]

        c = centers[random.randint(0, len(centers) - 1)]
        if self.is_train:
            cx = int(c[0]) + random.randint(-10, 10)
            cy = int(c[1]) + random.randint(-10, 10)
            cz = int(c[2]) + random.randint(-4, 4)
        else:
            cx, cy, cz = int(c[0]), int(c[1]), int(c[2])

        ci, cm = crop_patch(img, mask, cx, cy, cz)
        vs_m = (cm == 1).astype(np.float32)
        co_m = (cm == 2).astype(np.float32)

        if self.is_train:
            if random.random() < 0.5:
                ci, vs_m, co_m = ci[::-1].copy(), vs_m[::-1].copy(), co_m[::-1].copy()
            if random.random() < 0.5:
                ci, vs_m, co_m = ci[:, ::-1].copy(), vs_m[:, ::-1].copy(), co_m[:, ::-1].copy()
            if random.random() < 0.3:
                ci, vs_m, co_m = ci[:, :, ::-1].copy(), vs_m[:, :, ::-1].copy(), co_m[:, :, ::-1].copy()
            if random.random() < 0.5:
                fg = ci != 0
                ci[fg] = ci[fg] * random.uniform(0.88, 1.12) + random.uniform(-0.08, 0.08)

        return torch.from_numpy(make_4ch(ci, vs_m)), torch.from_numpy(co_m).unsqueeze(0)


class SEBlock3D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Conv3d(ch, max(8, ch // r), 1),
            nn.LeakyReLU(0.01, True), nn.Conv3d(max(8, ch // r), ch, 1), nn.Sigmoid(),
        )
    def forward(self, x): return x * self.fc(x)


class ResSEBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=(3, 3, 3), p=(1, 1, 1)):
        super().__init__()
        self.c1, self.n1 = nn.Conv3d(in_ch, out_ch, k, padding=p, bias=False), nn.InstanceNorm3d(out_ch, affine=True)
        self.c2, self.n2 = nn.Conv3d(out_ch, out_ch, k, padding=p, bias=False), nn.InstanceNorm3d(out_ch, affine=True)
        self.se, self.act = SEBlock3D(out_ch), nn.LeakyReLU(0.01, True)
        self.skip = nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.InstanceNorm3d(out_ch, affine=True)) if in_ch != out_ch else nn.Identity()
    def forward(self, x): return self.act(self.se(self.n2(self.c2(self.act(self.n1(self.c1(x)))))) + self.skip(x))


class CochleaRefineNet(nn.Module):
    def __init__(self, in_ch=4, base=32):
        super().__init__()
        f = [base, base * 2, base * 4, base * 8]
        self.enc0 = ResSEBlock(in_ch, f[0], (3, 3, 1), (1, 1, 0))
        self.p0   = nn.Conv3d(f[0], f[0], (2, 2, 1), (2, 2, 1), bias=False)
        self.enc1 = ResSEBlock(f[0], f[1])
        self.p1   = nn.Conv3d(f[1], f[1], 2, 2, bias=False)
        self.enc2 = ResSEBlock(f[1], f[2])
        self.p2   = nn.Conv3d(f[2], f[2], 2, 2, bias=False)
        self.bot  = ResSEBlock(f[2], f[3])
        self.u2, self.d2 = nn.ConvTranspose3d(f[3], f[2], 2, 2, bias=False), ResSEBlock(f[2] * 2, f[2])
        self.u1, self.d1 = nn.ConvTranspose3d(f[2], f[1], 2, 2, bias=False), ResSEBlock(f[1] * 2, f[1])
        self.u0, self.d0 = nn.ConvTranspose3d(f[1], f[0], (2, 2, 1), (2, 2, 1), bias=False), ResSEBlock(f[0] * 2, f[0], (3, 3, 1), (1, 1, 0))
        self.out  = nn.Conv3d(f[0], 1, 1)

    def forward(self, x):
        e0 = self.enc0(x); e1 = self.enc1(self.p0(e0)); e2 = self.enc2(self.p1(e1))
        b  = self.bot(self.p2(e2))
        d2 = self.d2(torch.cat([self.u2(b), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(self.d0(torch.cat([self.u0(d1), e0], 1)))


def refine_loss(logits, target):
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(2, 3, 4))
    card  = probs.sum(dim=(2, 3, 4)) + target.sum(dim=(2, 3, 4))
    dice_l = 1.0 - ((2.0 * inter + 1e-5) / (card + 1e-5)).mean()
    tp = inter
    fp = (probs * (1 - target)).sum(dim=(2, 3, 4))
    fn = ((1 - probs) * target).sum(dim=(2, 3, 4))
    ti = (tp + 1e-5) / (tp + 0.55 * fp + 0.45 * fn + 1e-5)
    ft_l = torch.pow(1.0 - ti, 0.75).mean()
    bce_l = F.binary_cross_entropy_with_logits(logits, target)
    return 0.45 * dice_l + 0.35 * ft_l + 0.20 * bce_l


@torch.no_grad()
def validate(model, val_files):
    model.eval()
    dices = []
    for fpath in val_files:
        d = np.load(fpath)
        img  = d["image"].astype(np.float32)
        mask = d["mask"].astype(np.uint8)
        centers = get_cochlea_centers(mask)
        if not centers:
            continue
        p_full = np.zeros_like(mask, dtype=np.uint8)
        for c in centers:
            ci, cm = crop_patch(img, mask, int(c[0]), int(c[1]), int(c[2]))
            x = torch.from_numpy(make_4ch(ci, (cm == 1).astype(np.float32))).unsqueeze(0).to(DEVICE)
            with torch.amp.autocast("cuda"):
                pr = (torch.sigmoid(model(x)).squeeze().cpu().numpy() >= 0.5).astype(np.uint8)
            px, py, pz = PATCH_SIZE
            H, W, D = img.shape
            x1 = max(0, min(H - px, int(c[0]) - px // 2))
            y1 = max(0, min(W - py, int(c[1]) - py // 2))
            z1 = max(0, min(D - pz, int(c[2]) - pz // 2))
            p_full[x1:x1+px, y1:y1+py, z1:z1+pz] |= pr[:H-x1, :W-y1, :D-z1]
        gt = (mask == 2).astype(np.uint8)
        card = p_full.sum() + gt.sum()
        dices.append(1.0 if card == 0 else float(2.0 * (p_full & gt).sum() / (card + 1e-8)))
    return float(np.mean(dices))


def main():
    all_files = sorted(list(DATA_DIR.glob("*.npz")))
    random.shuffle(all_files)
    train_files, val_files = all_files[:170], all_files[170:]
    print(f"Cochlea Stage-2 Refinement (4-ch) | {len(train_files)} Train | {len(val_files)} Val | Device: {DEVICE}")

    train_dl = DataLoader(CochleaRefineDataset(train_files, True), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    model  = CochleaRefineNet(4, 32).to(DEVICE)
    opt    = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    best_dice = -1.0
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                loss = refine_loss(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item()
        sched.step()

        if ep % VAL_EVERY == 0 or ep == 1:
            vd = validate(model, val_files)
            mark = ""
            if vd > best_dice:
                best_dice = vd
                torch.save({"epoch": ep, "model_state": model.state_dict(), "cochlea_dice": vd}, BEST_CKPT)
                mark = "  <-- BEST SAVED"
            print(f"[Ep {ep:03d}/{EPOCHS}] Loss: {tot_loss/len(train_dl):.4f} | Cochlea Dice: {vd:.4f} | Best: {best_dice:.4f} | {time.time()-t0:.0f}s{mark}")

    print(f"\n[DONE] Best Stage-2 Cochlea Dice: {best_dice:.4f} | Saved: {BEST_CKPT}")


if __name__ == "__main__":
    main()