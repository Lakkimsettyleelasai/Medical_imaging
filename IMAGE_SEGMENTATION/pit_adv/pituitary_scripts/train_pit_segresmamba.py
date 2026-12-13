import os
import glob
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from monai.losses import DiceFocalLoss

# ================= CONFIG =================
DATA_DIR  = "/home/23bq1a4293/Personal/project/seg_data/pit_adv/processed_sella_05mm"
SAVE_PATH = "/home/23bq1a4293/Personal/project/seg_data/pit_adv/pituitary_sella_zoom_output/best_pituitary_segresmamba_tumor.pth"
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

DEVICE     = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
EPOCHS     = 80
BATCH_SIZE = 2
LR         = 1e-3

# ================= DATASET =================
class PituitarySellaDataset(Dataset):
    def __init__(self, files, augment=False):
        self.files = files
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = torch.load(self.files[idx], weights_only=False)
        if isinstance(data, dict):
            img = data["image"].float()
            lbl = data.get("label", data.get("mask")).long()
        else:
            img, lbl = data[0].float(), data[1].long()

        if lbl.ndim == 4 and lbl.shape[0] > 1:
            tumor = (lbl[0:1] > 0.5).float()
        else:
            if lbl.ndim == 3:
                lbl = lbl.unsqueeze(0)
            tumor = (lbl == 1).float()

        if self.augment:
            if torch.rand(1).item() < 0.5:
                img, tumor = torch.flip(img, [1]), torch.flip(tumor, [1])
            if torch.rand(1).item() < 0.5:
                img, tumor = torch.flip(img, [2]), torch.flip(tumor, [2])
            if torch.rand(1).item() < 0.5:
                img = img * (0.9 + 0.2 * torch.rand(1).item())

        return img, tumor

# ================= SEGRESMAMBA =================
class ResBlock3D(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.InstanceNorm3d(ch), nn.SiLU(inplace=True),
            nn.Conv3d(ch, ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(ch), nn.SiLU(inplace=True),
            nn.Conv3d(ch, ch, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.net(x)

class GatedSSM3D(nn.Module):
    """Bidirectional gated state-space mixing over flattened 3D tokens."""
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.LayerNorm(ch)
        self.in_proj = nn.Linear(ch, ch * 2)
        self.dw_conv = nn.Conv1d(ch, ch, kernel_size=7, padding=3, groups=ch)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(ch, ch)

    def forward(self, x):
        B, C, H, W, D = x.shape
        t = x.flatten(2).transpose(1, 2)  # [B, N, C]
        u, g = self.in_proj(self.norm(t)).chunk(2, dim=-1)
        u_fwd = self.dw_conv(u.transpose(1, 2)).transpose(1, 2)
        u_bwd = torch.flip(self.dw_conv(torch.flip(u, [1]).transpose(1, 2)).transpose(1, 2), [1])
        y = self.out_proj((u_fwd + u_bwd) * self.act(g))
        return x + y.transpose(1, 2).view(B, C, H, W, D)

class SegResMamba(nn.Module):
    def __init__(self, in_ch=2, base=32):
        super().__init__()
        self.stem = nn.Conv3d(in_ch, base, 3, padding=1, bias=False)
        self.enc1 = ResBlock3D(base)
        self.down1 = nn.Conv3d(base, base * 2, 2, stride=2, bias=False)
        self.enc2 = ResBlock3D(base * 2)
        self.down2 = nn.Conv3d(base * 2, base * 4, 2, stride=2, bias=False)
        self.enc3 = ResBlock3D(base * 4)
        self.down3 = nn.Conv3d(base * 4, base * 8, 2, stride=2, bias=False)

        self.bottleneck = nn.Sequential(ResBlock3D(base * 8), GatedSSM3D(base * 8), ResBlock3D(base * 8))

        self.up3 = nn.ConvTranspose3d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ResBlock3D(base * 4)
        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ResBlock3D(base * 2)
        self.up1 = nn.ConvTranspose3d(base * 2, base, 2, stride=2)
        self.dec1 = ResBlock3D(base)
        self.head = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b  = self.bottleneck(self.down3(e3))
        d3 = self.dec3(self.up3(b) + e3)
        d2 = self.dec2(self.up2(d3) + e2)
        d1 = self.dec1(self.up1(d2) + e1)
        return self.head(d1)

# ================= SETUP & TRAIN =================
all_files = sorted(
    glob.glob(os.path.join(DATA_DIR, "*.pt")),
    key=lambda x: int(os.path.basename(x).split(".")[0])
)
train_files, val_files = train_test_split(all_files, test_size=19, random_state=42)

train_loader = DataLoader(PituitarySellaDataset(train_files, augment=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader   = DataLoader(PituitarySellaDataset(val_files, augment=False), batch_size=1, shuffle=False, num_workers=2)

sample_img, _ = PituitarySellaDataset(train_files[:1])[0]
in_ch = sample_img.shape[0]
print(f"Device: {DEVICE} | In Channels: {in_ch} | Train: {len(train_files)} | Unseen Val: {len(val_files)}")

model = SegResMamba(in_ch=in_ch, base=32).to(DEVICE)
loss_fn = DiceFocalLoss(sigmoid=True, lambda_dice=1.0, lambda_focal=1.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda")

def dice_score(p, g):
    inter = np.sum(p * g)
    if np.sum(p) + np.sum(g) == 0:
        return 1.0
    return 2.0 * inter / (np.sum(p) + np.sum(g))

best_dice = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    for img, gt in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
        img, gt = img.to(DEVICE), gt.to(DEVICE)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            loss = loss_fn(model(img), gt)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        epoch_loss += loss.item()

    scheduler.step()
    avg_loss = epoch_loss / len(train_loader)

    if epoch % 5 == 0 or epoch == EPOCHS:
        model.eval()
        scores = []
        with torch.no_grad():
            for img, gt in val_loader:
                img = img.to(DEVICE)
                with torch.amp.autocast("cuda"):
                    prob = torch.sigmoid(model(img)).squeeze().cpu().numpy()
                scores.append(dice_score((prob > 0.5).astype(np.uint8), gt.squeeze().numpy()))
        val_dice = float(np.mean(scores))
        print(f"[Epoch {epoch:02d}] Loss: {avg_loss:.4f} | Val Tumor Dice: {val_dice:.4f}")
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  -> Saved new best SegResMamba Tumor: {SAVE_PATH} ({best_dice:.4f})")