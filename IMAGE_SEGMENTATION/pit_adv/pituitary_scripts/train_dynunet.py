import os
import glob
import torch
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from monai.networks.nets import DynUNet
from monai.losses import DiceFocalLoss

# ================= CONFIG =================
DATA_DIR = "/home/23bq1a4293/Personal/project/seg_data/pit_adv/processed_sella_05mm"
SAVE_PATH = "/home/23bq1a4293/Personal/project/seg_data/pit_adv/pituitary_sella_zoom_output/best_pituitary_dynunet_tumor_specialist.pth"
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
EPOCHS = 80
BATCH_SIZE = 2
LR = 1e-3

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

        # Extract Pituitary Tumor only (class 1) -> [1, H, W, D]
        if lbl.ndim == 4 and lbl.shape[0] > 1:
            tumor = (lbl[0:1] > 0.5).float()
        else:
            if lbl.ndim == 3:
                lbl = lbl.unsqueeze(0)
            tumor = (lbl == 1).float()

        if self.augment:
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[1])
                tumor = torch.flip(tumor, dims=[1])
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])
                tumor = torch.flip(tumor, dims=[2])
            if torch.rand(1).item() < 0.5:
                img = img * (0.9 + 0.2 * torch.rand(1).item())

        return img, tumor

all_files = sorted(
    glob.glob(os.path.join(DATA_DIR, "*.pt")),
    key=lambda x: int(os.path.basename(x).split(".")[0])
)
train_files, val_files = train_test_split(all_files, test_size=19, random_state=42)

train_loader = DataLoader(PituitarySellaDataset(train_files, augment=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader   = DataLoader(PituitarySellaDataset(val_files, augment=False), batch_size=1, shuffle=False, num_workers=2)

# Detect input channels from first sample
sample_img, _ = PituitarySellaDataset(train_files[:1])[0]
in_ch = sample_img.shape[0]
print(f"Device: {DEVICE} | In Channels: {in_ch} | Train: {len(train_files)} | Unseen Val: {len(val_files)}")

# ================= DYNUNET (nnU-Net-style 3D U-Net) =================
model = DynUNet(
    spatial_dims=3,
    in_channels=in_ch,
    out_channels=1,
    kernel_size=[[3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]],
    strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
    upsample_kernel_size=[[2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
    filters=[32, 64, 128, 256, 320],
    norm_name="INSTANCE",
    deep_supervision=False,
    res_block=True,
).to(DEVICE)

loss_fn = DiceFocalLoss(sigmoid=True, lambda_dice=1.0, lambda_focal=1.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda")

def dice_score(p, g):
    inter = np.sum(p * g)
    if np.sum(p) + np.sum(g) == 0:
        return 1.0
    return 2.0 * inter / (np.sum(p) + np.sum(g))

# ================= TRAIN LOOP =================
best_dice = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    for img, gt in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
        img, gt = img.to(DEVICE), gt.to(DEVICE)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            logits = model(img)
            loss = loss_fn(logits, gt)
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
                pred = (prob > 0.5).astype(np.uint8)
                scores.append(dice_score(pred, gt.squeeze().numpy()))
        val_dice = float(np.mean(scores))
        print(f"[Epoch {epoch:02d}] Loss: {avg_loss:.4f} | Val Tumor Dice: {val_dice:.4f}")
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  -> Saved new best DynUNet Tumor Specialist: {SAVE_PATH} ({best_dice:.4f})")