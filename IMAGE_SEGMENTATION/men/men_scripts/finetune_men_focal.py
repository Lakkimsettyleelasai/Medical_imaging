import os
import glob
import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from monai.networks.nets import SegResNet
from monai.losses import DiceFocalLoss
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete

# ================= CONFIG =================
DATASET_ROOT = "/home/23bq1a4293/Personal/project/seg_data/meningioma/BraTS-MEN-Train"
BASE_CKPT    = "/home/23bq1a4293/Personal/project/models/Segmentation/men/best_model_smoothed_4class.pth"
SAVE_PATH    = "/home/23bq1a4293/Personal/project/models/Segmentation/men/best_model_focal_4class.pth"

DEVICE      = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
PATCH_SIZE  = (192, 192, 128)
NUM_CLASSES = 4
EPOCHS      = 30
BATCH_SIZE  = 2
LR          = 5e-5

# ================= DATASET =================
class BraTSMenDataset(Dataset):
    def __init__(self, pids, augment=False):
        self.pids = pids
        self.augment = augment

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, idx):
        pid = self.pids[idx]
        case_path = os.path.join(DATASET_ROOT, pid)
        vols = []
        for m in ["t1c", "t1n", "t2f", "t2w"]:
            arr = nib.load(os.path.join(case_path, f"{pid}-{m}.nii.gz")).get_fdata(dtype=np.float32)
            vols.append(np.clip(arr, 0, 3000) / 3000.0)
        img = np.stack(vols, axis=0)
        lbl = nib.load(os.path.join(case_path, f"{pid}-seg.nii.gz")).get_fdata(dtype=np.float32).astype(np.int64)

        img_t = torch.from_numpy(img)
        lbl_t = torch.from_numpy(lbl).unsqueeze(0)

        if self.augment:
            _, H, W, D = img_t.shape
            ph, pw, pd = PATCH_SIZE
            pos = torch.nonzero((lbl_t[0] == 1) | (lbl_t[0] == 3), as_tuple=False)
            if len(pos) == 0:
                pos = torch.nonzero(lbl_t[0] > 0, as_tuple=False)
            c = pos[torch.randint(0, len(pos), (1,)).item()].tolist() if len(pos) > 0 else [H // 2, W // 2, D // 2]

            z0 = max(0, min(c[0] - ph // 2, H - ph))
            y0 = max(0, min(c[1] - pw // 2, W - pw))
            x0 = max(0, min(c[2] - pd // 2, D - pd))
            img_t = img_t[:, z0:z0+ph, y0:y0+pw, x0:x0+pd]
            lbl_t = lbl_t[:, z0:z0+ph, y0:y0+pw, x0:x0+pd]

            if torch.rand(1).item() < 0.5:
                img_t, lbl_t = torch.flip(img_t, [1]), torch.flip(lbl_t, [1])
            if torch.rand(1).item() < 0.5:
                img_t, lbl_t = torch.flip(img_t, [2]), torch.flip(lbl_t, [2])

        return img_t.float(), lbl_t.long()

all_patients = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(DATASET_ROOT, "BraTS-MEN-*")))]
train_pids = all_patients[:-300]
val_pids   = all_patients[-300:]
print(f"Device: {DEVICE} | Train: {len(train_pids)} | Unseen Val: {len(val_pids)}")

train_loader = DataLoader(BraTSMenDataset(train_pids, augment=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader   = DataLoader(BraTSMenDataset(val_pids, augment=False), batch_size=1, shuffle=False, num_workers=2)

# ================= MODEL & LOSS =================
model = SegResNet(spatial_dims=3, in_channels=4, out_channels=NUM_CLASSES, init_filters=32).to(DEVICE)
model.load_state_dict(torch.load(BASE_CKPT, map_location=DEVICE, weights_only=True))
print(f"Loaded pretrained weights from {BASE_CKPT}")

loss_fn   = DiceFocalLoss(to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_focal=1.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler    = torch.amp.GradScaler("cuda")

post_pred  = AsDiscrete(argmax=True, to_onehot=NUM_CLASSES)
post_label = AsDiscrete(to_onehot=NUM_CLASSES)
dm = DiceMetric(include_background=False, reduction="none")

best_mean = 0.8703
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    for img, lbl in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
        img, lbl = img.to(DEVICE), lbl.to(DEVICE)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            loss = loss_fn(model(img), lbl)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        epoch_loss += loss.item()

    scheduler.step()
    avg_loss = epoch_loss / len(train_loader)

    if epoch % 5 == 0 or epoch == EPOCHS:
        model.eval()
        nc_s, ed_s, et_s = [], [], []
        with torch.no_grad():
            for img, lbl in val_loader:
                img = img.to(DEVICE)
                with torch.amp.autocast("cuda"):
                    out = sliding_window_inference(img, roi_size=PATCH_SIZE, sw_batch_size=1, predictor=model, overlap=0.25)
                p = post_pred(out[0].cpu())
                g = post_label(lbl[0])
                dm([p], [g])
                d = [1.0 if np.isnan(v) else float(v) for v in dm.aggregate()[0].tolist()]
                dm.reset()
                nc_s.append(d[0]); ed_s.append(d[1]); et_s.append(d[2])

        nc_m, ed_m, et_m = np.mean(nc_s), np.mean(ed_s), np.mean(et_s)
        mean_d = np.mean([nc_m, ed_m, et_m])
        print(f"[Epoch {epoch:02d}] Loss: {avg_loss:.4f} | NC: {nc_m:.4f} | ED: {ed_m:.4f} | ET: {et_m:.4f} | Mean: {mean_d:.4f}")
        if mean_d > best_mean:
            best_mean = mean_d
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  -> Saved new best Focal SegResNet: {SAVE_PATH} ({best_mean:.4f})")