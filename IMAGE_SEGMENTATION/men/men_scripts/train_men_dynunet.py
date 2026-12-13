import os
import glob
import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from monai.networks.nets import DynUNet
from monai.losses import DiceFocalLoss
from monai.inferers import sliding_window_inference

# ================= CONFIG =================
DATASET_ROOT = "/home/23bq1a4293/Personal/project/seg_data/meningioma/BraTS-MEN-Train"
SAVE_PATH    = "/home/23bq1a4293/Personal/project/models/Segmentation/men/best_men_dynunet_nc_et.pth"
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

DEVICE     = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
PATCH_SIZE = (192, 192, 128)
EPOCHS     = 60
BATCH_SIZE = 2
LR         = 1e-3

# ================= DATASET =================
class BraTSMenNCETDataset(Dataset):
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
            arr = np.clip(arr, 0, 3000) / 3000.0
            vols.append(arr)
        img = np.stack(vols, axis=0)
        lbl = nib.load(os.path.join(case_path, f"{pid}-seg.nii.gz")).get_fdata(dtype=np.float32).astype(np.uint8)

        # 2-channel target: ch0 = NC (label 1), ch1 = ET (label 3)
        nc = (lbl == 1).astype(np.float32)
        et = (lbl == 3).astype(np.float32)
        target = np.stack([nc, et], axis=0)

        img_t = torch.from_numpy(img)
        tgt_t = torch.from_numpy(target)

        if self.augment:
            _, H, W, D = img_t.shape
            ph, pw, pd = PATCH_SIZE
            pos = torch.nonzero((tgt_t[0] > 0) | (tgt_t[1] > 0), as_tuple=False)
            if len(pos) > 0:
                c = pos[torch.randint(0, len(pos), (1,)).item()].tolist()
            else:
                c = [H // 2, W // 2, D // 2]

            z0 = max(0, min(c[0] - ph // 2, H - ph))
            y0 = max(0, min(c[1] - pw // 2, W - pw))
            x0 = max(0, min(c[2] - pd // 2, D - pd))
            img_t = img_t[:, z0:z0+ph, y0:y0+pw, x0:x0+pd]
            tgt_t = tgt_t[:, z0:z0+ph, y0:y0+pw, x0:x0+pd]

            if torch.rand(1).item() < 0.5:
                img_t, tgt_t = torch.flip(img_t, [1]), torch.flip(tgt_t, [1])
            if torch.rand(1).item() < 0.5:
                img_t, tgt_t = torch.flip(img_t, [2]), torch.flip(tgt_t, [2])

        return img_t.float(), tgt_t.float()

all_patients = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(DATASET_ROOT, "BraTS-MEN-*")))]
train_pids = all_patients[:-300]
val_pids   = all_patients[-300:]
print(f"Device: {DEVICE} | Train: {len(train_pids)} | Unseen Val: {len(val_pids)}")

train_loader = DataLoader(BraTSMenNCETDataset(train_pids, augment=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader   = DataLoader(BraTSMenNCETDataset(val_pids, augment=False), batch_size=1, shuffle=False, num_workers=2)

# ================= MODEL & LOSS =================
model = DynUNet(
    spatial_dims=3, in_channels=4, out_channels=2,
    kernel_size=[[3, 3, 3]] * 5,
    strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
    upsample_kernel_size=[[2, 2, 2]] * 4,
    filters=[32, 64, 128, 256, 320],
    norm_name="INSTANCE", deep_supervision=False, res_block=True,
).to(DEVICE)

loss_fn   = DiceFocalLoss(sigmoid=True, lambda_dice=1.0, lambda_focal=1.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler    = torch.amp.GradScaler("cuda")

def dice_score(p, g):
    inter = np.sum(p * g)
    return 1.0 if (np.sum(p) + np.sum(g) == 0) else 2.0 * inter / (np.sum(p) + np.sum(g))

best_mean = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    for img, tgt in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
        img, tgt = img.to(DEVICE), tgt.to(DEVICE)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            loss = loss_fn(model(img), tgt)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        epoch_loss += loss.item()

    scheduler.step()
    avg_loss = epoch_loss / len(train_loader)

    if epoch % 5 == 0 or epoch == EPOCHS:
        model.eval()
        nc_s, et_s = [], []
        with torch.no_grad():
            for img, tgt in val_loader:
                img = img.to(DEVICE)
                with torch.amp.autocast("cuda"):
                    out = sliding_window_inference(img, roi_size=PATCH_SIZE, sw_batch_size=1, predictor=model, overlap=0.25)
                    prob = torch.sigmoid(out)[0].cpu().numpy()
                gt = tgt[0].numpy()
                nc_s.append(dice_score((prob[0] > 0.5).astype(np.uint8), gt[0]))
                et_s.append(dice_score((prob[1] > 0.5).astype(np.uint8), gt[1]))

        nc_m, et_m = np.mean(nc_s), np.mean(et_s)
        mean_d = np.mean([nc_m, et_m])
        print(f"[Epoch {epoch:02d}] Loss: {avg_loss:.4f} | Val NC: {nc_m:.4f} | Val ET: {et_m:.4f} | Mean: {mean_d:.4f}")
        if mean_d > best_mean:
            best_mean = mean_d
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  -> Saved new best Men NC+ET DynUNet: {SAVE_PATH} ({best_mean:.4f})")