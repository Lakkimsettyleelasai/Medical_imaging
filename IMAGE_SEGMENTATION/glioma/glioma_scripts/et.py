import os
import importlib.util
import torch
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from monai.networks.nets import SegResNet
from monai.losses import DiceFocalLoss
from monai.inferers import sliding_window_inference

# ================= CONFIG =================
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
PATCH_SIZE = (128, 128, 128)
BATCH_SIZE = 2
EPOCHS = 100
LR = 5e-5
BASE_CKPT = "models/segresnet_et_only.pth"
SAVE_PATH = "models/segresnet_et_only.pth"
os.makedirs("models", exist_ok=True)

DATASET_PY = "/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/glioma/glioma_scripts/dataset.py"
spec = importlib.util.spec_from_file_location("local_brats_dataset", DATASET_PY)
local_ds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local_ds)

build_dataset_dicts = local_ds.build_dataset_dicts
get_train_val_transforms = local_ds.get_train_val_transforms
MultiTaskBraTSDataset = local_ds.MultiTaskBraTSDataset

FOLDER_MAP = {
    "/home/23bq1a4293/Personal/project/seg_data/glioma/MICCAI_BraTS_2019_Data_Training/HGG": 0,
    "/home/23bq1a4293/Personal/project/seg_data/glioma/MICCAI_BraTS_2019_Data_Training/LGG": 1,
}

# ================= DATA =================
all_dicts = build_dataset_dicts(FOLDER_MAP)
train_dicts, val_dicts = train_test_split(all_dicts, test_size=0.20, random_state=42)

train_transform, val_transform = get_train_val_transforms()
train_ds = MultiTaskBraTSDataset(train_dicts, transform=train_transform)
val_ds = MultiTaskBraTSDataset(val_dicts, transform=val_transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)
print(f"Device: {device} | Train: {len(train_ds)} | Unseen Val: {len(val_ds)}")

# ================= MODEL (TRANSFER FROM segresnet_best_mean.pth) =================
model = SegResNet(
    blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=16,
    in_channels=4, out_channels=1, dropout_prob=0.2
).to(device)

pretrained = torch.load(BASE_CKPT, map_location=device, weights_only=True)
model_dict = model.state_dict()
matched = {k: v for k, v in pretrained.items() if k in model_dict and v.shape == model_dict[k].shape}
model_dict.update(matched)
model.load_state_dict(model_dict)
print(f"Transferred {len(matched)}/{len(model_dict)} layers from {BASE_CKPT}")

loss_fn = DiceFocalLoss(sigmoid=True, lambda_dice=1.0, lambda_focal=1.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda")

def crop_et_patch(img, et_gt, patch_size=(128, 128, 128)):
    """Crop a 128^3 patch centered on an ET voxel when ET is present."""
    _, _, H, W, D = img.shape
    ph, pw, pd = patch_size
    pos = torch.nonzero(et_gt[0, 0] > 0, as_tuple=False)
    if len(pos) > 0:
        idx = torch.randint(0, len(pos), (1,)).item()
        cz, cy, cx = pos[idx].tolist()
    else:
        cz, cy, cx = H // 2, W // 2, D // 2

    z0 = max(0, min(cz - ph // 2, H - ph))
    y0 = max(0, min(cy - pw // 2, W - pw))
    x0 = max(0, min(cx - pd // 2, D - pd))
    return img[:, :, z0:z0+ph, y0:y0+pw, x0:x0+pd], et_gt[:, :, z0:z0+ph, y0:y0+pw, x0:x0+pd]

def dice_score(p, g):
    inter = np.sum(p * g)
    if np.sum(p) + np.sum(g) == 0:
        return 1.0
    return 2.0 * inter / (np.sum(p) + np.sum(g))

# ================= TRAIN LOOP =================
best_et = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    for img, seg, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
        img = img.to(device)
        et_gt = seg[:, 2:3].to(device)

        # Sample ET-centered patch per item in batch
        imgs_p, gts_p = [], []
        for b in range(img.shape[0]):
            ip, gp = crop_et_patch(img[b:b+1], et_gt[b:b+1], PATCH_SIZE)
            imgs_p.append(ip)
            gts_p.append(gp)
        img_p = torch.cat(imgs_p, dim=0)
        gt_p = torch.cat(gts_p, dim=0)

        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            logits = model(img_p)
            loss = loss_fn(logits, gt_p)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        epoch_loss += loss.item()

    scheduler.step()
    avg_loss = epoch_loss / len(train_loader)

    if epoch % 5 == 0 or epoch == EPOCHS:
        model.eval()
        et_scores = []
        with torch.no_grad():
            for img, seg, _ in val_loader:
                img = img.to(device)
                gt = seg[0, 2].numpy()
                with torch.amp.autocast("cuda"):
                    logits = sliding_window_inference(img, roi_size=PATCH_SIZE, sw_batch_size=1, predictor=model, overlap=0.5)
                    prob = torch.sigmoid(logits).squeeze().cpu().numpy()
                pred = (prob > 0.45).astype(np.uint8)
                if np.sum(pred) < 200:
                    pred[:] = 0
                et_scores.append(dice_score(pred, gt))
        val_et = float(np.mean(et_scores))
        print(f"[Epoch {epoch:02d}] Loss: {avg_loss:.4f} | Val ET: {val_et:.4f}")
        if val_et > best_et:
            best_et = val_et
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  -> Saved new best ET Specialist: {SAVE_PATH} ({best_et:.4f})")