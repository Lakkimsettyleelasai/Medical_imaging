'''
#benckmark inference time for 4-fold TTA with overlap=0.5 on meningioma patients
import os
import glob
import time
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from monai.networks.nets import SegResNet
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete

# ================= CONFIG =================
dataset_root = "/home/23bq1a4293/Personal/project/seg_data/meningioma/BraTS-MEN-Train"
checkpoint   = "/home/23bq1a4293/Personal/project/models/Segmentation/men/best_model_smoothed_4class.pth"
output_csv   = "meningioma_eval_results.csv"

patch_size  = (192, 192, 128)
NUM_CLASSES = 4
device      = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# Post-processing volume thresholds (voxels)
MIN_VOL_NC = 50    # Class 1: Necrotic Core
MIN_VOL_ED = 100   # Class 2: Peritumoral Edema
MIN_VOL_ET = 100   # Class 3: Enhancing Tumor

# ================= LOAD MODEL =================
model = SegResNet(
    spatial_dims=3, in_channels=4,
    out_channels=NUM_CLASSES, init_filters=32
).to(device)
model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
model.eval()
print(f"Model loaded on {device}: {checkpoint}")

# ================= LOADER & POST-PROCESSING =================
def load_case(pid):
    case_path = os.path.join(dataset_root, pid)
    vols = []
    for m in ["t1c", "t1n", "t2f", "t2w"]:
        arr = nib.load(os.path.join(case_path, f"{pid}-{m}.nii.gz")).get_fdata(dtype=np.float32)
        arr = np.clip(arr, 0, 3000) / 3000.0
        vols.append(arr)
    image = np.stack(vols, axis=0)
    label = nib.load(os.path.join(case_path, f"{pid}-seg.nii.gz")).get_fdata(dtype=np.float32).astype(np.uint8)
    return image, label

def apply_post_processing(pred_np):
    pred = pred_np.copy()
    if np.sum(pred == 1) < MIN_VOL_NC:
        pred[pred == 1] = 0
    if np.sum(pred == 2) < MIN_VOL_ED:
        pred[pred == 2] = 0
    if np.sum(pred == 3) < MIN_VOL_ET:
        pred[pred == 3] = 0
    return pred

post_pred  = AsDiscrete(argmax=False, to_onehot=NUM_CLASSES)
post_label = AsDiscrete(to_onehot=NUM_CLASSES)
dm = DiceMetric(include_background=False, reduction="none")

def compute_dice(pred_np, gt_np):
    p = post_pred(torch.from_numpy(pred_np).unsqueeze(0))
    g = post_label(torch.from_numpy(gt_np).unsqueeze(0).long())
    dm([p], [g])
    per_class = [1.0 if np.isnan(v) else float(v) for v in dm.aggregate()[0].tolist()]
    dm.reset()
    return per_class

# ================= EVALUATE ALL PATIENTS =================
all_patients = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(dataset_root, "BraTS-MEN-*")))]
unseen_set = set(all_patients[-300:])
print(f"Found {len(all_patients)} total patients ({len(unseen_set)} unseen).")

rows = []
t_start = time.perf_counter()

for pid in tqdm(all_patients, desc="Evaluating Meningioma"):
    image_np, gt_np = load_case(pid)
    image_tensor = torch.from_numpy(image_np).float().unsqueeze(0).to(device)

    with torch.no_grad(), torch.amp.autocast("cuda"):
        out = sliding_window_inference(
            image_tensor, roi_size=patch_size,
            sw_batch_size=1, predictor=model, overlap=0.25
        )

    raw_pred = torch.argmax(out, dim=1)[0].cpu().numpy().astype(np.uint8)
    pp_pred  = apply_post_processing(raw_pred)

    raw_d = compute_dice(raw_pred, gt_np)
    pp_d  = compute_dice(pp_pred, gt_np)

    rows.append({
        "patient_id": pid,
        "split": "unseen_300" if pid in unseen_set else "train",
        "raw_nc": raw_d[0], "raw_ed": raw_d[1], "raw_et": raw_d[2], "raw_mean": np.mean(raw_d),
        "pp_nc":  pp_d[0],  "pp_ed":  pp_d[1],  "pp_et":  pp_d[2],  "pp_mean":  np.mean(pp_d),
    })

df = pd.DataFrame(rows)
df.to_csv(output_csv, index=False)

def print_summary(title, sub_df):
    print("\n" + "=" * 60)
    print(f"{title} ({len(sub_df)} Patients)")
    print("=" * 60)
    print(f"Raw  -> NC: {sub_df['raw_nc'].mean():.4f} | ED: {sub_df['raw_ed'].mean():.4f} | ET: {sub_df['raw_et'].mean():.4f} | Mean: {sub_df['raw_mean'].mean():.4f}")
    print(f"Post -> NC: {sub_df['pp_nc'].mean():.4f} | ED: {sub_df['pp_ed'].mean():.4f} | ET: {sub_df['pp_et'].mean():.4f} | Mean: {sub_df['pp_mean'].mean():.4f}")
    print("=" * 60)

print_summary("OVERALL ALL PATIENTS", df)
print_summary("UNSEEN 300 PATIENTS", df[df["split"] == "unseen_300"])
print(f"\nSaved per-patient results to {output_csv} | Total time: {time.perf_counter() - t_start:.1f}s")'''
import os
import glob
import time
import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm
from monai.networks.nets import SegResNet
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete

# ================= CONFIG =================
DATASET_ROOT = "/home/23bq1a4293/Personal/project/seg_data/meningioma/BraTS-MEN-Train"
CHECKPOINT   = "/home/23bq1a4293/Personal/project/models/Segmentation/men/best_model_smoothed_4class.pth"

PATCH_SIZE  = (192, 192, 128)
NUM_CLASSES = 4
DEVICE      = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

model = SegResNet(
    spatial_dims=3, in_channels=4, out_channels=NUM_CLASSES, init_filters=32
).to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True))
model.eval()

def load_case(pid):
    case_path = os.path.join(DATASET_ROOT, pid)
    vols = []
    for m in ["t1c", "t1n", "t2f", "t2w"]:
        arr = nib.load(os.path.join(case_path, f"{pid}-{m}.nii.gz")).get_fdata(dtype=np.float32)
        vols.append(np.clip(arr, 0, 3000) / 3000.0)
    lbl = nib.load(os.path.join(case_path, f"{pid}-seg.nii.gz")).get_fdata(dtype=np.float32).astype(np.uint8)
    return np.stack(vols, axis=0), lbl

def predict_4fold_tta(img_t):
    probs = 0
    for dims in [None, [2], [3], [4]]:
        x = torch.flip(img_t, dims=dims) if dims else img_t
        out = sliding_window_inference(x, roi_size=PATCH_SIZE, sw_batch_size=1, predictor=model, overlap=0.5)
        p = torch.softmax(out, dim=1)
        if dims:
            p = torch.flip(p, dims=dims)
        probs += p
    return probs / 4.0

post_pred  = AsDiscrete(argmax=False, to_onehot=NUM_CLASSES)
post_label = AsDiscrete(to_onehot=NUM_CLASSES)
dm = DiceMetric(include_background=False, reduction="none")

all_patients = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(DATASET_ROOT, "BraTS-MEN-*")))]
unseen_pids = all_patients[-300:]

nc_s, ed_s, et_s = [], [], []
t0 = time.perf_counter()

with torch.no_grad():
    for pid in tqdm(unseen_pids, desc="4-Fold TTA (Unseen 300)"):
        img_np, gt_np = load_case(pid)
        img_t = torch.from_numpy(img_np).float().unsqueeze(0).to(DEVICE)
        with torch.amp.autocast("cuda"):
            prob = predict_4fold_tta(img_t)
        pred_np = torch.argmax(prob, dim=1)[0].cpu().numpy().astype(np.uint8)

        p = post_pred(torch.from_numpy(pred_np).unsqueeze(0))
        g = post_label(torch.from_numpy(gt_np).unsqueeze(0).long())
        dm([p], [g])
        d = [1.0 if np.isnan(v) else float(v) for v in dm.aggregate()[0].tolist()]
        dm.reset()
        nc_s.append(d[0]); ed_s.append(d[1]); et_s.append(d[2])

nc_m, ed_m, et_m = np.mean(nc_s), np.mean(ed_s), np.mean(et_s)
print("\n" + "=" * 60)
print(f"UNSEEN 300 PATIENTS — 4-FOLD TTA + OVERLAP 0.5")
print("=" * 60)
print(f"Necrotic Core (NC):   {nc_m:.4f}")
print(f"Edema (ED):           {ed_m:.4f}")
print(f"Enhancing Tumor (ET): {et_m:.4f}")
print(f"Mean Dice:            {np.mean([nc_m, ed_m, et_m]):.4f}")
print(f"Time / Patient:       {(time.perf_counter() - t0) / len(unseen_pids):.2f}s")
print("=" * 60)