import time
import importlib.util
import torch
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from monai.inferers import sliding_window_inference
from monai.networks.nets import SwinUNETR, SegResNet

# ================= CONFIG =================
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
PATCH_SIZE = (128, 128, 128)
OVERLAP = 0.5

SWIN_CKPT = "/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/glioma/models/swin_best_mean.pth"
SEGRESNET_CKPT = "/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/glioma/models/segresnet_best_mean.pth"
TC_SPEC_CKPT = "/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/glioma/glioma_scripts/models/segresnet_tc_et_specialist.pth"
ET_SPEC_CKPT = "/home/23bq1a4293/Personal/project/IMAGE_SEGMENTATION/glioma/glioma_scripts/models/segresnet_et_only.pth"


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

# ================= LOAD MODELS =================
print("Loading all 4 models...")
swin = SwinUNETR(in_channels=4, out_channels=3, feature_size=48, use_checkpoint=True).to(device)
swin.load_state_dict(torch.load(SWIN_CKPT, map_location=device, weights_only=True))
swin.eval()

segresnet = SegResNet(
    blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=16,
    in_channels=4, out_channels=3, dropout_prob=0.2
).to(device)
segresnet.load_state_dict(torch.load(SEGRESNET_CKPT, map_location=device, weights_only=True))
segresnet.eval()

tc_spec = SegResNet(
    blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=32,
    in_channels=4, out_channels=2, dropout_prob=0.2
).to(device)
tc_spec.load_state_dict(torch.load(TC_SPEC_CKPT, map_location=device, weights_only=True))
tc_spec.eval()

et_spec = SegResNet(
    blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=16,
    in_channels=4, out_channels=1, dropout_prob=0.2
).to(device)
et_spec.load_state_dict(torch.load(ET_SPEC_CKPT, map_location=device, weights_only=True))
et_spec.eval()

# ================= TEST SPLIT =================
all_dicts = build_dataset_dicts(FOLDER_MAP)
_, test_dicts = train_test_split(all_dicts, test_size=0.20, random_state=42)
_, val_transform = get_train_val_transforms()
test_ds = MultiTaskBraTSDataset(test_dicts, transform=val_transform)
test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2)

def predict_tta(model, img):
    probs = 0
    for dims in [None, [2], [3], [4]]:
        x = torch.flip(img, dims=dims) if dims else img
        logits = sliding_window_inference(x, roi_size=PATCH_SIZE, sw_batch_size=1, predictor=model, overlap=OVERLAP)
        p = torch.sigmoid(logits)
        if dims:
            p = torch.flip(p, dims=dims)
        probs += p
    return probs / 4.0

def timed_tta(model, img):
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.amp.autocast("cuda"):
        out = predict_tta(model, img)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out.squeeze(0).cpu().numpy(), time.perf_counter() - t0

def dice_score(p, g):
    inter = np.sum(p * g)
    if np.sum(p) + np.sum(g) == 0:
        return 1.0
    return 2.0 * inter / (np.sum(p) + np.sum(g))

# ================= CACHE PREDICTIONS & TIMINGS =================
cached = []
times = {"swin": [], "seg": [], "tc": [], "et": []}

print(f"Running 4-fold TTA & timing across {len(test_ds)} unseen test patients...")
with torch.no_grad():
    for img, seg, _ in tqdm(test_loader, desc="Benchmarking"):
        img = img.to(device)
        gt = seg.numpy()[0]

        p_swin, t_swin = timed_tta(swin, img)
        p_seg, t_seg = timed_tta(segresnet, img)
        p_tc, t_tc = timed_tta(tc_spec, img)
        p_et, t_et = timed_tta(et_spec, img)

        times["swin"].append(t_swin)
        times["seg"].append(t_seg)
        times["tc"].append(t_tc)
        times["et"].append(t_et)
        cached.append((p_swin, p_seg, p_tc, p_et[0], gt))

t_avg = {k: float(np.mean(v)) for k, v in times.items()}

def eval_combo(name, time_s, prob_fn):
    wt_s, tc_s, et_s = [], [], []
    for p_swin, p_seg, p_tc, p_et, gt in cached:
        wt_p, tc_p, et_p = prob_fn(p_swin, p_seg, p_tc, p_et)
        pred_wt = (wt_p > 0.5).astype(np.uint8) if wt_p is not None else None
        pred_tc = (tc_p > 0.5).astype(np.uint8) if tc_p is not None else None
        pred_et = (et_p > 0.45).astype(np.uint8) if et_p is not None else None
        if pred_et is not None and np.sum(pred_et) < 200:
            pred_et[:] = 0

        if pred_wt is not None:
            wt_s.append(dice_score(pred_wt, gt[1]))
        if pred_tc is not None:
            tc_s.append(dice_score(pred_tc, gt[0]))
        if pred_et is not None:
            et_s.append(dice_score(pred_et, gt[2]))

    wt_str = f"{np.mean(wt_s):.4f}" if wt_s else "  --  "
    tc_str = f"{np.mean(tc_s):.4f}" if tc_s else "  --  "
    et_str = f"{np.mean(et_s):.4f}" if et_s else "  --  "
    vals = [np.mean(s) for s in (wt_s, tc_s, et_s) if s]
    mean_str = f"{np.mean(vals):.4f}"
    print(f"{name:<44} | {wt_str:<7} | {tc_str:<7} | {et_str:<7} | {mean_str:<7} | {time_s:>6.2f}s")

print("\n" + "=" * 95)
print(f"{'Scenario':<44} | {'WT':<7} | {'TC':<7} | {'ET':<7} | {'Mean':<7} | {'Time/Pt'}")
print("=" * 95)

# 1. INDIVIDUAL MODELS
eval_combo("1) SwinUNETR", t_avg["swin"], lambda sw, sg, tc, et: (sw[1], sw[0], sw[2]))
eval_combo("1) SegResNet", t_avg["seg"], lambda sw, sg, tc, et: (sg[1], sg[0], sg[2]))
eval_combo("1) TC+ET Specialist", t_avg["tc"], lambda sw, sg, tc, et: (None, tc[0], tc[1]))
eval_combo("1) ET-Only Specialist", t_avg["et"], lambda sw, sg, tc, et: (None, None, et))
print("-" * 95)

# 2. 2-MODEL COMBINATIONS
eval_combo("2) Swin + SegResNet (50/50)", t_avg["swin"] + t_avg["seg"],
           lambda sw, sg, tc, et: ((sw[1]+sg[1])/2, (sw[0]+sg[0])/2, (sw[2]+sg[2])/2))
eval_combo("2) Swin + TC+ET Spec (w=0.2)", t_avg["swin"] + t_avg["tc"],
           lambda sw, sg, tc, et: (sw[1], 0.8*sw[0]+0.2*tc[0], 0.8*sw[2]+0.2*tc[1]))
eval_combo("2) SegResNet + TC+ET Spec (w=0.2)", t_avg["seg"] + t_avg["tc"],
           lambda sw, sg, tc, et: (sg[1], 0.8*sg[0]+0.2*tc[0], 0.8*sg[2]+0.2*tc[1]))
eval_combo("2) Swin + ET-Only (w_et=0.2)", t_avg["swin"] + t_avg["et"],
           lambda sw, sg, tc, et: (sw[1], sw[0], 0.8*sw[2]+0.2*et))
eval_combo("2) SegResNet + ET-Only (w_et=0.2)", t_avg["seg"] + t_avg["et"],
           lambda sw, sg, tc, et: (sg[1], sg[0], 0.8*sg[2]+0.2*et))
print("-" * 95)

# 3. 3-MODEL & 4-MODEL COMBINATIONS
eval_combo("3) Swin + SegResNet + TC+ET (w=0.1)", t_avg["swin"] + t_avg["seg"] + t_avg["tc"],
           lambda sw, sg, tc, et: ((sw[1]+sg[1])/2, 0.9*((sw[0]+sg[0])/2)+0.1*tc[0], 0.9*((sw[2]+sg[2])/2)+0.1*tc[1]))
eval_combo("3) Swin + SegResNet + ET-Only (w_et=0.2)", t_avg["swin"] + t_avg["seg"] + t_avg["et"],
           lambda sw, sg, tc, et: ((sw[1]+sg[1])/2, (sw[0]+sg[0])/2, 0.8*((sw[2]+sg[2])/2)+0.2*et))
eval_combo("3) Swin + SegResNet + ET-Only (w_et=0.3)", t_avg["swin"] + t_avg["seg"] + t_avg["et"],
           lambda sw, sg, tc, et: ((sw[1]+sg[1])/2, (sw[0]+sg[0])/2, 0.7*((sw[2]+sg[2])/2)+0.3*et))
eval_combo("4) All 4 (w_tc=0.1, w_et=0.2)", t_avg["swin"] + t_avg["seg"] + t_avg["tc"] + t_avg["et"],
           lambda sw, sg, tc, et: ((sw[1]+sg[1])/2, 0.9*((sw[0]+sg[0])/2)+0.1*tc[0], 0.8*((sw[2]+sg[2])/2)+0.2*et))
print("=" * 95)