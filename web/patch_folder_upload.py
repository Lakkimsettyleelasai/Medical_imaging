from pathlib import Path

p = Path("app.py")
txt = p.read_text()

# 1) Add folder loader helper right before "def run_pipeline("
loader_code = '''
def load_patient_input(disease, files):
    """Accepts a Gradio directory upload (list of paths) or single .npz/.pt file."""
    if not files:
        return None, None
    paths = [Path(f) for f in (files if isinstance(files, list) else [files])]

    # Direct .npz / .pt support if present
    for fp in paths:
        if fp.suffix == ".npz":
            d = np.load(fp)
            arr = (d["image"] if "image" in d else d["volume"]).astype(np.float32)
            return arr, None
        if fp.suffix == ".pt":
            d = torch.load(fp, weights_only=False)
            arr = (d["image"] if isinstance(d, dict) else d[0]).numpy().astype(np.float32)
            return arr, None

    # Otherwise load raw NIfTI files from the uploaded patient folder
    niis = [fp for fp in paths if fp.name.lower().endswith((".nii", ".nii.gz"))]
    niis = [fp for fp in niis if not any(k in fp.name.lower() for k in ("seg", "mask", "label", "groundtruth"))]
    if not niis:
        return None, "No `.nii`, `.nii.gz`, `.npz`, or `.pt` files found in upload."

    def find_mod(patterns):
        for pat in patterns:
            for fp in niis:
                if pat in fp.name.lower():
                    return fp
        return None

    def read_nii(fp):
        return nib.as_closest_canonical(nib.load(str(fp))).get_fdata(dtype=np.float32)

    def zscore(v):
        fg = v > 0
        if fg.sum() < 50:
            return v
        out = np.zeros_like(v, dtype=np.float32)
        out[fg] = (v[fg] - v[fg].mean()) / (v[fg].std() + 1e-8)
        return out

    if disease == "Glioma":
        t1   = find_mod(["_t1.nii", "-t1n.nii"])
        t1c  = find_mod(["_t1ce.nii", "-t1c.nii"])
        t2   = find_mod(["_t2.nii", "-t2w.nii"])
        fl   = find_mod(["_flair.nii", "-t2f.nii"])
        picked = [m for m in (t1, t1c, t2, fl) if m is not None]
        if len(picked) < 4:
            return None, f"Glioma needs 4 modalities (t1, t1ce, t2, flair). Found {len(picked)}: {[x.name for x in niis]}"
        return np.stack([zscore(read_nii(m)) for m in picked], axis=0), None

    if disease == "Meningioma":
        t1c = find_mod(["-t1c.nii", "t1ce.nii"])
        t1n = find_mod(["-t1n.nii", "_t1.nii"])
        t2f = find_mod(["-t2f.nii", "flair.nii"])
        t2w = find_mod(["-t2w.nii", "_t2.nii"])
        picked = [m for m in (t1c, t1n, t2f, t2w) if m is not None]
        if len(picked) < 4:
            return None, f"Meningioma needs 4 modalities (t1c, t1n, t2f, t2w). Found {len(picked)}: {[x.name for x in niis]}"
        return np.stack([np.clip(read_nii(m), 0, 3000) / 3000.0 for m in picked], axis=0), None

    if disease == "Multiple Sclerosis":
        fl = find_mod(["flair"])
        t1 = find_mod(["t1"])
        t2 = find_mod(["t2"])
        if not (fl and t1 and t2):
            return None, f"MS needs FLAIR, T1, T2. Found: {[x.name for x in niis]}"
        f_a, t1_a, t2_a = zscore(read_nii(fl)), zscore(read_nii(t1)), zscore(read_nii(t2))
        return np.stack([f_a, t1_a, t2_a, f_a - t1_a], axis=0), None

    if disease == "Brain Metastases":
        if len(niis) < 4:
            return None, f"Metastases needs 5-ch `.npz` or 4+ NIfTI modalities. Found: {[x.name for x in niis]}"
        vols = [zscore(read_nii(m)) for m in sorted(niis)[:5]]
        while len(vols) < 5:
            vols.append(vols[0])
        return np.stack(vols, axis=0), None

    # Pituitary / Vestibular Schwannoma (single T1 / ceT1)
    fp = find_mod(["cet1", "t1c", "t1"]) or niis[0]
    return zscore(read_nii(fp)), None
'''

# Insert loader before run_pipeline
rp_idx = txt.find("def run_pipeline(")
assert rp_idx != -1, "Could not find def run_pipeline("
txt = txt[:rp_idx] + loader_code + "\n" + txt[rp_idx:]

# 2) Update run_pipeline to use load_patient_input
old_head = '''def run_pipeline(disease, file_path):
    if file_path is None:
        return None, None, gr.update(maximum=100, value=50), "Please upload a `.npz` (or `.pt` for Pituitary) file."
    if file_path.endswith(".npz"):
        arr = np.load(file_path)["image"].astype(np.float32)
    elif file_path.endswith(".pt"):
        d = torch.load(file_path, weights_only=False)
        arr = (d["image"] if isinstance(d, dict) else d[0]).numpy().astype(np.float32)
    else:
        return None, None, gr.update(maximum=100, value=50), "Unsupported file format. Upload `.npz` or `.pt`."'''

new_head = '''def run_pipeline(disease, files):
    arr, err = load_patient_input(disease, files)
    if arr is None:
        return None, None, gr.update(maximum=100, value=50), err or "Please upload a patient folder or `.npz`/`.pt` file."'''

assert old_head in txt, "Could not match old run_pipeline header"
txt = txt.replace(old_head, new_head)

# 3) Change Tab 2 gr.File to accept a whole directory
old_file = 'file_in = gr.File(label="Upload Preprocessed Scan (.npz / .pt for Pituitary)", file_types=[".npz", ".pt"])'
new_file = 'file_in = gr.File(label="Upload Whole Patient Folder (NIfTI / .npz / .pt)", file_count="directory")'
assert old_file in txt, "Could not find Tab 2 file_in"
txt = txt.replace(old_file, new_file)

p.write_text(txt)
print("✅ Tab 2 updated to accept whole patient folders!")
