from pathlib import Path

p = Path("app.py")
txt = p.read_text()

# 1) Add Stage-1 imports right after "import gradio as gr"
imports_block = """import sys
import joblib
import nibabel as nib
sys.path.insert(0, "/home/23bq1a4293/Personal/project/IMAGE_CLASSIFICATION/Classification_Scripts")
from cla_6class_v2 import extract_features_v2
from cla_6class_v3 import extract_features_v3

def get_classifier():
    if "clf" not in MODEL_CACHE:
        MODEL_CACHE["clf"] = joblib.load(PATHS["clf_6class"])
    return MODEL_CACHE["clf"]

def classify_scan(file_path):
    if file_path is None:
        return None, "Please upload a **skull-stripped** `.nii.gz` or `.npz` scan.", gr.update()
    if file_path.endswith(".npz"):
        d = np.load(file_path)
        vol = d["volume"] if "volume" in d else (d["image"][0] if d["image"].ndim == 4 else d["image"])
    else:
        nii = nib.as_closest_canonical(nib.load(file_path))
        arr = nii.get_fdata(dtype=np.float32)
        zooms = nii.header.get_zooms()[:3]
        if not np.allclose(zooms, (1.0, 1.0, 1.0), atol=0.05):
            arr = ndi.zoom(arr, zooms, order=1)
        fg = arr > 0
        coords = np.argwhere(fg)
        mn = np.maximum(0, coords.min(axis=0) - 2)
        mx = np.minimum(arr.shape, coords.max(axis=0) + 3)
        arr = arr[mn[0]:mx[0], mn[1]:mx[1], mn[2]:mx[2]]
        p99 = np.percentile(arr[arr > 0], 99.5)
        vol = np.clip(arr, 0, p99) / (p99 + 1e-8)

    f2 = extract_features_v2(vol)
    f3 = extract_features_v3(vol)
    if not f2 or not f3:
        return None, "Could not extract features from scan.", gr.update()
    merged = dict(f2)
    for k, v in f3.items():
        if k not in merged:
            merged[k] = v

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
        msg = f"### Predicted: **HEALTHY** (`{prob_dict[pred_cls]*100:.1f}%`)\\nNo Stage-2 segmentation required."
        return prob_dict, msg, gr.update()
    elif pred_cls in ("pituitary", "vestibular_schwannoma"):
        msg = (
            f"### Predicted: **{pred_cls.upper()}** (`{prob_dict[pred_cls]*100:.1f}%`)\\n"
            f"⚠️ **Clinical Rollback Rule:** Switch to **Tab 2** and upload the **ORIGINAL un-stripped scan** so the sella/cochlea stay intact!"
        )
        return prob_dict, msg, gr.update(value=map_dd[pred_cls])
    else:
        msg = f"### Predicted: **{pred_cls.upper()}** (`{prob_dict[pred_cls]*100:.1f}%`)\\nAuto-selected **{map_dd[pred_cls]}** in Tab 2."
        return prob_dict, msg, gr.update(value=map_dd[pred_cls])
"""

# Replace UI block cleanly
idx = txt.find('with gr.Blocks(')
assert idx != -1, "Could not find gr.Blocks in app.py"

new_ui = imports_block + """
with gr.Blocks(title="Multi-Disease 3D Brain MRI Suite") as demo:
    gr.Markdown(f"# Multi-Disease 3D Brain MRI Analysis Suite\\n`ENV={ENV}` | `DEVICE={DEVICE}`")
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
                file_in = gr.File(label="Upload Preprocessed Scan (.npz / .pt for Pituitary)", file_types=[".npz", ".pt"])
                run_btn = gr.Button("Run Segmentation", variant="primary")
            info_md = gr.Markdown("")
            z_slider = gr.Slider(0, 100, value=50, step=1, label="Axial Z-Slice")
            plot_out = gr.Plot(label="Segmentation Viewer")
            run_btn.click(run_pipeline, [disease_dd, file_in], [state, plot_out, z_slider, info_md])
            z_slider.change(render_slice, [state, z_slider], [plot_out])

    clf_btn.click(classify_scan, [clf_in], [clf_probs, clf_msg, disease_dd])

if __name__ == "__main__":
    demo.launch(share=True)
"""

p.write_text(txt[:idx] + new_ui)
print("✅ Stage-1 Gateway Classifier added to app.py!")
