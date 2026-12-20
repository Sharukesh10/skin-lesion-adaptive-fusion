"""Streamlit demo: Explainable Skin Lesion Classification Using Adaptive Image–Metadata Fusion.

Run from the repository root:
    streamlit run app/streamlit_app.py

CPU-only and 8 GB-RAM friendly: the model + preprocessor are cached with ``st.cache_resource``,
inference runs under ``torch.inference_mode`` and Grad-CAM hooks are removed after every call.
"""
from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.data.preprocessing import MetadataPreprocessor, denormalize, get_eval_transforms  # noqa: E402
from src.explainability.gradcam import GradCAM, colorize, overlay_heatmap  # noqa: E402
from src.models.classifier import load_model_from_checkpoint  # noqa: E402
from src.utils import count_parameters, load_checkpoint, load_config  # noqa: E402

CKPT_DIR = ROOT / "artifacts" / "checkpoints"
DEFAULT_CKPT = "best_adaptive.pt"
FUSION_LABELS = {
    "adaptive_gated": "Adaptive gated fusion (proposed)",
    "concat": "Static concatenation (baseline)",
    "image_only": "Image only (baseline)",
}
_ST_VERSION = tuple(int(v) for v in st.__version__.split(".")[:2] if v.isdigit())
STRETCH: Dict[str, Any] = {"width": "stretch"} if _ST_VERSION >= (1, 46) else {"use_container_width": True}
BADGES = {
    "complete": ("Complete Metadata", "#1b7f5a"),
    "incomplete": ("Incomplete Metadata", "#b7791f"),
    "image_only": ("Image-Only", "#5a5a8c"),
}

st.set_page_config(page_title="Skin Lesion Adaptive Fusion", page_icon="🔬", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1350px;}
      .badge {display:inline-block; padding:0.28rem 0.8rem; border-radius:999px; color:white;
              font-weight:600; font-size:0.9rem; letter-spacing:0.02em;}
      .pred-card {border:1px solid rgba(128,128,128,0.25); border-radius:12px; padding:1rem 1.2rem; margin-bottom:0.6rem;}
      .pred-class {font-size:1.6rem; font-weight:700; margin:0;}
      .pred-sub {opacity:0.75; margin:0.1rem 0 0 0;}
      .gate-bar {display:flex; height:30px; border-radius:8px; overflow:hidden; font-weight:600; color:white; font-size:0.85rem;}
      .gate-bar div {display:flex; align-items:center; justify-content:center; white-space:nowrap;}
      .disclaimer {font-size:0.85rem; opacity:0.8; border-top:1px solid rgba(128,128,128,0.3); padding-top:0.8rem; margin-top:1.5rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------ resources
def list_checkpoints() -> List[Path]:
    if not CKPT_DIR.exists():
        return []
    ckpts = sorted(p for p in CKPT_DIR.glob("*.pt") if not p.stem.endswith("_last"))
    ckpts.sort(key=lambda p: (p.name != DEFAULT_CKPT, p.name))
    return ckpts


@st.cache_resource(show_spinner="Loading model on CPU...")
def load_resources(ckpt_path: str, mtime: float) -> Dict[str, Any]:
    """Load model, preprocessor and transforms once per checkpoint (mtime busts the cache on update)."""
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    model = load_model_from_checkpoint(ckpt, "cpu")
    for p in model.parameters():
        p.requires_grad_(True)
    pre = MetadataPreprocessor.from_state_dict(ckpt["preprocessor_state"])
    image_cfg = ckpt["image_cfg"]
    return {
        "model": model,
        "pre": pre,
        "transform": get_eval_transforms({"image": image_cfg}),
        "image_cfg": image_cfg,
        "class_names": list(ckpt["class_names"]),
        "display_names": dict(ckpt.get("display_names") or load_config()["classes"]["display_names"]),
        "kwargs": dict(ckpt["model_kwargs"]),
        "params": count_parameters(model),
        "run_name": ckpt.get("run_name", Path(ckpt_path).stem),
        "val_metrics": ckpt.get("val_metrics", {}),
        "size_mb": Path(ckpt_path).stat().st_size / 1e6,
    }


def detect_mode(age_known: bool, sex: str, loc: str) -> str:
    n = int(age_known) + int(sex != "Unknown") + int(loc != "Unknown")
    return "complete" if n == 3 else ("image_only" if n == 0 else "incomplete")


def predict(res: Dict[str, Any], x: torch.Tensor, meta: torch.Tensor, mask: torch.Tensor) -> Tuple[np.ndarray, Optional[float], float]:
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = res["model"](x, meta, mask)
    ms = (time.perf_counter() - t0) * 1000
    probs = torch.softmax(out["logits"].float(), dim=1)[0].numpy()
    w = out["image_weight"]
    return probs, (None if w is None else float(w[0])), ms


def run_gradcam(res: Dict[str, Any], x: torch.Tensor, meta: torch.Tensor, mask: torch.Tensor, target: int) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    with GradCAM(res["model"]) as cam:   # hooks are detached on exit
        out = cam(x, meta, mask, target_class=target)
    return out["cam"], (time.perf_counter() - t0) * 1000


def prob_chart(probs: np.ndarray, class_names: List[str], display: Dict[str, str]):
    import altair as alt

    df = pd.DataFrame({
        "code": [c.upper() for c in class_names],
        "label": [f"{c.upper()} - {display.get(c, c)}" for c in class_names],
        "prob": probs * 100,
    }).sort_values("prob", ascending=False)
    df["is_top"] = df["prob"] == df["prob"].max()
    base = alt.Chart(df).encode(
        y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=330)),
        x=alt.X("prob:Q", title="Probability (%)", scale=alt.Scale(domain=[0, 100])),
        tooltip=[alt.Tooltip("label:N", title="Class"), alt.Tooltip("prob:Q", title="Probability %", format=".2f")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.condition("datum.is_top", alt.value("#c1121f"), alt.value("#2a6f97"))
    )
    text = base.mark_text(align="left", dx=4).encode(text=alt.Text("prob:Q", format=".1f"))
    return (bars + text).properties(height=260)


# ------------------------------------------------------------------------------ sidebar
ckpts = list_checkpoints()
with st.sidebar:
    st.header("⚙️ Model")
    if not ckpts:
        st.error("No checkpoint found in `artifacts/checkpoints/`.")
        st.markdown(
            "Train on Colab, download **artifacts_bundle.zip**, and extract it in the repository root so that "
            "`artifacts/checkpoints/best_adaptive.pt` exists. See README > *Local Windows setup*."
        )
        st.stop()
    ckpt_choice = st.selectbox("Checkpoint", ckpts, format_func=lambda p: p.name)
    res = load_resources(str(ckpt_choice), ckpt_choice.stat().st_mtime)
    alpha = st.slider("Grad-CAM overlay opacity", 0.0, 1.0, 0.45, 0.05)
    cmap_name = st.radio("Heat-map colormap", ["jet", "turbo"], horizontal=True)
    st.info("💡 Try any HAM10000 test image (e.g. from `data/HAM10000/images`) or a dermoscopic JPG/PNG. "
            "Toggle the metadata fields to demo all three input modes live.")
    st.subheader("Model info")
    kw = res["kwargs"]
    st.markdown(
        f"- **Run:** `{res['run_name']}`\n"
        f"- **Backbone:** {kw['backbone']}\n"
        f"- **Fusion:** {FUSION_LABELS.get(kw['fusion_mode'], kw['fusion_mode'])}\n"
        f"- **Parameters:** {res['params']['total'] / 1e6:.2f} M\n"
        f"- **Checkpoint:** {res['size_mb']:.1f} MB\n"
        f"- **Input:** {res['image_cfg']['size']}×{res['image_cfg']['size']}\n"
        f"- **Device:** CPU ({torch.get_num_threads()} threads)"
    )
    vm = res["val_metrics"]
    if vm:
        st.caption(f"Validation (full metadata): macro-F1 {vm.get('macro_f1', float('nan')):.3f} · "
                   f"bal-acc {vm.get('balanced_accuracy', float('nan')):.3f}")

# ------------------------------------------------------------------------------ main
st.title("🔬 Explainable Skin Lesion Classification")
st.caption("Adaptive image–metadata fusion · EfficientNet-B0 + clinical metadata MLP + learnable gate · Grad-CAM · HAM10000 (7 classes)")

pre: MetadataPreprocessor = res["pre"]
class_names, display = res["class_names"], res["display_names"]
left, right = st.columns([0.9, 1.6], gap="large")

with left:
    st.subheader("1 · Dermoscopic image")
    upload = st.file_uploader("Drag and drop an image", type=["jpg", "jpeg", "png"])
    st.subheader("2 · Clinical metadata")
    age_unknown = st.checkbox("Age unknown / not provided", value=False)
    age = st.slider("Age (years)", 0, 100, 50, disabled=age_unknown)
    sex = st.selectbox("Sex", ["Unknown", "Female", "Male"])
    loc_options = ["Unknown"] + [c.title() for c in pre.loc_categories]
    loc = st.selectbox("Lesion location", loc_options)

    mode = detect_mode(not age_unknown, sex, loc)
    label, colour = BADGES[mode]
    st.markdown(f"Detected input mode: <span class='badge' style='background:{colour}'>{label}</span>", unsafe_allow_html=True)
    if kw["fusion_mode"] == "image_only":
        st.caption("This checkpoint is the image-only baseline - metadata is ignored.")
    elif not age_unknown and pre.parse_age(age) is None:
        st.caption(f"Age {age} is outside the valid range used in training, so it is treated as missing.")

age_val: Any = None if age_unknown else age
sex_val: Any = None if sex == "Unknown" else sex.lower()
loc_val: Any = None if loc == "Unknown" else loc.lower()
meta_np, mask_np = pre.encode(age_val, sex_val, loc_val)
meta_t = torch.from_numpy(meta_np)[None]
mask_t = torch.from_numpy(mask_np)[None]

with right:
    if upload is None:
        st.subheader("3 · Results")
        st.info("⬅️ Upload a dermoscopic image to get a prediction, gate weights and a Grad-CAM explanation.")
    else:
        raw = upload.getvalue()
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            st.error("Could not read this file as an image.")
            st.stop()
        x = res["transform"](img)[None]
        probs, img_w, infer_ms = predict(res, x, meta_t, mask_t)
        top = int(probs.argmax())
        st.subheader("3 · Prediction")
        st.markdown(
            f"<div class='pred-card'><p class='pred-class'>{class_names[top].upper()} — {display.get(class_names[top], '')}</p>"
            f"<p class='pred-sub'>Confidence <b>{probs[top] * 100:.1f}%</b> · input mode: {label}</p></div>",
            unsafe_allow_html=True,
        )
        st.altair_chart(prob_chart(probs, class_names, display), **STRETCH)

        st.subheader("4 · Adaptive gate contribution")
        if img_w is not None:
            iw = max(0.0, min(1.0, img_w))
            mw = 1.0 - iw
            st.markdown(
                f"<div class='gate-bar'><div style='width:{iw * 100:.1f}%;background:#2a6f97'>{'Image ' + f'{iw * 100:.1f}%' if iw > 0.12 else ''}</div>"
                f"<div style='width:{mw * 100:.1f}%;background:#e07a5f'>{'Metadata ' + f'{mw * 100:.1f}%' if mw > 0.12 else ''}</div></div>",
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            c1.metric("Image branch weight", f"{iw * 100:.1f}%")
            c2.metric("Clinical metadata weight", f"{mw * 100:.1f}%")
            if mode == "image_only":
                st.caption("No metadata provided → the gate routes 100% through the image branch.")
            else:
                st.caption("Mean of the 256-dim learned gate g for this exact input (1 = image only, 0 = metadata only).")
        else:
            st.caption("Static concatenation has no per-sample gate - switch to the adaptive model to see weights.")

        st.subheader("5 · Grad-CAM visual explanation")
        target_label = st.selectbox(
            "Explain class", range(len(class_names)), index=top,
            format_func=lambda i: f"{class_names[i].upper()} - {display.get(class_names[i], '')} ({probs[i] * 100:.1f}%)"
            + ("  ← predicted" if i == top else ""),
        )
        cam, cam_ms = run_gradcam(res, x, meta_t, mask_t, int(target_label))
        view = denormalize(x[0], res["image_cfg"]["mean"], res["image_cfg"]["std"])
        g1, g2, g3 = st.columns(3)
        g1.image(view, caption="Model input (centre crop)", **STRETCH)
        g2.image(colorize(cam, cmap_name), caption=f"Grad-CAM heat-map ({class_names[int(target_label)].upper()})", **STRETCH)
        g3.image(overlay_heatmap(view, cam, alpha, cmap_name), caption=f"Overlay (α = {alpha:.2f})", **STRETCH)

        if float(cam.max()) <= 0.0:
            st.caption("The model found no positive spatial evidence for this class (Grad-CAM is all zero after ReLU).")
        t1, t2, t3 = st.columns(3)
        t1.metric("CPU inference", f"{infer_ms:.0f} ms")
        t2.metric("Grad-CAM generation", f"{cam_ms:.0f} ms")
        t3.metric("Total (predict + explain)", f"{infer_ms + cam_ms:.0f} ms")

st.markdown(
    "<div class='disclaimer'>⚠️ <b>Medical disclaimer:</b> this tool is an academic research and educational demonstration "
    "(B.Tech final-year project) trained on the public HAM10000 dataset. It is <b>not</b> a medical device and must "
    "<b>not</b> be used for clinical diagnosis or treatment decisions. Always consult a qualified dermatologist.</div>",
    unsafe_allow_html=True,
)
