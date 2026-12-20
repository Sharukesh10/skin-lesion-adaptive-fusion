"""Inference service for the DermaFuse web UI.

Thin layer over the verified pipeline - nothing here re-implements model logic:
    * src.models.classifier.load_model_from_checkpoint
    * src.data.preprocessing.MetadataPreprocessor / get_eval_transforms / denormalize
    * src.explainability.gradcam.GradCAM (context manager -> hooks always removed)

Adds: checkpoint hot-swap with a small LRU cache, an image store so Grad-CAM can be re-rendered
without re-uploading, a Grad-CAM map cache (colormap / opacity changes are instant), parsing of
real evaluation results from artifacts/results/, and the optional demo-sample loader.
"""
from __future__ import annotations

import base64
import csv
import gc
import hashlib
import io
import json
import math
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from src.data.preprocessing import MetadataPreprocessor, denormalize, get_eval_transforms
from src.explainability.gradcam import GradCAM, colorize, overlay_heatmap
from src.models.classifier import load_model_from_checkpoint
from src.utils import PROJECT_ROOT, count_parameters, load_checkpoint

ROOT: Path = PROJECT_ROOT
CKPT_DIR = ROOT / "artifacts" / "checkpoints"
RESULTS_DIR = ROOT / "artifacts" / "results"
SPLITS_DIR = ROOT / "artifacts" / "splits"
SAMPLES_DIR = ROOT / "demo_test_images"
SAMPLES_META = ROOT / "demo_test_metadata.csv"
HAM_META = ROOT / "data" / "HAM10000" / "HAM10000_metadata.csv"
DEFAULT_CKPT = "best_adaptive.pt"
COLORMAPS = ("turbo", "inferno", "jet")
IMAGE_EXTS = (".jpg", ".jpeg", ".png")

CLASS_INFO: Dict[str, Dict[str, str]] = {
    "akiec": {"name": "Actinic Keratoses / Intraepithelial Carcinoma",
              "description": "Sun-induced scaly pre-cancerous lesions, including Bowen's disease (squamous cell carcinoma in situ). May progress to invasive SCC."},
    "bcc": {"name": "Basal Cell Carcinoma",
            "description": "The most common skin cancer. Grows slowly and rarely spreads, but can invade nearby tissue; often shows arborising vessels."},
    "bkl": {"name": "Benign Keratosis-like Lesions",
            "description": "Benign group: seborrheic keratoses, solar lentigines and lichen-planus-like keratoses. A frequent visual mimic of melanoma."},
    "df": {"name": "Dermatofibroma",
           "description": "Benign fibrous skin nodule, often on the legs, typically with a central white patch and a delicate peripheral network."},
    "mel": {"name": "Melanoma",
            "description": "Malignant tumour of melanocytes and the deadliest common skin cancer. Early detection is critical; often asymmetric with irregular pigment."},
    "nv": {"name": "Melanocytic Nevi",
           "description": "Common benign moles formed by melanocytes. The majority class in HAM10000 and the main look-alike for melanoma."},
    "vasc": {"name": "Vascular Lesions",
             "description": "Benign vascular proliferations such as cherry angiomas, angiokeratomas and pyogenic granulomas; typically red-purple lacunae."},
}

SITE_GROUPS: List[Tuple[str, Tuple[str, ...]]] = [
    ("Head & Neck", ("face", "scalp", "ear", "neck")),
    ("Torso", ("chest", "back", "abdomen", "trunk", "genital")),
    ("Upper Extremities", ("upper extremity", "hand")),
    ("Lower Extremities", ("lower extremity", "foot")),
    ("Acral / Other", ("acral",)),
]


class ServiceError(Exception):
    """Error with an HTTP status code, raised to the API layer."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _clean(v: Any) -> Any:
    """Make CSV/JSON values JSON-safe: NaN/inf -> None, numeric strings -> numbers."""
    if isinstance(v, float):
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(v, str):
        s = v.strip()
        if s == "" or s.lower() in ("nan", "none", "inf", "-inf"):
            return None
        try:
            f = float(s)
            if math.isnan(f) or math.isinf(f):
                return None
            return int(f) if s.lstrip("-").isdigit() else f
        except ValueError:
            return s
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return v


def _read_csv(path: Path) -> Optional[List[Dict[str, Any]]]:
    if not path.exists():
        return None
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return [_clean(dict(r)) for r in csv.DictReader(f)]
    except Exception:
        return None


def _read_json(path: Path) -> Optional[Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return _clean(json.load(f))
    except Exception:
        return None


def png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=3)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class LoadedModel:
    """A checkpoint loaded on CPU together with its preprocessor and transforms."""

    def __init__(self, path: Path) -> None:
        ckpt = load_checkpoint(path, map_location="cpu")
        self.path = path
        self.name = path.name
        self.model = load_model_from_checkpoint(ckpt, "cpu")
        for p in self.model.parameters():   # Grad-CAM needs a gradient path through the trunk
            p.requires_grad_(True)
        self.pre = MetadataPreprocessor.from_state_dict(ckpt["preprocessor_state"])
        self.image_cfg = dict(ckpt["image_cfg"])
        self.transform = get_eval_transforms({"image": self.image_cfg})
        self.class_names: List[str] = list(ckpt["class_names"])
        self.kwargs = dict(ckpt["model_kwargs"])
        self.run_name = ckpt.get("run_name", path.stem)
        self.val_metrics = _clean(dict(ckpt.get("val_metrics") or {}))
        self.loss = ckpt.get("loss")
        self.params = count_parameters(self.model)
        self.size_mb = round(path.stat().st_size / 1e6, 2)
        self.mtime = path.stat().st_mtime
        del ckpt

    @property
    def fusion_mode(self) -> str:
        return self.kwargs["fusion_mode"]


class InferenceService:
    def __init__(self, max_models: int = 2, max_images: int = 24, max_cams: int = 64) -> None:
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self._lock = threading.RLock()
        self._models: "OrderedDict[str, LoadedModel]" = OrderedDict()
        self._images: "OrderedDict[str, Image.Image]" = OrderedDict()
        self._cams: "OrderedDict[Tuple, np.ndarray]" = OrderedDict()
        self.max_models, self.max_images, self.max_cams = max_models, max_images, max_cams
        self.active_name: Optional[str] = None
        self.load_error: Optional[str] = None
        ckpts = self.list_checkpoints()
        if ckpts:
            first = DEFAULT_CKPT if DEFAULT_CKPT in ckpts else ckpts[0]
            try:
                self.set_checkpoint(first)
            except Exception as exc:  # keep the server up; /api/health reports the problem
                self.load_error = f"Could not load {first}: {exc}"

    # ------------------------------------------------------------------ checkpoints
    @staticmethod
    def list_checkpoints() -> List[str]:
        if not CKPT_DIR.exists():
            return []
        names = sorted(p.name for p in CKPT_DIR.glob("*.pt") if not p.stem.endswith("_last"))
        names.sort(key=lambda n: (n != DEFAULT_CKPT, n))
        return names

    def set_checkpoint(self, name: str) -> LoadedModel:
        if name not in self.list_checkpoints():
            raise ServiceError(404, f"Checkpoint '{name}' not found in artifacts/checkpoints/")
        path = CKPT_DIR / name
        with self._lock:
            cached = self._models.get(name)
            if cached is not None and cached.mtime != path.stat().st_mtime:   # file replaced on disk
                self._evict(name)
                cached = None
            if cached is None:
                cached = LoadedModel(path)
                self._models[name] = cached
                while len(self._models) > self.max_models:
                    self._evict(next(iter(self._models)))
            self._models.move_to_end(name)
            self.active_name = name
            self.load_error = None
            return cached

    def _evict(self, name: str) -> None:
        lm = self._models.pop(name, None)
        if lm is not None:
            for key in [k for k in self._cams if k[0] == name]:
                self._cams.pop(key, None)
            del lm
            gc.collect()

    @property
    def active(self) -> LoadedModel:
        if self.active_name is None or self.active_name not in self._models:
            raise ServiceError(503, self.load_error or "No model checkpoint found. Extract artifacts_bundle.zip into the project root.")
        return self._models[self.active_name]

    # ------------------------------------------------------------------ images
    def store_image(self, data: bytes) -> Tuple[str, Image.Image]:
        if not data:
            raise ServiceError(400, "Empty file.")
        if len(data) > 20 * 1024 * 1024:
            raise ServiceError(413, "Image is larger than 20 MB.")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
            img = img.convert("RGB")
        except Exception:
            raise ServiceError(415, "Unsupported or corrupted image. Please upload a JPG or PNG.")
        image_id = hashlib.sha1(data).hexdigest()[:16]
        with self._lock:
            self._images[image_id] = img
            self._images.move_to_end(image_id)
            while len(self._images) > self.max_images:
                self._images.popitem(last=False)
        return image_id, img

    def get_image(self, image_id: str) -> Image.Image:
        with self._lock:
            img = self._images.get(image_id)
            if img is None:
                raise ServiceError(410, "Image session expired - please re-upload.")
            self._images.move_to_end(image_id)
            return img

    # ------------------------------------------------------------------ metadata
    @staticmethod
    def normalize_inputs(age: Optional[float], sex: Optional[str], loc: Optional[str]) -> Tuple[Any, Any, Any]:
        def cat(v: Optional[str]) -> Optional[str]:
            if v is None:
                return None
            s = str(v).strip().lower()
            return None if s in ("", "unknown", "none", "null", "not provided") else s
        return age, cat(sex), cat(loc)

    @staticmethod
    def mode_of(mask: np.ndarray) -> str:
        n = int(round(float(mask.sum())))
        return "complete" if n == 3 else ("image_only" if n == 0 else "partial")

    def encode(self, lm: LoadedModel, age: Any, sex: Any, loc: Any, keep: Sequence[float] = (1, 1, 1)):
        meta, mask = lm.pre.encode(age, sex, loc, keep=keep)
        return torch.from_numpy(meta)[None], torch.from_numpy(mask)[None], mask

    # ------------------------------------------------------------------ core
    def _forward(self, lm: LoadedModel, x: torch.Tensor, meta: torch.Tensor, mask: torch.Tensor):
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = lm.model(x, meta, mask)
        ms = (time.perf_counter() - t0) * 1000
        probs = torch.softmax(out["logits"].float(), dim=1)[0].numpy()
        iw = None if out["image_weight"] is None else float(out["image_weight"][0])
        return probs, iw, ms

    def _cam(self, lm: LoadedModel, image_id: str, x: torch.Tensor, meta: torch.Tensor, mask: torch.Tensor,
             meta_key: Tuple, target: int) -> Tuple[np.ndarray, float, bool]:
        key = (lm.name, image_id, meta_key, target)
        with self._lock:
            if key in self._cams:
                self._cams.move_to_end(key)
                return self._cams[key], 0.0, True
        t0 = time.perf_counter()
        with GradCAM(lm.model) as cam:   # hooks detached on exit, grads zeroed inside
            res = cam(x, meta, mask, target_class=target)
        ms = (time.perf_counter() - t0) * 1000
        with self._lock:
            self._cams[key] = res["cam"]
            while len(self._cams) > self.max_cams:
                self._cams.popitem(last=False)
        return res["cam"], ms, False

    def _render(self, lm: LoadedModel, x: torch.Tensor, cam: np.ndarray, colormap: str, alpha: float) -> Dict[str, str]:
        if colormap not in COLORMAPS:
            raise ServiceError(422, f"colormap must be one of {COLORMAPS}")
        view = denormalize(x[0], lm.image_cfg["mean"], lm.image_cfg["std"])
        return {
            "original": png_b64(view),
            "heatmap": png_b64(colorize(cam, colormap)),
            "overlay": png_b64(overlay_heatmap(view, cam, float(alpha), colormap)),
        }

    def _class_rows(self, lm: LoadedModel, probs: np.ndarray) -> List[Dict[str, Any]]:
        return [{"code": c, "name": CLASS_INFO.get(c, {}).get("name", c), "probability": float(probs[i])}
                for i, c in enumerate(lm.class_names)]

    def _gate_copy(self, mode: str, iw: Optional[float], fusion: str, fields: Dict[str, bool]) -> str:
        if fusion == "image_only":
            return "Image-only baseline checkpoint: clinical metadata is ignored by design."
        if iw is None:
            return "Static concatenation baseline: features are mixed with fixed weights, so there is no per-sample gate."
        ip, mp = round(iw * 100), round((1 - iw) * 100)
        if mode == "image_only":
            return "Metadata unavailable - the gate automatically routed 100% of the weight to visual features."
        present = [k for k, v in fields.items() if v]
        if mode == "partial":
            return f"Partial clinical context ({', '.join(present)}) - gate balanced {ip}% image / {mp}% metadata and scaled the metadata share by availability."
        return f"Complete clinical context active - gate balanced {ip}% image / {mp}% metadata for this lesion."

    def predict(self, image_id: str, age: Any, sex: Any, loc: Any, include_gradcam: bool = True,
                colormap: str = "turbo", target_class: Optional[str] = None, alpha: float = 0.5) -> Dict[str, Any]:
        with self._lock:
            lm = self.active
            img = self.get_image(image_id)
            age, sex, loc = self.normalize_inputs(age, sex, loc)
            x = lm.transform(img)[None]
            meta, mask_t, mask = self.encode(lm, age, sex, loc)
            probs, iw, infer_ms = self._forward(lm, x, meta, mask_t)
            top = int(probs.argmax())
            target = top
            if target_class:
                if target_class not in lm.class_names:
                    raise ServiceError(422, f"target_class must be one of {lm.class_names}")
                target = lm.class_names.index(target_class)
            mode = self.mode_of(mask)
            fields = {"age": bool(mask[0]), "sex": bool(mask[1]), "localization": bool(mask[2])}
            gradcam, cam_ms, cam_cached = None, None, False
            if include_gradcam:
                cam, cam_ms, cam_cached = self._cam(lm, image_id, x, meta, mask_t, (age, sex, loc), target)
                gradcam = self._render(lm, x, cam, colormap, alpha)
            code = lm.class_names[top]
            return {
                "image_id": image_id,
                "checkpoint": lm.name,
                "fusion_mode": lm.fusion_mode,
                "prediction": {"code": code, "name": CLASS_INFO.get(code, {}).get("name", code),
                               "description": CLASS_INFO.get(code, {}).get("description", ""),
                               "confidence": float(probs[top])},
                "probabilities": self._class_rows(lm, probs),
                "image_weight": iw,
                "meta_weight": None if iw is None else 1.0 - iw,
                "gate_explanation": self._gate_copy(mode, iw, lm.fusion_mode, fields),
                "input_mode": mode,
                "active_fields": fields,
                "active_count": int(sum(fields.values())),
                "target_class": lm.class_names[target],
                "colormap": colormap,
                "gradcam": gradcam,
                "inference_ms": infer_ms,
                "gradcam_ms": cam_ms,
                "gradcam_cached": cam_cached,
                "image_size": list(img.size),
            }

    def gradcam(self, image_id: str, age: Any, sex: Any, loc: Any, target_class: Optional[str],
                colormap: str = "turbo", alpha: float = 0.5) -> Dict[str, Any]:
        with self._lock:
            lm = self.active
            img = self.get_image(image_id)
            age, sex, loc = self.normalize_inputs(age, sex, loc)
            x = lm.transform(img)[None]
            meta, mask_t, _ = self.encode(lm, age, sex, loc)
            if target_class and target_class not in lm.class_names:
                raise ServiceError(422, f"target_class must be one of {lm.class_names}")
            if target_class:
                target = lm.class_names.index(target_class)
            else:
                target = int(self._forward(lm, x, meta, mask_t)[0].argmax())
            cam, ms, cached = self._cam(lm, image_id, x, meta, mask_t, (age, sex, loc), target)
            return {"image_id": image_id, "target_class": lm.class_names[target], "colormap": colormap,
                    "gradcam": self._render(lm, x, cam, colormap, alpha), "gradcam_ms": ms, "gradcam_cached": cached}

    def compare_modes(self, image_id: str, age: Any, sex: Any, loc: Any) -> Dict[str, Any]:
        with self._lock:
            lm = self.active
            img = self.get_image(image_id)
            age, sex, loc = self.normalize_inputs(age, sex, loc)
            x = lm.transform(img)[None]
            avail = lm.pre.availability(age, sex, loc)
            # partial: age only if available, else the first available single field
            if avail[0]:
                partial_keep, partial_note = (1, 0, 0), "Age only"
            elif avail.any():
                i = int(np.argmax(avail))
                partial_keep = tuple(1 if j == i else 0 for j in range(3))
                partial_note = ["Age", "Sex", "Location"][i] + " only (age not provided)"
            else:
                partial_keep, partial_note = (0, 0, 0), "No metadata provided - identical to image-only"
            plans = [("image_only", "Image-Only", (0, 0, 0), "All metadata withheld"),
                     ("partial", "Partial Metadata", partial_keep, partial_note),
                     ("complete", "Complete Metadata", (1, 1, 1), "Every field you provided")]
            results = []
            for key, label, keep, note in plans:
                meta, mask_t, mask = self.encode(lm, age, sex, loc, keep)
                probs, iw, ms = self._forward(lm, x, meta, mask_t)
                top = int(probs.argmax())
                fields = {"age": bool(mask[0]), "sex": bool(mask[1]), "localization": bool(mask[2])}
                results.append({
                    "mode": key, "label": label, "note": note,
                    "prediction": {"code": lm.class_names[top], "name": CLASS_INFO.get(lm.class_names[top], {}).get("name", ""),
                                   "confidence": float(probs[top])},
                    "probabilities": self._class_rows(lm, probs),
                    "image_weight": iw, "meta_weight": None if iw is None else 1.0 - iw,
                    "active_fields": fields, "active_count": int(sum(fields.values())),
                    "effective_mode": self.mode_of(mask), "inference_ms": ms,
                })
            return {"image_id": image_id, "checkpoint": lm.name, "fusion_mode": lm.fusion_mode, "results": results}

    # ------------------------------------------------------------------ health
    def health(self) -> Dict[str, Any]:
        ckpts = self.list_checkpoints()
        base = {"status": "ok", "model_loaded": False, "device": "cpu", "torch_threads": torch.get_num_threads(),
                "checkpoints": ckpts, "active_checkpoint": None, "error": self.load_error,
                "classes": [{"code": c, **CLASS_INFO[c]} for c in CLASS_INFO],
                "sex_options": ["unknown", "female", "male"], "localization_options": [], "site_groups": []}
        if self.active_name is None or self.active_name not in self._models:
            if not ckpts:
                base["error"] = "No checkpoints in artifacts/checkpoints/. Extract artifacts_bundle.zip into the project root."
            return base
        lm = self._models[self.active_name]
        cats = list(lm.pre.loc_categories)
        groups, used = [], set()
        for label, sites in SITE_GROUPS:
            members = [s for s in sites if s in cats]
            used.update(members)
            if members:
                groups.append({"label": label, "options": members})
        rest = [c for c in cats if c not in used]
        if rest:
            groups.append({"label": "Other", "options": rest})
        base.update({
            "model_loaded": True, "active_checkpoint": lm.name, "run_name": lm.run_name,
            "backbone": lm.kwargs["backbone"], "fusion_mode": lm.fusion_mode, "loss": lm.loss,
            "params_total": lm.params["total"], "params_millions": round(lm.params["total"] / 1e6, 2),
            "checkpoint_mb": lm.size_mb, "input_size": lm.image_cfg["size"], "val_metrics": lm.val_metrics,
            "sex_options": ["unknown"] + list(lm.pre.sex_categories),
            "localization_options": cats, "site_groups": groups,
            "age_range": list(lm.pre.age_valid_range),
            "classes": [{"code": c, **CLASS_INFO.get(c, {"name": c, "description": ""})} for c in lm.class_names],
        })
        return base


# ====================================================================== model card data
def model_info() -> Dict[str, Any]:
    """Real evaluation results parsed live from artifacts/results/ (missing files -> null)."""
    benchmarks = []
    if RESULTS_DIR.exists():
        for p in sorted(RESULTS_DIR.glob("benchmark_*.json")):
            b = _read_json(p)
            if isinstance(b, dict):
                b["file"] = p.name
                benchmarks.append(b)
    md = RESULTS_DIR / "ablation_summary.md"
    selected = None
    if md.exists():
        text = md.read_text(encoding="utf-8", errors="ignore")
        marker = "Selected proposed model (by validation macro-F1):** `"
        if marker in text:
            selected = text.split(marker, 1)[1].split("`", 1)[0]
    data = {
        "ablation": _read_csv(RESULTS_DIR / "ablation_summary.csv"),
        "robustness": _read_csv(RESULTS_DIR / "robustness_summary.csv"),
        "pairwise": _read_csv(RESULTS_DIR / "pairwise_summary.csv"),
        "benchmarks": benchmarks or None,
        "split_stats": _read_json(SPLITS_DIR / "split_stats.json"),
        "selected_run": selected,
    }
    data["available"] = {k: v is not None for k, v in data.items() if k != "selected_run"}
    return data


# ====================================================================== demo samples
def _meta_lookup(image_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """Find real age/sex/localization for sample images.

    Order: demo_test_metadata.csv -> artifacts/splits/*.csv -> data/HAM10000/HAM10000_metadata.csv
    """
    wanted, found = set(image_ids), {}
    sources = [(SAMPLES_META, "demo_test_metadata.csv")]
    sources += [(SPLITS_DIR / f"{s}.csv", f"artifacts/splits/{s}.csv") for s in ("test", "val", "train")]
    sources += [(HAM_META, "HAM10000_metadata.csv")]
    for path, label in sources:
        rows = _read_csv(path)
        if not rows:
            continue
        for r in rows:
            iid = r.get("image_id")
            if iid is None and r.get("filename"):
                iid = Path(str(r["filename"])).stem.split("_", 1)[-1]
            if iid in wanted and iid not in found:
                found[iid] = {"age": r.get("age"), "sex": r.get("sex"), "localization": r.get("localization"),
                              "dx": r.get("dx"), "split": r.get("split"), "metadata_source": label}
        if wanted <= set(found):
            break
    return found


def list_samples(class_order: Sequence[str]) -> List[Dict[str, Any]]:
    if not SAMPLES_DIR.exists():
        return []
    files = [p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")]
    parsed = []
    for p in files:
        stem = p.stem
        dx, iid = (stem.split("_", 1) if "_" in stem and stem.split("_", 1)[0].lower() in CLASS_INFO else (None, stem))
        parsed.append((p, dx.lower() if dx else None, iid))
    meta = _meta_lookup([iid for _, _, iid in parsed])
    out = []
    for p, dx, iid in parsed:
        m = meta.get(iid, {})
        dx = dx or (str(m.get("dx")).lower() if m.get("dx") else None)
        out.append({
            "filename": p.name, "image_id": iid, "dx": dx,
            "name": CLASS_INFO.get(dx or "", {}).get("name"),
            "age": m.get("age"), "sex": m.get("sex"), "localization": m.get("localization"),
            "metadata_source": m.get("metadata_source"), "split": m.get("split"),
            "url": f"/api/samples/{p.name}", "thumb_url": f"/api/samples/{p.name}?thumb=1",
        })
    order = {c: i for i, c in enumerate(class_order)}
    out.sort(key=lambda s: (order.get(s["dx"], 99), s["filename"]))
    return out


def sample_path(filename: str) -> Path:
    if not SAMPLES_DIR.exists():
        raise ServiceError(404, "demo_test_images/ not found")
    allowed = {p.name: p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    if filename not in allowed:   # whitelist: blocks path traversal
        raise ServiceError(404, f"Sample '{filename}' not found")
    return allowed[filename]


def sample_thumbnail(path: Path, size: int = 160) -> bytes:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
