"""Grad-CAM for the multimodal adaptive-fusion classifier.

The gradient of the selected class logit is back-propagated **through the fusion head and the
gate** down to the final convolutional block of the backbone (``backbone.features[-1]`` for
EfficientNet-B0). Because metadata and the availability mask are passed in, the heat-map explains
the *exact* multimodal prediction the user sees.

    with GradCAM(model) as cam:
        result = cam(image_tensor, meta, mask, target_class=None)   # None -> predicted class
    overlay = overlay_heatmap(rgb_uint8, result["cam"], alpha=0.45, colormap="jet")

Hooks are removed on exit (no leaks across Streamlit reruns on an 8 GB machine).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._module_handle = None
        self._tensor_handles: list = []
        self._register()

    # ------------------------------------------------------------------ hooks
    def _register(self) -> None:
        def forward_hook(_module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
            self._activations = output
            if not output.requires_grad:  # e.g. frozen backbone: make the map a gradient leaf
                output.requires_grad_(True)

            def save_grad(grad: torch.Tensor) -> None:
                self._gradients = grad

            self._tensor_handles.append(output.register_hook(save_grad))

        self._module_handle = self.target_layer.register_forward_hook(forward_hook)

    def _clear_tensor_hooks(self) -> None:
        for h in self._tensor_handles:
            h.remove()
        self._tensor_handles.clear()

    def remove_hooks(self) -> None:
        """Detach every hook from the model (call when done, or use as a context manager)."""
        self._clear_tensor_hooks()
        if self._module_handle is not None:
            self._module_handle.remove()
            self._module_handle = None
        self._activations = None
        self._gradients = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.remove_hooks()

    @property
    def num_active_hooks(self) -> int:
        return int(self._module_handle is not None) + len(self._tensor_handles)

    # ------------------------------------------------------------------ compute
    def __call__(
        self,
        image: torch.Tensor,
        meta: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        target_class: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compute Grad-CAM for a single image (1, 3, H, W).

        Returns a dict with ``cam`` (H, W float32 in [0,1]), ``target_class``, ``probs`` (np array),
        ``image_weight`` / ``meta_weight`` (floats or None).
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        if self._module_handle is None:
            raise RuntimeError("GradCAM hooks were removed; create a new GradCAM instance.")
        if image.shape[0] != 1:
            raise ValueError("GradCAM expects a single image (batch size 1)")
        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        try:
            with torch.enable_grad():
                out = self.model(image, meta, mask)
                logits = out["logits"]
                cls = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
                if not 0 <= cls < logits.shape[1]:
                    raise ValueError(f"target_class {cls} out of range [0, {logits.shape[1]})")
                logits[0, cls].backward()

            acts, grads = self._activations, self._gradients
            if acts is None or grads is None:
                raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")
            weights = grads.mean(dim=(2, 3), keepdim=True)                     # GAP over spatial dims
            cam = F.relu((weights * acts).sum(dim=1, keepdim=True))             # (1,1,h,w)
            cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            cam = cam.detach().float()
            cam_min, cam_max = cam.min(), cam.max()
            denom = (cam_max - cam_min).item()
            cam = (cam - cam_min) / denom if denom > 1e-8 else torch.zeros_like(cam)   # divide-by-zero safe

            probs = torch.softmax(logits.detach().float(), dim=1)[0].cpu().numpy()
            iw = out["image_weight"]
            mw = out["meta_weight"]
            return {
                "cam": cam.cpu().numpy().astype(np.float32),
                "target_class": cls,
                "probs": probs,
                "image_weight": None if iw is None else float(iw[0].detach()),
                "meta_weight": None if mw is None else float(mw[0].detach()),
            }
        finally:
            self.model.zero_grad(set_to_none=True)
            self._activations = None
            self._gradients = None
            self._clear_tensor_hooks()  # keep only the module forward hook between calls
            if was_training:
                self.model.train()


def colorize(cam: np.ndarray, colormap: str = "jet") -> np.ndarray:
    """Map a [0,1] heat-map to an RGB uint8 image using a matplotlib colormap (jet / turbo / ...)."""
    import matplotlib

    cmap = matplotlib.colormaps.get_cmap(colormap) if hasattr(matplotlib, "colormaps") else matplotlib.cm.get_cmap(colormap)
    return (cmap(np.clip(cam, 0, 1))[..., :3] * 255).astype(np.uint8)


def overlay_heatmap(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45, colormap: str = "jet") -> np.ndarray:
    """Alpha-blend a heat-map over an RGB uint8 image (resizes the map if shapes differ)."""
    if cam.shape[:2] != image_rgb.shape[:2]:
        t = torch.from_numpy(cam)[None, None]
        cam = F.interpolate(t, size=image_rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0].numpy()
    heat = colorize(cam, colormap).astype(np.float32)
    blended = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * heat
    return np.clip(blended, 0, 255).astype(np.uint8)


# ====================================================================== gallery CLI
def save_gallery(cfg: Dict[str, Any], checkpoint: str, classes: Optional[list] = None, n_per_class: int = 2,
                 regime: str = "full", alpha: float = 0.45, colormap: str = "jet", split: str = "test") -> Path:
    """Grad-CAM gallery (original | heat-map | overlay) for test images of selected classes."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from src.data.dataset import HAM10000Dataset, resolve_image_dir
    from src.data.preprocessing import MetadataPreprocessor, denormalize, get_eval_transforms
    from src.data.split_dataset import load_splits
    from src.models.classifier import load_model_from_checkpoint
    from src.utils import cfg_path, load_checkpoint

    ckpt = load_checkpoint(checkpoint)
    model = load_model_from_checkpoint(ckpt, "cpu")
    names = list(ckpt["class_names"])
    classes = classes or ["mel", "nv", "bkl"]
    df = load_splits(cfg)[split]
    picks = [df[df["dx"] == c].sample(min(n_per_class, int((df["dx"] == c).sum())), random_state=cfg["project"]["seed"]) for c in classes]
    sub = pd.concat(picks).reset_index(drop=True)
    ds = HAM10000Dataset(sub, resolve_image_dir(cfg), MetadataPreprocessor.from_state_dict(ckpt["preprocessor_state"]),
                         names, get_eval_transforms({"image": ckpt["image_cfg"]}), mode=regime)
    fig, axes = plt.subplots(len(ds), 3, figsize=(9, 3 * len(ds)), squeeze=False)
    with GradCAM(model) as cam:
        for i in range(len(ds)):
            item = ds[i]
            r = cam(item["image"][None], item["meta"][None], item["mask"][None])
            view = denormalize(item["image"], ckpt["image_cfg"]["mean"], ckpt["image_cfg"]["std"])
            true, pred = names[int(item["label"])], names[r["target_class"]]
            gate = f" | g_img={r['image_weight']:.2f}" if r["image_weight"] is not None else ""
            for ax, im, title in ((axes[i, 0], view, f"true: {true.upper()}"),
                                  (axes[i, 1], colorize(r["cam"], colormap), f"pred: {pred.upper()} ({r['probs'].max() * 100:.0f}%)"),
                                  (axes[i, 2], overlay_heatmap(view, r["cam"], alpha, colormap), f"overlay{gate}")):
                ax.imshow(im)
                ax.set_title(title, fontsize=9)
                ax.axis("off")
    fig.suptitle(f"Grad-CAM - {ckpt.get('run_name', '')} ({regime} metadata)")
    fig.tight_layout()
    out = cfg_path(cfg, "plots_dir") / ckpt.get("run_name", "model") / f"gradcam_gallery_{split}_{regime}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return Path(out)


def main() -> None:
    import argparse

    from src.utils import add_common_args, load_config, resolve_path

    parser = add_common_args(argparse.ArgumentParser(description="Save a Grad-CAM gallery for test images."))
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/best_adaptive.pt")
    parser.add_argument("--classes", nargs="*", default=["mel", "nv", "bkl"])
    parser.add_argument("--n_per_class", type=int, default=2)
    parser.add_argument("--regime", default="full")
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--colormap", default="jet", choices=["jet", "turbo"])
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    out = save_gallery(cfg, str(resolve_path(args.checkpoint)), args.classes, args.n_per_class, args.regime, args.alpha, args.colormap)
    print(f"Saved Grad-CAM gallery to {out}")


if __name__ == "__main__":
    main()
