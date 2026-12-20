"""Fast sanity check - no HAM10000 download, no internet, CPU only (~1-3 min).

Part A (synthetic tensors): all 3 model variants x all metadata regimes, forward + backward,
        gate-weight ranges, exact image-only fallback, Grad-CAM shape/range/hook cleanup, losses.
Part B (synthetic mini-dataset on disk): metadata preprocessing (fit on train only), lesion-level
        split with leakage assertions, dynamic masking statistics, 1-epoch training of every
        fusion mode, test evaluation across regimes, and the latency benchmark.

Usage:
    python scripts/smoke_test.py            # full
    python scripts/smoke_test.py --quick    # Part A only
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Callable, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.data.dataset import EVAL_KEEP, HAM10000Dataset, sample_train_keep  # noqa: E402
from src.data.preprocessing import MetadataPreprocessor, get_eval_transforms, get_train_transforms  # noqa: E402
from src.data.split_dataset import assert_no_leakage, split_lesions  # noqa: E402
from src.explainability.gradcam import GradCAM, overlay_heatmap  # noqa: E402
from src.models.classifier import FUSION_MODES, SkinLesionClassifier  # noqa: E402
from src.training.losses import build_loss, compute_class_weights  # noqa: E402
from src.utils import load_config, set_seed  # noqa: E402

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SEXES = ["male", "female", "unknown"]
SITES = ["back", "face", "trunk", "lower extremity", "upper extremity", "abdomen", "scalp", "unknown"]
RESULTS: List[Tuple[str, bool, str]] = []


def check(name: str) -> Callable:
    def deco(fn: Callable) -> Callable:
        def wrapper(*a, **k):
            t0 = time.time()
            try:
                fn(*a, **k)
                RESULTS.append((name, True, f"{time.time() - t0:.1f}s"))
                print(f"  [PASS] {name} ({time.time() - t0:.1f}s)")
            except Exception as exc:
                RESULTS.append((name, False, repr(exc)))
                print(f"  [FAIL] {name}: {exc}")
                traceback.print_exc()
        return wrapper
    return deco


def synthetic_meta_frame(n_lesions_per_class: int = 8, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c in CLASSES:
        for l in range(n_lesions_per_class):
            lesion = f"HAM_{c}_{l:04d}"
            for k in range(int(rng.integers(1, 3))):  # 1-2 images per lesion (like HAM10000)
                age = float(rng.choice([np.nan, 0.0, *range(5, 90, 5)]))
                rows.append({"lesion_id": lesion, "image_id": f"ISIC_{c}_{l:04d}_{k}", "dx": c, "dx_type": "histo",
                             "age": age, "sex": rng.choice(SEXES), "localization": rng.choice(SITES)})
    return pd.DataFrame(rows)


# ================================================================================ PART A
def part_a(meta_dim: int = 24) -> None:
    print("\nPART A - synthetic tensors")
    set_seed(0)
    B = 4
    image = torch.randn(B, 3, 96, 96)
    labels = torch.randint(0, 7, (B,))

    @check("forward/backward: 3 fusion modes x 6 metadata regimes")
    def t_forward():
        for fusion in FUSION_MODES:
            model = SkinLesionClassifier(7, meta_dim, "efficientnet_b0", pretrained=False, fusion_mode=fusion)
            for regime, keep in EVAL_KEEP.items():
                mask = torch.tensor(keep, dtype=torch.float32).repeat(B, 1)
                meta = torch.randn(B, meta_dim)
                meta[:, -3:] = mask
                model.train()
                out = model(image, meta, mask)
                assert out["logits"].shape == (B, 7), out["logits"].shape
                loss = torch.nn.functional.cross_entropy(out["logits"], labels)
                loss.backward()
                grads = [p.grad for p in model.backbone.parameters() if p.grad is not None]
                assert grads and all(torch.isfinite(g).all() for g in grads), "bad backbone gradients"
                model.zero_grad()
                if fusion == "adaptive_gated":
                    w = out["image_weight"]
                    assert ((w >= 0) & (w <= 1)).all(), "gate weight outside [0,1]"
                    assert torch.allclose(w + out["meta_weight"], torch.ones_like(w)), "weights must sum to 1"
                    assert out["gate"].shape == (B, 256)
                if fusion == "concat":
                    assert out["image_weight"] is None

    @check("adaptive gate: image-only input (m=[0,0,0]) -> pure image pathway (g == 1)")
    def t_fallback():
        model = SkinLesionClassifier(7, meta_dim, "efficientnet_b0", pretrained=False, fusion_mode="adaptive_gated").eval()
        mask = torch.zeros(B, 3)
        meta = torch.randn(B, meta_dim)
        meta[:, -3:] = 0
        with torch.no_grad():
            out = model(image, meta, mask)
            h_img = model.image_proj(model.backbone(image))
            ref = model.head(h_img)
        assert torch.allclose(out["image_weight"], torch.ones(B)), out["image_weight"]
        assert torch.allclose(out["logits"], ref, atol=1e-5), "image-only logits differ from image pathway"

    @check("backbone swap: mobilenet_v3_large and resnet50 build + forward")
    def t_backbones():
        for bb in ("mobilenet_v3_large", "resnet50"):
            m = SkinLesionClassifier(7, meta_dim, bb, pretrained=False, fusion_mode="adaptive_gated").eval()
            mask = torch.ones(2, 3)
            meta = torch.randn(2, meta_dim)
            with torch.no_grad():
                assert m(image[:2], meta, mask)["logits"].shape == (2, 7)

    @check("Grad-CAM: shape, [0,1] range, target-class choice, hook cleanup, no hook accumulation")
    def t_gradcam():
        model = SkinLesionClassifier(7, meta_dim, "efficientnet_b0", pretrained=False, fusion_mode="adaptive_gated").eval()
        assert model.target_layer is model.backbone.features[-1]
        meta = torch.randn(1, meta_dim)
        mask = torch.tensor([[1.0, 0.0, 1.0]])
        n_hooks_before = len(model.target_layer._forward_hooks)
        with GradCAM(model) as cam:
            for target in (None, 4, 5):
                r = cam(image[:1], meta, mask, target_class=target)
                assert r["cam"].shape == (96, 96)
                assert 0.0 <= r["cam"].min() and r["cam"].max() <= 1.0
                assert np.isclose(r["probs"].sum(), 1.0, atol=1e-4)
                if target is not None:
                    assert r["target_class"] == target
                assert cam.num_active_hooks == 1, f"tensor hooks leaked: {cam.num_active_hooks}"
        assert len(model.target_layer._forward_hooks) == n_hooks_before, "forward hook not removed"
        assert all(p.grad is None for p in model.parameters()), "gradients not zeroed after Grad-CAM"
        rgb = (np.random.rand(96, 96, 3) * 255).astype(np.uint8)
        ov = overlay_heatmap(rgb, r["cam"], alpha=0.5, colormap="turbo")
        assert ov.shape == rgb.shape and ov.dtype == np.uint8

    @check("Grad-CAM on image_only and concat models")
    def t_gradcam_baselines():
        for fusion in ("image_only", "concat"):
            m = SkinLesionClassifier(7, meta_dim, "efficientnet_b0", pretrained=False, fusion_mode=fusion).eval()
            with GradCAM(m) as cam:
                r = cam(image[:1], torch.randn(1, meta_dim), torch.ones(1, 3))
                assert r["cam"].shape == (96, 96)

    @check("losses: CE / weighted CE / focal are finite; class weights normalised")
    def t_losses():
        y = np.array([5] * 60 + [4] * 10 + [2] * 10 + [1] * 5 + [0] * 4 + [6] * 2 + [3] * 2)
        for scheme in ("balanced", "sqrt_balanced"):
            w = compute_class_weights(y, 7, scheme)
            counts = np.bincount(y, minlength=7)
            assert np.isclose((w.numpy() * counts).sum() / counts.sum(), 1.0, atol=1e-5)
            assert w[3] > w[5], "minority class must get a larger weight"
        logits = torch.randn(8, 7, requires_grad=True)
        tgt = torch.randint(0, 7, (8,))
        for name in ("ce", "weighted_ce", "focal"):
            l = build_loss(name, compute_class_weights(y, 7))(logits, tgt)
            assert torch.isfinite(l)
            l.backward()

    @check("dynamic masking: regime frequencies match configured probabilities")
    def t_masking():
        torch.manual_seed(0)
        keeps = np.array([sample_train_keep(0.5, 0.3, 0.2) for _ in range(6000)])
        n_kept = keeps.sum(1)
        frac_full, frac_none = (n_kept == 3).mean(), (n_kept == 0).mean()
        frac_partial = ((n_kept == 1) | (n_kept == 2)).mean()
        assert abs(frac_full - 0.5) < 0.03 and abs(frac_partial - 0.3) < 0.03 and abs(frac_none - 0.2) < 0.03, (frac_full, frac_partial, frac_none)

    for t in (t_forward, t_fallback, t_backbones, t_gradcam, t_gradcam_baselines, t_losses, t_masking):
        t()


# ================================================================================ PART B
def part_b(workdir: Path) -> None:
    print("\nPART B - synthetic mini-dataset end-to-end")
    from src.evaluation.benchmark import benchmark_checkpoint
    from src.evaluation.evaluate import evaluate_checkpoint
    from src.training.train import train_model

    data_root = workdir / "data"
    img_dir = data_root / "images"
    img_dir.mkdir(parents=True)
    df = synthetic_meta_frame()
    rng = np.random.default_rng(1)
    palette = {c: rng.integers(30, 225, 3) for c in CLASSES}
    for r in df.itertuples():
        base = np.full((48, 64, 3), palette[r.dx], dtype=np.int16) + rng.integers(-25, 25, (48, 64, 3))
        Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).save(img_dir / f"{r.image_id}.jpg")
    df.to_csv(data_root / "HAM10000_metadata.csv", index=False)
    art = workdir / "artifacts"
    overrides = [
        f"paths.data_root={data_root.as_posix()}", f"paths.metadata_csv={(data_root / 'HAM10000_metadata.csv').as_posix()}",
        f"paths.image_dir={img_dir.as_posix()}", f"paths.resized_image_dir={(data_root / 'none').as_posix()}",
        f"paths.artifacts_dir={art.as_posix()}", f"paths.splits_dir={(art / 'splits').as_posix()}",
        f"paths.checkpoints_dir={(art / 'checkpoints').as_posix()}", f"paths.results_dir={(art / 'results').as_posix()}",
        f"paths.plots_dir={(art / 'plots').as_posix()}", f"paths.preprocessor_path={(art / 'metadata_preprocessor.joblib').as_posix()}",
        "model.pretrained=false", "image.size=64", "train.epochs=1", "train.batch_size=8", "train.num_workers=0",
        "evaluation.batch_size=16", "train.amp=false", "benchmark.warmup_runs=2", "benchmark.timed_runs=5",
    ]
    cfg = load_config(None, overrides)
    state = {}

    @check("lesion-level split 70/15/15: stratified, zero lesion/image leakage")
    def t_split():
        from src.data.split_dataset import run_split

        parts = run_split(cfg)
        assert_no_leakage(parts["train"], parts["val"], parts["test"])
        total = sum(len(p) for p in parts.values())
        assert total == len(df)
        assert set(parts["train"]["dx"]) == set(CLASSES), "every class must appear in train"
        bad = parts["train"].copy()
        bad = pd.concat([bad, parts["test"].iloc[:1]])
        try:
            assert_no_leakage(bad, parts["val"], parts["test"])
            raise AssertionError("leakage was not detected")
        except AssertionError as exc:
            assert "LEAKAGE" in str(exc), exc
        state["parts"] = parts

    @check("metadata preprocessor: fit on train only, missing handling, save/load roundtrip")
    def t_pre():
        pre = MetadataPreprocessor.from_config(cfg).fit(state["parts"]["train"])
        assert "unknown" not in pre.sex_categories and "unknown" not in pre.loc_categories
        v, m = pre.encode(45, "male", "back")
        assert v.shape == (pre.in_dim,) and m.tolist() == [1, 1, 1]
        v0, m0 = pre.encode(0, "unknown", None)
        assert m0.tolist() == [0, 0, 0] and np.isclose(v0[0], pre.imputed_age_value) and v0[1:-3].sum() == 0
        vk, mk = pre.encode(45, "male", "back", keep=(0, 1, 0))
        assert mk.tolist() == [0, 1, 0] and np.allclose(vk[-3:], mk)
        _, mu = pre.encode(45, "male", "a-site-never-seen")
        assert mu.tolist() == [1, 1, 0], "unseen category must be treated as missing"
        p = pre.save(workdir / "pre.joblib")
        pre2 = MetadataPreprocessor.load(p)
        assert np.allclose(pre2.encode(30, "female", "face")[0], pre.encode(30, "female", "face")[0])
        state["pre"] = pre

    @check("dataset: train masking varies, eval regimes deterministic, tensor shapes")
    def t_dataset():
        pre = state["pre"]
        ds = HAM10000Dataset(state["parts"]["train"], img_dir, pre, CLASSES, get_train_transforms(cfg), mode="train")
        item = ds[0]
        assert item["image"].shape == (3, 64, 64) and item["meta"].shape == (pre.in_dim,)
        torch.manual_seed(0)
        masks = {tuple(ds[i % len(ds)]["mask"].tolist()) for i in range(60)}
        assert len(masks) > 2, "masking does not vary during training"
        for regime, keep in EVAL_KEEP.items():
            ds_e = HAM10000Dataset(state["parts"]["test"], img_dir, pre, CLASSES, get_eval_transforms(cfg), mode=regime)
            for i in range(min(5, len(ds_e))):
                mk = ds_e[i]["mask"].numpy()
                assert np.all(mk <= np.array(keep)), f"{regime}: mask {mk} exceeds keep {keep}"
                assert np.array_equal(mk, ds_e[i]["mask"].numpy())

    @check("train 1 epoch: image_only / concat / adaptive_gated (+ weighted CE, focal)")
    def t_train():
        state["ckpts"] = {}
        for fusion, loss in (("image_only", "ce"), ("concat", "weighted_ce"), ("adaptive_gated", "weighted_ce"), ("adaptive_gated", "focal")):
            s = train_model(cfg, fusion, loss, device=torch.device("cpu"))
            assert Path(s["checkpoint"]).exists()
            state["ckpts"][f"{fusion}_{loss}"] = Path(s["checkpoint"])
        s2 = train_model(cfg, "adaptive_gated", "weighted_ce", resume=True, device=torch.device("cpu"))
        assert s2["epochs_run"] == 1, "resume should continue from the saved epoch, not restart"

    @check("evaluate on TEST: all metadata regimes, metrics, pairwise MEL-NV / BKL-NV audit, plots")
    def t_eval():
        m = evaluate_checkpoint(cfg, state["ckpts"]["adaptive_gated_weighted_ce"], "test", None, True, torch.device("cpu"))
        assert set(m["regimes"]) == set(cfg["masking"]["eval_modes"])
        for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "macro_auc_ovr"):
            assert 0.0 <= m["regimes"]["full"][k] <= 1.0
        assert {r["pair"] for r in m["pairwise"]} == {"MEL vs NV", "BKL vs NV"}
        assert np.isclose(m["regimes"]["none"]["mean_image_weight"], 1.0), "image-only regime must use g = 1"
        plots = list((art / "plots").rglob("*.png"))
        assert any("confusion" in p.name for p in plots) and any("roc" in p.name for p in plots)
        m2 = evaluate_checkpoint(cfg, state["ckpts"]["image_only_ce"], "test", None, False, torch.device("cpu"))
        assert list(m2["regimes"]) == ["full"]

    @check("benchmark: params, checkpoint MB, CPU latency")
    def t_bench():
        b = benchmark_checkpoint(cfg, state["ckpts"]["adaptive_gated_weighted_ce"])
        assert b["params_total"] > 4_000_000 and b["checkpoint_mb"] > 1 and b["cpu_mean_ms"] > 0

    for t in (t_split, t_pre, t_dataset, t_train, t_eval, t_bench):
        t()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="Only run Part A (synthetic tensors)")
    parser.add_argument("--keep", action="store_true", help="Keep the temporary working directory")
    args = parser.parse_args()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    t0 = time.time()
    part_a()
    if not args.quick:
        workdir = Path(tempfile.mkdtemp(prefix="skin_smoke_"))
        try:
            part_b(workdir)
        finally:
            if args.keep:
                print(f"Working dir kept at {workdir}")
            else:
                shutil.rmtree(workdir, ignore_errors=True)
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print("\n" + "=" * 70)
    print(f"SMOKE TEST: {len(RESULTS) - n_fail}/{len(RESULTS)} checks passed in {time.time() - t0:.0f}s")
    for name, ok, info in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  [{info}]")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
