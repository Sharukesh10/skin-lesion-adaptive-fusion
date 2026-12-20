"""Download HAM10000 from Kaggle, merge ``HAM10000_images_part_1`` + ``part_2`` and verify integrity.

Usage (Colab or local):
    python -m src.data.download_ham10000                 # download + merge + verify + resized cache
    python -m src.data.download_ham10000 --skip_download # only merge/verify an existing extraction
    python -m src.data.download_ham10000 --zip /path/to/skin-cancer-mnist-ham10000.zip

Requires a Kaggle API token at ``~/.kaggle/kaggle.json`` (Linux/Colab) or
``C:\\Users\\<you>\\.kaggle\\kaggle.json`` (Windows). See README "Kaggle API setup".
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from PIL import Image

from src.utils import add_common_args, cfg_path, get_logger, load_config, save_json

LOG = get_logger("download")
IMAGE_FOLDER_PATTERNS = ("HAM10000_images_part_1", "HAM10000_images_part_2", "ham10000_images_part_1", "ham10000_images_part_2")
REQUIRED_COLUMNS = ["lesion_id", "image_id", "dx", "age", "sex", "localization"]


def kaggle_download(dataset: str, dest: Path) -> Path:
    """Download the Kaggle dataset zip into ``dest`` using the official Kaggle CLI."""
    dest.mkdir(parents=True, exist_ok=True)
    token_paths = [Path.home() / ".kaggle" / "kaggle.json"]
    if not any(p.exists() for p in token_paths):
        import os

        if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
            raise RuntimeError(
                "Kaggle credentials not found. Place kaggle.json in ~/.kaggle/ (chmod 600 on Linux) "
                "or set KAGGLE_USERNAME / KAGGLE_KEY. See README > Kaggle API setup."
            )
    cmd = [sys.executable, "-m", "kaggle", "datasets", "download", "-d", dataset, "-p", str(dest)]
    LOG.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # Older kaggle versions are not runnable via -m; fall back to the console script.
        cmd =["kaggle", "datasets", "download", "-d", dataset, "-p", str(dest)]
        result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Kaggle download failed:\n{result.stdout}\n{result.stderr}")
    zips = sorted(dest.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not zips:
        raise RuntimeError(f"No zip found in {dest} after Kaggle download.")
    LOG.info("Downloaded %s (%.1f MB)", zips[0].name, zips[0].stat().st_size / 1e6)
    return zips[0]


def extract_zip(zip_path: Path, dest: Path) -> None:
    LOG.info("Extracting %s -> %s", zip_path.name, dest)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)


def find_metadata_csv(root: Path) -> Path:
    candidates = [p for p in root.rglob("*.csv") if p.name.lower() == "ham10000_metadata.csv"]
    if not candidates:
        raise FileNotFoundError(f"HAM10000_metadata.csv not found under {root}")
    return candidates[0]


def merge_image_folders(root: Path, out_dir: Path) -> int:
    """Copy every ``*.jpg`` from the part_1/part_2 folders (any case, any nesting) into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sources: List[Path] = []
    for pattern in IMAGE_FOLDER_PATTERNS:
        sources.extend(d for d in root.rglob(pattern) if d.is_dir() and d.resolve() != out_dir.resolve())
    if not sources:
        LOG.warning("No HAM10000_images_part_* folders found under %s", root)
    copied = 0
    for src_dir in sources:
        for img in src_dir.glob("*.jpg"):
            target = out_dir / img.name
            if not target.exists():
                shutil.move(str(img), str(target))
                copied += 1
    # Remove now-empty part folders to save disk.
    for src_dir in sources:
        try:
            if src_dir.exists() and not any(src_dir.iterdir()):
                src_dir.rmdir()
        except OSError:
            pass
    LOG.info("Merged %d images into %s", copied, out_dir)
    return copied


def verify_integrity(meta_csv: Path, image_dir: Path, expected: int, check_decode: bool = False) -> Dict[str, object]:
    """Check columns, counts, and that every metadata row has an image file (and vice versa)."""
    df = pd.read_csv(meta_csv)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Metadata CSV is missing columns {missing_cols}. Found: {list(df.columns)}")
    files = {p.stem for p in image_dir.glob("*.jpg")}
    ids = set(df["image_id"].astype(str))
    missing_images = sorted(ids - files)
    orphan_images = sorted(files - ids)
    report: Dict[str, object] = {
        "num_metadata_rows": int(len(df)),
        "num_unique_images": int(df["image_id"].nunique()),
        "num_unique_lesions": int(df["lesion_id"].nunique()),
        "num_image_files": len(files),
        "missing_images": missing_images[:20],
        "num_missing_images": len(missing_images),
        "num_orphan_images": len(orphan_images),
        "class_counts": df["dx"].value_counts().to_dict(),
        "missing_age": int(df["age"].isna().sum()),
        "unknown_sex": int((df["sex"].astype(str).str.lower() == "unknown").sum()),
        "unknown_localization": int((df["localization"].astype(str).str.lower() == "unknown").sum()),
    }
    if check_decode:
        bad: List[str] = []

        def _check(p: Path) -> Optional[str]:
            try:
                with Image.open(p) as im:
                    im.verify()
                return None
            except Exception:
                return p.name

        with ThreadPoolExecutor(max_workers=8) as ex:
            bad = [b for b in ex.map(_check, sorted(image_dir.glob("*.jpg"))) if b]
        report["corrupt_images"] = bad
    if len(df) != expected:
        LOG.warning("Expected %d metadata rows, found %d", expected, len(df))
    if missing_images:
        raise RuntimeError(f"{len(missing_images)} images referenced in metadata are missing, e.g. {missing_images[:5]}")
    LOG.info("Integrity OK: %d rows, %d lesions, %d image files.", len(df), report["num_unique_lesions"], len(files))
    return report


def build_resized_cache(image_dir: Path, out_dir: Path, short_side: int = 300, workers: int = 8) -> int:
    """Write a resized JPEG copy of every image (shorter side = ``short_side``) for faster training IO."""
    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(image_dir.glob("*.jpg"))

    def _resize(p: Path) -> int:
        target = out_dir / p.name
        if target.exists():
            return 0
        with Image.open(p) as im:
            im = im.convert("RGB")
            w, h = im.size
            scale = short_side / min(w, h)
            if scale < 1.0:
                im = im.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
            im.save(target, quality=95)
        return 1

    with ThreadPoolExecutor(max_workers=workers) as ex:
        n = sum(ex.map(_resize, images))
    LOG.info("Resized cache: %d new images written to %s", n, out_dir)
    return n


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--skip_download", action="store_true", help="Skip Kaggle download (data already extracted)")
    parser.add_argument("--zip", type=str, default=None, help="Use an already-downloaded Kaggle zip")
    parser.add_argument("--no_resize_cache", action="store_true", help="Do not build the resized image cache")
    parser.add_argument("--check_decode", action="store_true", help="Also decode-verify every JPEG (slower)")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)

    data_root = cfg_path(cfg, "data_root")
    image_dir = cfg_path(cfg, "image_dir")
    data_root.mkdir(parents=True, exist_ok=True)

    if args.zip:
        extract_zip(Path(args.zip), data_root)
    elif not args.skip_download:
        zip_path = kaggle_download(cfg["kaggle"]["dataset"], data_root)
        extract_zip(zip_path, data_root)
        zip_path.unlink(missing_ok=True)

    meta_src = find_metadata_csv(data_root)
    meta_dst = cfg_path(cfg, "metadata_csv")
    if meta_src.resolve() != meta_dst.resolve():
        meta_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(meta_src, meta_dst)

    merge_image_folders(data_root, image_dir)
    report = verify_integrity(meta_dst, image_dir, cfg["kaggle"]["expected_num_images"], args.check_decode)

    if cfg["data"].get("use_resized_cache", True) and not args.no_resize_cache:
        build_resized_cache(image_dir, cfg_path(cfg, "resized_image_dir"), cfg["data"]["resize_cache_short_side"])

    out = save_json(report, cfg_path(cfg, "artifacts_dir") / "data_integrity_report.json")
    LOG.info("Integrity report saved to %s", out)
    LOG.info("Class counts: %s", report["class_counts"])


if __name__ == "__main__":
    main()
