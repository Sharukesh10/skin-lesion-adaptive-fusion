---
title: DermaFuse AI
emoji: 🔬
colorFrom: teal
colorTo: slate
sdk: docker
app_port: 7860
---

# Explainable Skin Lesion Classification Using Adaptive Image–Metadata Fusion

B.Tech final-year project · RGM College of Engineering and Technology (Autonomous), Nandyal

A single lightweight **EfficientNet-B0** fuses with a **clinical-metadata MLP** (age, sex, lesion site) through a **learnable, availability-aware gate**. It classifies dermoscopic images from **HAM10000** into 7 classes and explains each prediction with **Grad-CAM**. It is trained to stay robust when metadata is **complete, partial or missing**, and it is evaluated on an independent **lesion-level** held-out test set.

| Class code | Clinical name |
|---|---|
| `akiec` | Actinic Keratoses / Intraepithelial Carcinoma (Bowen's disease) |
| `bcc` | Basal Cell Carcinoma |
| `bkl` | Benign Keratosis-like Lesions |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic Nevi |
| `vasc` | Vascular Lesions |

> ⚠️ This is academic research and an educational demo. It is **not** a medical device and must not be used for diagnosis.

---

## Contents
1. [How the system works](#1-how-the-system-works)
2. [Repository layout](#2-repository-layout)
3. [Workflow overview (Colab trains, Windows demos)](#3-workflow-overview)
4. [Kaggle API setup](#4-kaggle-api-setup)
5. [Google Colab: training and evaluation](#5-google-colab-training-and-evaluation)
6. [Local Windows (PowerShell): Streamlit demo](#6-local-windows-powershell-streamlit-demo)
7. [CLI reference (every command)](#7-cli-reference)
8. [What gets produced](#8-what-gets-produced)
9. [Troubleshooting](#9-troubleshooting)
10. [Viva / project-review cheatsheet](#10-viva--project-review-cheatsheet)
11. [DermaFuse AI web UI (FastAPI + React) — recommended demo](#11-dermafuse-ai-web-ui-fastapi--react)

---

## 1. How the system works

```
 Dermoscopic image ─► EfficientNet-B0 ─► GAP ─► Linear(1280→256)+LN+GELU+Drop(0.3) ─► h_img ─┐
                                                                                             │
 age, sex, site ─► impute + standardise + one-hot ─┐                                         ├─► Adaptive gate ─► h_fused ─► Head ─► 7 logits
                   availability mask m=[m_age,m_sex,m_loc] ─► Metadata MLP (→256) ─► h_meta ─┤        ▲
                                                                                             │        │
                                                     m ─────────────────────────────────────┴────────┘
 Gate:  g = σ(W₂·GELU(W₁·[h_img, h_meta, m]))  ∈ (0,1)^256
        g_eff = 1 − mean(m)·(1 − g)            (availability prior: no metadata ⇒ g_eff = 1)
        h_fused = g_eff ⊙ h_img + (1 − g_eff) ⊙ h_meta
        image weight = mean(g_eff), metadata weight = 1 − image weight   (shown live in the app)
 Head:  Linear(256→128) + GELU + Dropout(0.3) + Linear(128→7)
```

The key design points:

* **Leakage-free split.** Every `lesion_id` goes to exactly one of train, val or test (70/15/15, stratified by diagnosis, seed 42). Zero overlap is asserted in code, both when the splits are created and every time they are loaded.
* **The preprocessor is fitted on the train split only.** That covers the age median/mean/std and the one-hot vocabularies. `"unknown"`, empty values, NaN and ages outside `[1, 100]` all count as *missing*. HAM10000's `age == 0` rows are treated as missing on purpose; you can change this with `metadata.age_valid_range`.
* **Random metadata masking during training.** Per sample, all fields are kept with p = 0.5, 1–2 fields are dropped with p = 0.3, and all fields are dropped with p = 0.2. Missing fields get zeroed one-hots (or the neutral imputed age) and `m_k = 0`.
* **Deterministic evaluation regimes.** These are `full`, `partial_age_only`, `partial_no_age`, `partial_no_sex`, `partial_no_loc` and `none` (image-only).
* **Class imbalance.** The suite compares unweighted CE with class-weighted CE, and focal loss is available as an option. Validation macro-F1 is used for model selection, never test metrics.
* **Grad-CAM.** The gradient of the chosen class logit flows back through the head and the gate into `backbone.features[-1]`. Because of that, the heat-map explains the *exact* multimodal prediction.

## 2. Repository layout

```text
skin-lesion-adaptive-fusion/
├── README.md                    ← this guide
├── requirements-api.txt         ← CPU deps for the DermaFuse web UI backend
├── backend/                     ← FastAPI: main.py (routes + serves the UI), inference.py, schemas.py
├── frontend/                    ← React 18 + TS + Vite + Tailwind UI (prebuilt in frontend/dist)
├── demo_test_images/            ← optional: <dx>_<ISIC id>.jpg one-click viva samples
├── requirements.txt             ← full deps (Colab / GPU)
├── requirements-app.txt         ← light CPU deps for the Streamlit demo
├── configs/config.yaml          ← every path, seed, hyper-parameter, masking prob, class name
├── src/
│   ├── utils.py                 ← config + --set overrides, seeding, device, IO, checkpoints, logging
│   ├── data/
│   │   ├── download_ham10000.py ← Kaggle download, merge part_1+part_2, integrity report, resized cache
│   │   ├── split_dataset.py     ← stratified lesion-level split + leakage assertions + stats
│   │   ├── preprocessing.py     ← metadata encoder (train-only fit) + availability mask + transforms
│   │   └── dataset.py           ← Dataset with dynamic masking (train) and deterministic eval regimes
│   ├── models/
│   │   ├── backbones.py         ← efficientnet_b0 | mobilenet_v3_large | resnet50
│   │   ├── metadata_mlp.py      ← metadata branch
│   │   ├── adaptive_fusion.py   ← adaptive gate + concat baseline + image-only baseline
│   │   └── classifier.py        ← unified model (image_only | concat | adaptive_gated)
│   ├── training/
│   │   ├── losses.py            ← CE, class-weighted CE, focal
│   │   └── train.py             ← AMP, cosine LR + warm-up, early stopping, resume
│   ├── evaluation/
│   │   ├── evaluate.py          ← test metrics across metadata regimes
│   │   ├── analysis.py          ← confusion matrix, ROC, per-class, MEL–NV & BKL–NV audit, plots
│   │   └── benchmark.py         ← params, size, CPU/GPU latency (+ base-paper ensemble comparison)
│   └── explainability/
│       └── gradcam.py           ← multimodal Grad-CAM + overlay + gallery CLI
├── app/streamlit_app.py         ← interactive demo
├── notebooks/train_colab.ipynb  ← turnkey Colab notebook
├── scripts/
│   ├── run_ablations.py         ← full ablation suite → ablation_summary.csv/.md
│   └── smoke_test.py            ← offline synthetic end-to-end check
└── artifacts/                   ← splits, preprocessor, checkpoints, results, plots (git-ignored)
```

## 3. Workflow overview

| Step | Where | What |
|---|---|---|
| 1 | Kaggle website | Create an API token (`kaggle.json`) |
| 2 | Google Drive | Upload the project zip and `kaggle.json` |
| 3 | Google Colab (T4) | Run `notebooks/train_colab.ipynb` to download data, split, train the 6 ablation runs, evaluate and export **`artifacts_bundle.zip`** |
| 4 | Windows laptop | Create a venv, install CPU PyTorch and the app deps, extract the bundle, run `streamlit run app/streamlit_app.py` |

The laptop never trains anything. It only loads `best_adaptive.pt` (≈18 MB) and runs it on the CPU.

## 4. Kaggle API setup

1. Sign in at <https://www.kaggle.com>, then go to **your avatar → Settings → API → Create New Token**. Your browser downloads `kaggle.json`.
2. Open <https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000> once while signed in. Accept the terms if Kaggle asks.
3. **For Colab:** upload `kaggle.json` into `MyDrive/skin-lesion-adaptive-fusion/`. If it isn't there, the notebook prompts you to upload it.
4. **For a local download (optional):** put the file at `C:\Users\<you>\.kaggle\kaggle.json` on Windows or `~/.kaggle/kaggle.json` on Linux/macOS (then run `chmod 600`).

Never commit `kaggle.json`; it is already in `.gitignore`.

## 5. Google Colab: training and evaluation

1. **Upload the code.** Zip the `skin-lesion-adaptive-fusion/` folder so the zip contains `skin-lesion-adaptive-fusion/src/...`. Upload it as `MyDrive/skin-lesion-adaptive-fusion/skin-lesion-adaptive-fusion.zip`. If you'd rather use GitHub, push the repo and set `GIT_REPO_URL` in notebook cell 3.
2. **Open the notebook.** Go to <https://colab.research.google.com>, choose **File → Upload notebook**, and pick `notebooks/train_colab.ipynb`. You can also open it straight from Drive.
3. **Enable the GPU.** Choose **Runtime → Change runtime type → T4 GPU → Save**.
4. **Run everything.** Choose **Runtime → Run all** and approve the Drive mount pop-up. The notebook then does the following:
   * symlinks `artifacts/` to `MyDrive/skin-lesion-adaptive-fusion/artifacts`, so every checkpoint lands in Drive;
   * caches the Kaggle zip in Drive, so later sessions skip the download;
   * runs the split, then the smoke test, then the full ablation suite (≈1–1.5 h on a T4), then evaluation, benchmarks and Grad-CAM galleries;
   * writes **`MyDrive/skin-lesion-adaptive-fusion/artifacts_bundle.zip`** and also offers it as a browser download.
5. **Download** `artifacts_bundle.zip` from Drive if the browser download didn't start.

**Recovering after a disconnect:** re-run cells 1–4 and then the ablation cell. Finished runs are detected through `train_summary.json` and skipped. A run that was interrupted resumes from `<run>_last.pt`.

## 6. Local Windows (PowerShell): Streamlit demo

Run these in **PowerShell** inside VS Code (`Terminal → New Terminal`), from the folder where you extracted the project.

```powershell
# 1) Python 3.10 - 3.12 recommended
python --version

# 2) Virtual environment
cd C:\path\to\skin-lesion-adaptive-fusion
python -m venv .venv
.venv\Scripts\Activate.ps1          # prompt now starts with (.venv)

# 3) CPU-only PyTorch (≈200 MB instead of ≈2.5 GB CUDA build), then the light app deps
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-app.txt

# 4) Put the trained artifacts in place (creates artifacts\checkpoints\best_adaptive.pt etc.)
Expand-Archive -Path "$HOME\Downloads\artifacts_bundle.zip" -DestinationPath . -Force
Get-ChildItem artifacts\checkpoints

# 5) Launch the demo (opens http://localhost:8501)
streamlit run app/streamlit_app.py --browser.gatherUsageStats false
```

The next time you run the demo, only these two commands are needed: `.venv\Scripts\Activate.ps1`, then `streamlit run app/streamlit_app.py`.

To run the offline smoke test on the laptop (≈1 min on CPU, no dataset needed), first install `pip install scikit-learn`, then run `python scripts/smoke_test.py`.

## 7. CLI reference

Every script reads `configs/config.yaml`. Any value can be overridden with `--set section.key=value`, and the flag can be repeated. Run all commands from the repo root.

```bash
# Data
python -m src.data.download_ham10000                       # Kaggle download + merge + integrity + resized cache
python -m src.data.download_ham10000 --zip path/to/skin-cancer-mnist-ham10000.zip
python -m src.data.split_dataset                           # lesion-level 70/15/15 split (seed 42) + leakage check

# Single training run
python -m src.training.train --fusion adaptive_gated --loss weighted_ce --run_name best_adaptive
python -m src.training.train --fusion image_only --loss ce
python -m src.training.train --fusion concat --loss weighted_ce --epochs 15 --batch_size 32
python -m src.training.train --fusion adaptive_gated --loss focal
python -m src.training.train --fusion adaptive_gated --loss weighted_ce --no_masking          # masking ablation
python -m src.training.train --fusion adaptive_gated --loss weighted_ce --backbone mobilenet_v3_large
python -m src.training.train --fusion adaptive_gated --loss weighted_ce --run_name best_adaptive --resume

# Full ablation suite (restartable)
python scripts/run_ablations.py --compare_ensemble
python scripts/run_ablations.py --set ablation.include_focal=true --set ablation.include_adaptive_no_masking=true
python scripts/run_ablations.py --only adaptive_gated_weighted_ce image_only_weighted_ce

# Evaluation on the held-out test set (all metadata regimes)
python -m src.evaluation.evaluate --checkpoint artifacts/checkpoints/best_adaptive.pt
python -m src.evaluation.evaluate --checkpoint artifacts/checkpoints/best_adaptive.pt --regimes full partial_no_loc none

# Efficiency benchmark (+ base-paper 3-CNN ensemble on the same hardware)
python -m src.evaluation.benchmark --checkpoint artifacts/checkpoints/best_adaptive.pt --compare_ensemble

# Grad-CAM gallery for the report
python -m src.explainability.gradcam --checkpoint artifacts/checkpoints/best_adaptive.pt --classes mel nv bkl --n_per_class 3 --regime full

# Sanity check (offline, synthetic)
python scripts/smoke_test.py            # full (≈20 s on Colab, ≈1 min on a laptop)
python scripts/smoke_test.py --quick    # tensors only
```

`scripts/run_ablations.py` copies the adaptive-gated run with the **best validation macro-F1** to `artifacts/checkpoints/best_adaptive.pt`, which is the file the app loads by default. If you train a single model instead, pass `--run_name best_adaptive`.

## 8. What gets produced

| File | Content |
|---|---|
| `artifacts/splits/{train,val,test}.csv`, `split_stats.json` | Lesion-level splits, class counts, leakage-check result |
| `artifacts/metadata_preprocessor.joblib` | Train-fitted metadata encoder (also embedded in every checkpoint) |
| `artifacts/checkpoints/<run>.pt` | Best model per run (by val macro-F1); `best_adaptive.pt` is the selected proposed model |
| `artifacts/results/ablation_summary.csv / .md` | Main comparison table, robustness table, efficiency table, pairwise audit |
| `artifacts/results/robustness_summary.csv` | Macro-F1, balanced accuracy and gate weight under every metadata regime |
| `artifacts/results/pairwise_summary.csv` | MEL-vs-NV and BKL-vs-NV confusion counts, recall/precision, error rates |
| `artifacts/results/<run>/` | `metrics_test.json`, `per_class_test.csv`, `predictions_test_<regime>.csv`, `history.csv`, `train.log` |
| `artifacts/results/benchmark_<run>.json / .md` | Params, MB, CPU/GPU ms per image (and ensemble comparison) |
| `artifacts/plots/<run>/` | Training curves, confusion matrices, ROC curves, gate-weight histograms, Grad-CAM galleries |

Metrics reported: Accuracy, **Balanced accuracy**, Macro precision, Macro recall, **Macro F1**, Weighted F1, Macro one-vs-rest **ROC-AUC**, plus per-class precision/recall/F1/AUC.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, answer `Y`, then activate again. For a one-off session: `Set-ExecutionPolicy -Scope Process Bypass`. |
| `pip install torch` downloads ~2.5 GB / runs out of disk | Install the CPU wheel: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`. |
| `No matching distribution found for torch` on Windows | Your Python is too new or 32-bit. Install 64-bit Python 3.10–3.12 from python.org, recreate the venv. |
| App says *No checkpoint found* | Extract `artifacts_bundle.zip` in the **repo root**, so the path is `artifacts\checkpoints\best_adaptive.pt` and not `artifacts\artifacts\...`. |
| `ModuleNotFoundError: No module named 'src'` | Run commands from the repo root (`cd skin-lesion-adaptive-fusion`), using `python -m src....`. |
| Colab disconnected mid-training | Re-run cells 1–4, then the ablation cell. Runs resume from `*_last.pt` in Drive. |
| `CUDA out of memory` | Add `--set train.batch_size=32` (or `16`). For evaluation: `--set evaluation.batch_size=64`. Restart the runtime if memory stays allocated. |
| `Kaggle credentials not found` / `403 Forbidden` | Check `kaggle.json` placement and permissions (`chmod 600`), and accept the dataset terms on the Kaggle page once. |
| `Metadata CSV is missing columns [...]` / `KeyError: 'localization'` | The CSV must be the original `HAM10000_metadata.csv` (columns `lesion_id, image_id, dx, dx_type, age, sex, localization`). If your copy uses other names, set them, e.g. `--set metadata.loc_col=site`. |
| `images referenced in metadata are missing` | Extraction was incomplete. Delete `data/HAM10000`, then re-run `python -m src.data.download_ham10000`. |
| Training is slow on Colab | Make sure the resized cache exists (`data/HAM10000/images_300`); the download script builds it. Keep `train.num_workers=2`. |
| Streamlit is slow the first time | The first load builds the model (a few seconds). After that it is cached; each prediction is ~50–150 ms on a laptop CPU. |

## 10. Viva / project-review cheatsheet

**How each design choice answers a base-paper limitation** (Sravani & Koppu, 2026: an EfficientNet-B3 + DenseNet201 + ResNet101 weighted soft-voting ensemble):

| Base-paper limitation | What we did | Where to show it |
|---|---|---|
| Three CNNs → high compute | One EfficientNet-B0 (≈4.5 M params incl. fusion) | `benchmark_*.md`: params, MB and ms/img next to the 3-CNN ensemble measured on the same hardware |
| No clinical metadata | Age, sex and site go through an MLP branch | `ablation_summary.md`: `image_only` vs `concat` vs `adaptive_gated` |
| No handling of missing metadata | Random masking in training + availability bits + gate conditioned on them | Robustness table (full → partial → image-only); gate histograms |
| No independent held-out test | Lesion-level 70/15/15 split with leakage assertions; model chosen on **val** only | `split_stats.json` ("PASSED"), the `assert_no_leakage` code |
| Deployment efficiency | CPU latency measured; Streamlit app shows live ms | App timing metrics; `benchmark_*.json` |
| MEL–NV / BKL–NV overlap | Class-weighted CE vs CE, plus a dedicated pairwise audit | `pairwise_summary.csv`, MEL recall column |
| Explainability | Grad-CAM through the fusion head (multimodal) | App panel 5; `gradcam_gallery_*.png` |

**Likely questions and short answers**

* *Why lesion-level splitting?* HAM10000 has several photos of the same lesion. An image-level split leaks near-duplicates into the test set and inflates accuracy.
* *Why macro-F1 and balanced accuracy rather than accuracy?* NV is about 67 % of the data, so a model that always says "nv" already reaches ~67 % accuracy. Macro metrics weight every class equally.
* *What does the gate learn?* It learns a per-dimension trust between image and metadata features, conditioned on which fields are present. The app shows its mean as "Image %" vs "Metadata %".
* *What happens with no metadata?* The availability prior makes `g_eff = 1`, so the prediction comes purely from the image pathway. Because 20 % of training samples are image-only, that pathway is trained for this case and doesn't collapse.
* *Why not just concatenate?* Concatenation gives every sample a fixed mixture and has no notion of availability. The ablation compares the two directly.
* *Is Grad-CAM showing only the image branch?* The heat-map lives on the image feature map, but the gradient comes from the *fused* logit. Changing the metadata changes the explanation.
* *Why was the model selected on validation?* Choosing on test would make the test score optimistic. Test is touched once, after selection.

**Live demo script (≈3 minutes)**

1. Upload a test image (for example a `mel` image from `artifacts/splits/test.csv`) and set age, sex and location. Point out the **Complete Metadata** badge, the prediction with confidence, the ranked bars and the gate split (e.g. Image 70 % / Metadata 30 %).
2. Set **Location → Unknown**. The badge switches to **Incomplete Metadata**, and the gate shifts toward the image.
3. Tick **Age unknown** and set **Sex → Unknown**. The badge shows **Image-Only** and the gate reads **Image 100 %**, while the prediction still works.
4. In Grad-CAM, switch *Explain class* between **MEL** and **NV** to show *why* the model preferred one over the other. Adjust the opacity slider.
5. Finish on the CPU latency metric and the efficiency table (single B0 vs the 3-CNN ensemble).

---

### References
Tschandl et al. (2018), *The HAM10000 dataset*, Scientific Data · Tan & Le (2019), *EfficientNet*, ICML · Selvaraju et al. (2017), *Grad-CAM*, ICCV · Gessert et al. (2020) · Das et al. (2025) · Sonuç et al. (2026) · Sravani & Koppu (2026).

---

## 11. DermaFuse AI web UI (FastAPI + React)

This is the clinical-workstation UI for live demos and faculty reviews. It runs on CPU, and the API and the interface share **one URL: <http://127.0.0.1:8000>**. The backend reuses the verified pipeline directly: `load_model_from_checkpoint`, `MetadataPreprocessor`, `get_eval_transforms`/`denormalize` and `GradCAM` (as a context manager, so hooks are always removed). It never retrains or modifies anything in `src/`, `configs/`, `scripts/`, `notebooks/` or `artifacts/`. The Streamlit app is kept as a backup.

`frontend/dist/` is **prebuilt**, so you don't need Node.js to run the demo. Node 18+ is only needed if you change the UI.

### Production demo (single command after setup)

**macOS (Terminal)**
```bash
cd skin-lesion-adaptive-fusion
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision                 # macOS wheels are CPU/Apple-silicon builds
pip install -r requirements-api.txt
python -m backend.main                        # → http://127.0.0.1:8000
```

**Windows (PowerShell)**
```powershell
cd C:\path\to\skin-lesion-adaptive-fusion
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-api.txt
python -m backend.main                        # → http://127.0.0.1:8000
```

Later runs only need two commands: activate the venv, then `python -m backend.main`. Open <http://127.0.0.1:8000>. The interactive API docs are at <http://127.0.0.1:8000/docs>.
If port 8000 is busy, run `$env:PORT=8010; python -m backend.main` on Windows or `PORT=8010 python -m backend.main` on macOS.

### Development mode (hot reload)
```bash
# terminal 1 - API with auto-reload
uvicorn backend.main:app --reload --port 8000
# terminal 2 - UI dev server (proxies /api to :8000)
cd frontend && npm install && npm run dev      # → http://localhost:5173
# rebuild the production bundle served on :8000
cd frontend && npm run build
```

### One-click demo samples
Put images named `<dx>_<ISIC id>.jpg` in `demo_test_images/` at the project root, for example `mel_ISIC_0030443.jpg`. The UI then shows a chip for each one. One click loads the image, fills in its **real** age, sex and site, analyzes it, and shows a *Ground Truth ✓ Match / ✗ Mismatch* pill.
Metadata is looked up in this order:
1. `demo_test_metadata.csv` (optional; columns `image_id,dx,age,sex,localization`)
2. `artifacts/splits/test.csv` (then `val.csv` and `train.csv`)
3. `data/HAM10000/HAM10000_metadata.csv`

### API
| Method | Route | Purpose |
|---|---|---|
| GET | `/api/health` | Model status, device, backbone, params, active checkpoint, available `.pt` files (no `*_last.pt`), sex/site options |
| POST | `/api/checkpoint` | Hot-swap checkpoint, e.g. `{"name": "adaptive_gated_weighted_ce.pt"}` (2-model LRU cache) |
| GET | `/api/model-info` | Parsed `ablation_summary.csv`, `robustness_summary.csv`, `pairwise_summary.csv`, `benchmark_*.json`, `split_stats.json` (missing → `null`) |
| GET | `/api/samples`, `/api/samples/{file}` | Demo samples (+ `?thumb=1` thumbnails) |
| POST | `/api/predict` | multipart `file` (or `image_id`), `age`, `sex`, `localization`, `include_gradcam`, `colormap` (`turbo`/`inferno`/`jet`), `target_class`, `alpha` |
| POST | `/api/gradcam` | Re-render Grad-CAM for another class or colormap (maps are cached, so changing the colormap is instant) |
| POST | `/api/compare-modes` | Same image → image-only, partial (age only, or the first available field) and complete |

### Live viva flow with the new UI
1. Click the **MEL** sample chip. The image, real metadata, prediction, ground-truth pill, gate split and Grad-CAM all appear in one go.
2. Set **Site → Unknown**, then tick **Age unknown**. The analysis re-runs live: the pill morphs Complete → Partial → Image-Only and the gate bar moves to 100% image.
3. Click **Compare All 3 Modes** to show the same lesion side by side with confidence deltas and gate routing.
4. Click the **NV** bar in the probability chart, or the NV target chip. Grad-CAM switches to *why NV?*. Use **Split Compare** and drag the curtain.
5. Open **Model Card** to show the ablation table, robustness chart against the image-only baseline, the MEL–NV / BKL–NV audit, and the 4.5M vs 71M efficiency comparison.
6. Switch the checkpoint in the header (for example `adaptive_gated_weighted_ce.pt`). The current image re-analyzes automatically.
7. Toggle dark mode for low-glare inspection of heat-maps on the projector.
