"""DermaFuse AI - FastAPI backend (serves the API and the built React UI on one URL).

Run from the project root:
    python -m backend.main                 # http://127.0.0.1:8000  (API + UI)
    uvicorn backend.main:app --reload      # dev, with auto-reload

Interactive API docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from starlette.concurrency import run_in_threadpool  # noqa: E402

from backend import inference  # noqa: E402
from backend.inference import InferenceService, ServiceError  # noqa: E402
from backend.schemas import (  # noqa: E402
    CheckpointRequest, CompareResponse, GradCamResponse, HealthResponse, PredictResponse, SamplesResponse,
)

DIST = ROOT / "frontend" / "dist"

app = FastAPI(title="DermaFuse AI", version="1.0.0",
              description="Explainable skin lesion classification with adaptive image-metadata fusion (research demo).")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],   # Vite dev server
    allow_methods=["*"], allow_headers=["*"],
)
service = InferenceService()


@app.exception_handler(ServiceError)
async def service_error_handler(_: Request, exc: ServiceError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content={"detail": exc.message})


def _age(value: Optional[str]) -> Optional[float]:
    if value is None or str(value).strip() == "" or str(value).strip().lower() in ("unknown", "null", "none"):
        return None
    try:
        return float(value)
    except ValueError:
        raise ServiceError(422, f"age must be a number, got '{value}'")


def _bool(value: Optional[str], default: bool = True) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


async def _resolve_image(file: Optional[UploadFile], image_id: Optional[str]) -> str:
    if file is not None:
        image_id, _ = service.store_image(await file.read())
        return image_id
    if image_id:
        service.get_image(image_id)
        return image_id
    raise ServiceError(422, "Provide an image file or an image_id from a previous /api/predict call.")


# ------------------------------------------------------------------------------ API
@app.get("/api/health", response_model=HealthResponse)
def health():
    return service.health()


@app.post("/api/checkpoint", response_model=HealthResponse)
def set_checkpoint(req: CheckpointRequest):
    service.set_checkpoint(req.name)
    return service.health()


@app.get("/api/model-info")
def model_info():
    return inference.model_info()


@app.get("/api/samples", response_model=SamplesResponse)
def samples():
    names = [c["code"] for c in service.health()["classes"]]
    items = inference.list_samples(names)
    return {"available": bool(items), "samples": items}


@app.get("/api/samples/{filename}")
def sample_file(filename: str, thumb: int = 0):
    path = inference.sample_path(filename)
    if thumb:
        return Response(inference.sample_thumbnail(path), media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=3600"})
    return FileResponse(path, headers={"Cache-Control": "max-age=3600"})


@app.post("/api/predict", response_model=PredictResponse)
async def predict(
    file: Optional[UploadFile] = File(None),
    image_id: Optional[str] = Form(None),
    age: Optional[str] = Form(None),
    sex: Optional[str] = Form(None),
    localization: Optional[str] = Form(None),
    include_gradcam: Optional[str] = Form("true"),
    colormap: str = Form("turbo"),
    target_class: Optional[str] = Form(None),
    alpha: float = Form(0.5),
):
    iid = await _resolve_image(file, image_id)
    return await run_in_threadpool(service.predict, iid, _age(age), sex, localization,
                                   _bool(include_gradcam), colormap, target_class or None, alpha)


@app.post("/api/gradcam", response_model=GradCamResponse)
async def gradcam(
    file: Optional[UploadFile] = File(None),
    image_id: Optional[str] = Form(None),
    age: Optional[str] = Form(None),
    sex: Optional[str] = Form(None),
    localization: Optional[str] = Form(None),
    target_class: Optional[str] = Form(None),
    colormap: str = Form("turbo"),
    alpha: float = Form(0.5),
):
    iid = await _resolve_image(file, image_id)
    return await run_in_threadpool(service.gradcam, iid, _age(age), sex, localization, target_class or None, colormap, alpha)


@app.post("/api/compare-modes", response_model=CompareResponse)
async def compare_modes(
    file: Optional[UploadFile] = File(None),
    image_id: Optional[str] = Form(None),
    age: Optional[str] = Form(None),
    sex: Optional[str] = Form(None),
    localization: Optional[str] = Form(None),
):
    iid = await _resolve_image(file, image_id)
    return await run_in_threadpool(service.compare_modes, iid, _age(age), sex, localization)


@app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE"])
def api_not_found(rest: str):
    raise HTTPException(404, f"Unknown API route /api/{rest}")


# ------------------------------------------------------------------------------ UI (built SPA)
if (DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    index = DIST / "index.html"
    if not index.exists():
        return JSONResponse(status_code=503, content={
            "detail": "Frontend not built. Run: cd frontend && npm install && npm run build  (API is live at /docs)"})
    candidate = (DIST / full_path).resolve()
    if full_path and candidate.is_file() and DIST.resolve() in candidate.parents:
        return FileResponse(candidate)
    return FileResponse(index, headers={"Cache-Control": "no-cache"})


def run() -> None:
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"\n  DermaFuse AI  ->  http://{host}:{port}   (API docs: http://{host}:{port}/docs)\n")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    run()
