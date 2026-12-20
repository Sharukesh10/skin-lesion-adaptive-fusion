"""Pydantic response/request models for the DermaFuse API (also documented at /docs)."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

InputMode = Literal["complete", "partial", "image_only"]


class ClassInfo(BaseModel):
    code: str
    name: str
    description: str = ""


class SiteGroup(BaseModel):
    label: str
    options: List[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    torch_threads: int
    checkpoints: List[str]
    active_checkpoint: Optional[str] = None
    run_name: Optional[str] = None
    backbone: Optional[str] = None
    fusion_mode: Optional[str] = None
    loss: Optional[str] = None
    params_total: Optional[int] = None
    params_millions: Optional[float] = None
    checkpoint_mb: Optional[float] = None
    input_size: Optional[int] = None
    val_metrics: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    classes: List[ClassInfo]
    sex_options: List[str]
    localization_options: List[str]
    site_groups: List[SiteGroup]
    age_range: Optional[List[float]] = None


class CheckpointRequest(BaseModel):
    name: str = Field(..., examples=["best_adaptive.pt"])


class ClassProbability(BaseModel):
    code: str
    name: str
    probability: float


class TopPrediction(BaseModel):
    code: str
    name: str
    description: str = ""
    confidence: float


class GradCamImages(BaseModel):
    original: str
    heatmap: str
    overlay: str


class ActiveFields(BaseModel):
    age: bool
    sex: bool
    localization: bool


class PredictResponse(BaseModel):
    image_id: str
    checkpoint: str
    fusion_mode: str
    prediction: TopPrediction
    probabilities: List[ClassProbability]
    image_weight: Optional[float]
    meta_weight: Optional[float]
    gate_explanation: str
    input_mode: InputMode
    active_fields: ActiveFields
    active_count: int
    target_class: str
    colormap: str
    gradcam: Optional[GradCamImages]
    inference_ms: float
    gradcam_ms: Optional[float]
    gradcam_cached: bool
    image_size: List[int]


class GradCamResponse(BaseModel):
    image_id: str
    target_class: str
    colormap: str
    gradcam: GradCamImages
    gradcam_ms: float
    gradcam_cached: bool


class ModeResult(BaseModel):
    mode: InputMode
    label: str
    note: str
    prediction: TopPrediction
    probabilities: List[ClassProbability]
    image_weight: Optional[float]
    meta_weight: Optional[float]
    active_fields: ActiveFields
    active_count: int
    effective_mode: InputMode
    inference_ms: float


class CompareResponse(BaseModel):
    image_id: str
    checkpoint: str
    fusion_mode: str
    results: List[ModeResult]


class SampleItem(BaseModel):
    filename: str
    image_id: str
    dx: Optional[str]
    name: Optional[str]
    age: Optional[float]
    sex: Optional[str]
    localization: Optional[str]
    metadata_source: Optional[str]
    split: Optional[str]
    url: str
    thumb_url: str


class SamplesResponse(BaseModel):
    available: bool
    samples: List[SampleItem]
