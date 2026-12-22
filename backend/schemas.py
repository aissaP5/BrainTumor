"""Contrats Pydantic v2 stricts partagés entre l'API, le ML et les services LLM."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.config import TUMOR_RADIUS_MAX, TUMOR_RADIUS_MIN

DiagnosticClass = Literal["glioma", "meningioma", "notumor", "pituitary"]
PlaneClass = Literal["axial", "coronal", "sagittal", "unknown"]
AspectOrientation = Literal["horizontal", "vertical", "unknown"]
LocalizationSource = Literal["unet_0.50", "unet_0.20", "resnet_gradcam_fallback", "none"]
LocalizationTrigger = Literal["both_tumor", "vit_only", "resnet_only", "none"]
Hemisphere = Literal["right", "left", "midline", "indeterminate_sagittal", "unknown"]
LLMProvider = Literal["groq", "gemini", "local"]
LLMSource = Literal["groq", "gemini", "local_fallback"]
ParenchymalNode = Literal[
    "SM_Cerebrum_L.001",
    "SM_Cerebrum_R.001",
    "SM_Cerebellum.001",
    "SM_Brainstem.001",
]


def _validate_finite_vec3(values: list[float]) -> list[float]:
    if len(values) != 3:
        raise ValueError("Un vecteur 3D doit contenir exactement 3 coordonnées.")
    cleaned: list[float] = []
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError("Les coordonnées 3D doivent être finies.")
        cleaned.append(fv)
    return cleaned


class AnatomicalHints(BaseModel):
    model_config = ConfigDict(extra="ignore")

    laterality: str
    axis_position: str
    sagittal_warning: str | None = None
    plane_warning: str | None = None


class SpatialJSON(BaseModel):
    """Charge JSON compacte transmise au LLM (aucune image brute envoyée)."""

    model_config = ConfigDict(extra="ignore")

    tumor_class: DiagnosticClass
    vit_confidence: float = Field(ge=0.0, le=1.0)
    resnet_class: DiagnosticClass
    resnet_confidence: float = Field(ge=0.0, le=1.0)
    models_agree: bool
    plane: PlaneClass
    plane_available: bool = True
    plane_confidence: float = Field(ge=0.0, le=1.0)
    aspect_orientation: AspectOrientation
    p_vertical: float | None = Field(default=None, ge=0.0, le=1.0)
    crop_aspect_ratio_hw: float = Field(gt=0.0)
    tumor_detected_in_mask: bool
    localization_trigger: LocalizationTrigger = "none"
    localization_reliable: bool = False
    fallback_model_source: Literal["resnet50"] | None = None
    fallback_target_class: DiagnosticClass | None = None
    centroid_xy_norm: list[float] | None = None
    bbox_xyxy_norm: list[float] | None = None
    mask_area_pct_of_crop: float = Field(ge=0.0, le=100.0)
    localization_source: LocalizationSource
    anatomical_hints: AnatomicalHints


class NearbyStructure(BaseModel):
    """Structure fonctionnelle voisine ancrée dans l'espace métrique du GLB."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=120)
    mesh_node: ParenchymalNode
    anchor_3d_meters: list[float] = Field(min_length=3, max_length=3)
    role: str = Field(min_length=1, max_length=240)
    relation: str = Field(min_length=1, max_length=160)

    @field_validator("anchor_3d_meters")
    @classmethod
    def check_anchor(cls, value: list[float]) -> list[float]:
        return _validate_finite_vec3(value)


class LLMAnatomyDraft(BaseModel):
    """Schéma structuré retourné par Groq/Gemini avant validation géométrique."""

    model_config = ConfigDict(extra="ignore")

    has_tumor: bool
    primary_region: str = Field(min_length=1, max_length=160)
    hemisphere: Hemisphere
    target_mesh_node: ParenchymalNode
    position_3d_meters: list[float] = Field(min_length=3, max_length=3)
    radius_meters: float = Field(ge=TUMOR_RADIUS_MIN, le=TUMOR_RADIUS_MAX)
    uncertainty_note: str = Field(min_length=1, max_length=600)
    nearby_structures: list[NearbyStructure] = Field(default_factory=list, max_length=6)
    pedagogical_summary_fr: str = Field(min_length=1, max_length=1400)

    @field_validator("position_3d_meters")
    @classmethod
    def check_position(cls, value: list[float]) -> list[float]:
        return _validate_finite_vec3(value)

    @field_validator("radius_meters")
    @classmethod
    def check_radius(cls, value: float) -> float:
        fv = float(value)
        if not math.isfinite(fv):
            raise ValueError("Le rayon doit être un nombre fini.")
        return fv


class AnatomyAnnotation3D(LLMAnatomyDraft):
    """Contrat final 3D vérifié et borné géométriquement côté serveur."""

    llm_source: LLMSource = "local_fallback"
    fallback_reason: str | None = None
    projection_quality: Literal["unet_estimated", "gradcam_approx", "uncertain_anchor", "none"] = "none"
    geometry_authoritative: bool = True


class ModelPred(BaseModel):
    predicted_class: DiagnosticClass
    predicted_index: int = Field(ge=0, le=3)
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[DiagnosticClass, float]
    p_tumor: float = Field(ge=0.0, le=1.0)
    latency_ms: float = Field(ge=0.0)


class ModelsLoaded(BaseModel):
    vit_base: bool
    resnet50: bool
    plane_resnet50: bool
    tumor_unet: bool


class LLMProvidersConfigured(BaseModel):
    groq: bool
    gemini: bool


class CalibratedThresholds(BaseModel):
    standard: float
    resnet: float
    vit: float
    validated_on_val_split: bool = False
    provenance_note: str = ""


class HealthResponse(BaseModel):
    device: str
    models_loaded: ModelsLoaded
    brain_glb_available: bool
    demo_samples_count: int
    brisc_metrics: dict[str, Any] | None = None
    llm_providers_configured: LLMProvidersConfigured
    calibrated_thresholds: CalibratedThresholds
    preprocessing_parity_note: str = ""
    missing_artifacts: list[str] = Field(default_factory=list)


class SampleItem(BaseModel):
    id: str
    filename: str
    category: str | None = None
    ground_truth: DiagnosticClass | None = None
    thumbnail_url: str


class SamplesResponse(BaseModel):
    samples: list[SampleItem]
    blind_safe: bool = True


class GroundTruthResponse(BaseModel):
    sample_id: str
    category: str
    ground_truth: DiagnosticClass


class PredictResponse(BaseModel):
    cache_key: str
    filename: str
    source: Literal["upload", "gallery"]
    sample_id: str | None = None
    ground_truth: DiagnosticClass | None = None
    cropped_image_b64: str
    unet_mask_b64: str | None = None
    agreement: bool
    needs_review: bool
    review_reasons: list[str] = Field(default_factory=list)
    vit: ModelPred
    resnet: ModelPred
    spatial_json: SpatialJSON
    annotation_3d: AnatomyAnnotation3D


class Remap3DRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cache_key: str = Field(min_length=4, max_length=64)
    llm_provider: LLMProvider


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cache_key: str = Field(min_length=4, max_length=64)
    target_class: int | None = Field(default=None, ge=0, le=3)


class ExplainResponse(BaseModel):
    target_class_index: int = Field(ge=0, le=3)
    target_class_name: DiagnosticClass
    vit_predicted_class: DiagnosticClass
    resnet_predicted_class: DiagnosticClass
    target_matches_vit: bool = True
    target_matches_resnet: bool = True
    resnet_gradcam_b64: str | None = None
    vit_gradcam_b64: str | None = None
    vit_attention_rollout_b64: str | None = None
    rollout_is_class_agnostic: bool = True
    warnings: list[str] = Field(default_factory=list)
