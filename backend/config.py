"""Configuration centralisée, chemins d'artefacts et sélection matériel CPU-first."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

DIAGNOSTIC_CLASSES: tuple[str, ...] = ("glioma", "meningioma", "notumor", "pituitary")
PLANE_CLASSES: tuple[str, ...] = ("axial", "coronal", "sagittal")

CLASS_LABELS_FR: dict[str, str] = {
    "glioma": "Gliome",
    "meningioma": "Méningiome",
    "notumor": "Sain (sans tumeur)",
    "pituitary": "Adénome hypophysaire",
}

PLANE_LABELS_FR: dict[str, str] = {
    "axial": "Axiale",
    "coronal": "Coronale",
    "sagittal": "Sagittale",
    "unknown": "Inconnu (modèle absent)",
}

IMAGE_SIZE: int = 224
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Garde-fous sécurité image (prévention decompression bomb / OOM)
ALLOWED_PIL_FORMATS: frozenset[str] = frozenset({"PNG", "JPEG", "BMP", "TIFF", "WEBP"})
MAX_IMAGE_SIDE: int = 8192
MAX_IMAGE_PIXELS: int = 25_000_000

# Seuils de triage binaire (1 - P(notumor)) — provenances explicitement documentées.
# NOTE : sans fichier de prédictions validation (val_predictions.csv), ces seuils issus du
# rapport antérieur sont signalés comme « non re-validés localement » dans l'API et l'UI.
CALIBRATED_STANDARD_THRESHOLD: float = 0.50
CALIBRATED_RESNET_THRESHOLD: float = 0.3572
CALIBRATED_RESNET_EXACT_THRESHOLD: float = 0.3571646809577942
CALIBRATED_VIT_THRESHOLD: float = 0.6930
THRESHOLDS_PROVENANCE_NOTE: str = (
    "Seuils ResNet50 (0,3572) et ViT-Base (0,6930) repris du rapport académique antérieur "
    "(non re-calibrés localement faute de val_predictions.csv)."
)

# Limites unifiées du rayon tumoral 3D (mètres) — source de vérité partagée prompt/Pydantic/mapper
TUMOR_RADIUS_MIN: float = 0.007
TUMOR_RADIUS_MAX: float = 0.024

DEFAULT_BRISC_DRIVE_URL: str = (
    "https://drive.google.com/drive/folders/1LK_B-HJEigWAZLFP0zpCRSG2JGWFkEvd"
)

ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)


def _parse_int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Variable %s invalide (%r), valeur par défaut %d utilisée.", name, raw, default)
        return default
    return max(minimum, min(maximum, value))


def _parse_cors_origins() -> tuple[str, ...]:
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if not raw:
        return (
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:8000",
            "http://localhost:8000",
        )
    origins = tuple(item.strip() for item in raw.split(",") if item.strip())
    return origins or ("http://127.0.0.1:8000", "http://localhost:8000")


def _parse_default_provider() -> str:
    # Toujours 'local' par défaut sauf choix explicite dans l'UI (confidentialité).
    raw = os.getenv("LLM_PROVIDER", "local").strip().lower()
    if raw in ("groq", "gemini", "local"):
        return raw
    logger.warning("LLM_PROVIDER=%r non reconnu, repli sur 'local'.", raw)
    return "local"


def select_device() -> str:
    """Sélectionne CUDA si disponible, sinon CPU avec threading borné."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    cpu_threads = min(6, os.cpu_count() or 4)
    torch.set_num_threads(cpu_threads)
    try:
        torch.set_num_interop_threads(max(1, min(2, cpu_threads // 2)))
    except RuntimeError:
        logger.debug("Interop threads déjà configurés pour ce processus PyTorch.")
    return "cpu"


@dataclass(frozen=True)
class Settings:
    project_root: Path
    artifacts_dir: Path
    artifacts_manifest_path: Path
    vit_checkpoint: Path
    resnet_checkpoint: Path
    plane_checkpoint: Path
    unet_checkpoint: Path
    brisc_metrics_path: Path
    brain_glb_path: Path
    demo_samples_dir: Path
    demo_manifest_path: Path
    frontend_dist_dir: Path
    llm_provider_default: str
    groq_api_key: str
    groq_model: str
    gemini_api_key: str
    gemini_model: str
    llm_timeout_seconds: float
    brisc_drive_folder_url: str
    max_upload_mb: int
    max_upload_bytes: int
    max_image_side: int
    max_image_pixels: int
    cache_size: int
    cors_origins: tuple[str, ...]
    verify_artifact_sha256: bool


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    artifacts_dir = PROJECT_ROOT / "artifacts"
    demo_samples_dir = artifacts_dir / "demo_samples"
    max_upload_mb = _parse_int_env("MAX_UPLOAD_MB", default=15, minimum=1, maximum=50)
    cache_size = _parse_int_env("CACHE_SIZE", default=10, minimum=2, maximum=64)
    verify_sha_raw = os.getenv("VERIFY_ARTIFACT_SHA256", "1").strip().lower()
    verify_sha = verify_sha_raw not in ("0", "false", "no")

    return Settings(
        project_root=PROJECT_ROOT,
        artifacts_dir=artifacts_dir,
        artifacts_manifest_path=artifacts_dir / "artifacts_manifest.json",
        vit_checkpoint=artifacts_dir / "vit_base_best.pt",
        resnet_checkpoint=artifacts_dir / "resnet50_best.pt",
        plane_checkpoint=artifacts_dir / "plane_resnet50_best.pt",
        unet_checkpoint=artifacts_dir / "tumor_unet_best.pt",
        brisc_metrics_path=artifacts_dir / "brisc_metrics.json",
        brain_glb_path=artifacts_dir / "human_brain.glb",
        demo_samples_dir=demo_samples_dir,
        demo_manifest_path=demo_samples_dir / "manifest.json",
        frontend_dist_dir=PROJECT_ROOT / "frontend" / "dist",
        llm_provider_default=_parse_default_provider(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b",
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        llm_timeout_seconds=12.0,
        brisc_drive_folder_url=os.getenv("BRISC_DRIVE_FOLDER_URL", DEFAULT_BRISC_DRIVE_URL).strip()
        or DEFAULT_BRISC_DRIVE_URL,
        max_upload_mb=max_upload_mb,
        max_upload_bytes=max_upload_mb * 1024 * 1024,
        max_image_side=MAX_IMAGE_SIDE,
        max_image_pixels=MAX_IMAGE_PIXELS,
        cache_size=cache_size,
        cors_origins=_parse_cors_origins(),
        verify_artifact_sha256=verify_sha,
    )
