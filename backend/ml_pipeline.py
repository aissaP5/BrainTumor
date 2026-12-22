"""Pipeline ML hors ligne : chargement weights_only=True, sécurité image, cascade 3 niveaux et LRU."""

from __future__ import annotations

import io
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.anatomy_mapper import build_anatomical_hints
from backend.artifact_manifest import (
    ArtifactSpec,
    load_artifact_manifest,
    verify_artifact_file,
)
from backend.config import (
    ALLOWED_PIL_FORMATS,
    DIAGNOSTIC_CLASSES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    PLANE_CLASSES,
    Settings,
    select_device,
)
from backend.explainability import (
    EXPLAIN_LOCK,
    compute_resnet_gradcam_unlocked,
    compute_vit_attention_rollout_unlocked,
    compute_vit_token_gradcam_unlocked,
    encode_heatmap_rgba_b64,
    encode_mask_rgba_b64,
    encode_rgb_png_b64,
)
from backend.schemas import (
    DiagnosticClass,
    ExplainResponse,
    LocalizationSource,
    LocalizationTrigger,
    ModelPred,
    ModelsLoaded,
    PlaneClass,
    SpatialJSON,
)

logger = logging.getLogger(__name__)

# Plafond global Pillow contre les bombes de décompression
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


@dataclass
class LetterboxMeta:
    crop_h: int
    crop_w: int
    new_h: int
    new_w: int
    pad_x: int
    pad_y: int
    scale: float
    aspect_ratio_hw: float


@dataclass
class CachedInference:
    cache_key: str
    filename: str
    source: str
    sample_id: str | None
    ground_truth: DiagnosticClass | None
    diag_tensor_cpu: torch.Tensor
    cropped_image_b64: str
    unet_mask_b64: str | None
    vit_pred_idx: int
    resnet_pred_idx: int
    spatial_json: SpatialJSON
    explanations: dict[int, ExplainResponse] = field(default_factory=dict)


def _extract_state_dict(raw_checkpoint: Any) -> dict[str, torch.Tensor]:
    """Valide strictement un state_dict issu de torch.load(weights_only=True)."""
    candidate: Any = raw_checkpoint
    if isinstance(raw_checkpoint, dict):
        if "state_dict" in raw_checkpoint and isinstance(raw_checkpoint["state_dict"], dict):
            candidate = raw_checkpoint["state_dict"]
        elif "model_state_dict" in raw_checkpoint and isinstance(raw_checkpoint["model_state_dict"], dict):
            candidate = raw_checkpoint["model_state_dict"]

    if not isinstance(candidate, dict) or not candidate:
        raise ValueError("Format de checkpoint PyTorch non reconnu (state_dict attendu).")

    cleaned: dict[str, torch.Tensor] = {}
    for key, value in candidate.items():
        if not isinstance(key, str):
            raise ValueError("Clé de state_dict invalide (chaîne attendue).")
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Entrée state_dict non tensorielle rejetée : {key}")
        new_key = key[7:] if key.startswith("module.") else key
        cleaned[new_key] = value
    return cleaned


def load_checkpoint_strict(
    model: nn.Module,
    ckpt_path: Path,
    device: str,
    spec: ArtifactSpec | None = None,
    *,
    verify_sha256: bool = True,
) -> nn.Module:
    """Charge un checkpoint local de façon sécurisée (weights_only=True, map_location='cpu', strict=True)."""
    ok, reason = verify_artifact_file(ckpt_path, spec=spec, check_sha256=verify_sha256)
    if not ok:
        if not ckpt_path.is_file():
            raise FileNotFoundError(reason)
        raise ValueError(reason)

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    state_dict = _extract_state_dict(raw)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def decode_image_bytes(
    raw_bytes: bytes,
    max_upload_bytes: int,
    max_side: int = MAX_IMAGE_SIDE,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> np.ndarray:
    """Décode de façon sécurisée (en-tête, format réel, dimensions, 16-bit, EXIF) en RGB uint8."""
    if not raw_bytes:
        raise ValueError("Fichier image vide.")
    if len(raw_bytes) > max_upload_bytes:
        max_mb = max_upload_bytes / (1024 * 1024)
        raise ValueError(f"Fichier trop volumineux (limite : {max_mb:.0f} Mo).")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                raise ValueError(
                    f"Format d'image non supporté ({fmt or 'inconnu'}). "
                    f"Autorisés : {', '.join(sorted(ALLOWED_PIL_FORMATS))}."
                )

            w, h = img.size
            if w < 8 or h < 8:
                raise ValueError("Dimensions d'image insuffisantes (minimum 8×8 pixels).")
            if w > max_side or h > max_side or (w * h) > max_pixels:
                raise ValueError(
                    f"Dimensions d'image excessives ({w}×{h}). "
                    f"Limite : {max_side}px par côté et {max_pixels // 1_000_000} Mpx."
                )

            img.load()
            img = ImageOps.exif_transpose(img)
            mode = img.mode

            if mode in ("I;16", "I;16L", "I;16B", "I;16N", "I", "F"):
                arr = np.array(img, dtype=np.float32)
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                vmin = float(arr.min())
                vmax = float(arr.max())
                if vmax - vmin > 1e-6:
                    norm = (arr - vmin) / (vmax - vmin) * 255.0
                else:
                    norm = np.zeros_like(arr)
                gray_u8 = np.clip(norm, 0, 255).astype(np.uint8)
                rgb_img = Image.fromarray(gray_u8, mode="L").convert("RGB")
            elif mode in ("RGBA", "LA"):
                base = Image.new("RGB", img.size, (0, 0, 0))
                alpha = img.split()[-1]
                base.paste(img.convert("RGB"), mask=alpha)
                rgb_img = base
            elif mode == "P":
                rgba = img.convert("RGBA")
                base = Image.new("RGB", rgba.size, (0, 0, 0))
                base.paste(rgba.convert("RGB"), mask=rgba.split()[-1])
                rgb_img = base
            else:
                rgb_img = img.convert("RGB")

            rgb_arr = np.array(rgb_img, dtype=np.uint8)
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Fichier image invalide ou corrompu : {exc}") from exc

    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3 or rgb_arr.shape[0] < 8 or rgb_arr.shape[1] < 8:
        raise ValueError("Dimensions d'image invalides (minimum 8×8 pixels).")
    return rgb_arr


def crop_black_borders(img_rgb: np.ndarray, threshold: int = 12, margin: int = 4) -> np.ndarray:
    """Recadre les bordures noires inutiles (seuil=12, marge=4, gardes anti-boîte vide/minuscule)."""
    gray = img_rgb.mean(axis=2)
    fg = gray > float(threshold)
    if float(fg.mean()) < 0.02:
        return img_rgb

    ys, xs = np.where(fg)
    h_img, w_img = img_rgb.shape[:2]
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(h_img, int(ys.max()) + 1 + margin)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(w_img, int(xs.max()) + 1 + margin)

    if (y1 - y0) < 32 or (x1 - x0) < 32:
        return img_rgb
    return img_rgb[y0:y1, x0:x1].copy()


def letterbox_rgb(img_rgb: np.ndarray, size: int = IMAGE_SIZE) -> tuple[np.ndarray, LetterboxMeta]:
    """Redimensionne avec conservation stricte du ratio H/W sur canevas noir carré."""
    h, w = img_rgb.shape[:2]
    scale = min(size / float(h), size / float(w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    try:
        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=interp)
    except cv2.error as exc:
        raise ValueError(f"Échec du redimensionnement OpenCV : {exc}") from exc

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    meta = LetterboxMeta(
        crop_h=int(h),
        crop_w=int(w),
        new_h=int(new_h),
        new_w=int(new_w),
        pad_x=int(pad_x),
        pad_y=int(pad_y),
        scale=float(scale),
        aspect_ratio_hw=float(h) / float(max(1, w)),
    )
    return canvas, meta


def rgb_to_imagenet_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    """Convertit un tableau RGB uint8 (H, W, 3) en tenseur (1, 3, H, W) normalisé ImageNet."""
    arr = img_rgb.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    norm = (arr - mean) / std
    return torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).contiguous()


def extract_largest_component(
    binary_mask: np.ndarray,
    min_area_pct: float = 0.15,
) -> tuple[np.ndarray, float, list[float], list[float]] | None:
    """Extrait la plus grande composante 8-connexe et ses métriques normalisées."""
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    h, w = mask_u8.shape
    total_px = max(1, h * w)
    if int(mask_u8.sum()) == 0:
        return None

    try:
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    except cv2.error as exc:
        logger.warning("connectedComponentsWithStats a échoué : %s", exc)
        return None

    if num_labels <= 1:
        return None

    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = int(np.argmax(areas)) + 1
    best_area = int(stats[best_idx, cv2.CC_STAT_AREA])
    area_pct = 100.0 * float(best_area) / float(total_px)
    if area_pct < min_area_pct:
        return None

    comp_mask = (labels == best_idx).astype(np.uint8)
    cx_px = float(centroids[best_idx][0])
    cy_px = float(centroids[best_idx][1])
    x0 = float(stats[best_idx, cv2.CC_STAT_LEFT])
    y0 = float(stats[best_idx, cv2.CC_STAT_TOP])
    bw = float(stats[best_idx, cv2.CC_STAT_WIDTH])
    bh = float(stats[best_idx, cv2.CC_STAT_HEIGHT])

    centroid_norm = [
        round(max(0.0, min(1.0, cx_px / float(max(1, w)))), 4),
        round(max(0.0, min(1.0, cy_px / float(max(1, h)))), 4),
    ]
    bbox_norm = [
        round(max(0.0, min(1.0, x0 / float(max(1, w)))), 4),
        round(max(0.0, min(1.0, y0 / float(max(1, h)))), 4),
        round(max(0.0, min(1.0, (x0 + bw) / float(max(1, w)))), 4),
        round(max(0.0, min(1.0, (y0 + bh) / float(max(1, h)))), 4),
    ]
    return comp_mask, round(area_pct, 3), centroid_norm, bbox_norm


def _probs_to_model_pred(probs: np.ndarray, latency_ms: float) -> ModelPred:
    pred_idx = int(np.argmax(probs))
    pred_class: DiagnosticClass = DIAGNOSTIC_CLASSES[pred_idx]  # type: ignore[assignment]
    prob_map: dict[DiagnosticClass, float] = {
        DIAGNOSTIC_CLASSES[i]: round(float(probs[i]), 6)  # type: ignore[misc]
        for i in range(len(DIAGNOSTIC_CLASSES))
    }
    p_notumor = float(probs[DIAGNOSTIC_CLASSES.index("notumor")])
    p_tumor = max(0.0, min(1.0, 1.0 - p_notumor))
    return ModelPred(
        predicted_class=pred_class,
        predicted_index=pred_idx,
        confidence=round(float(probs[pred_idx]), 6),
        probabilities=prob_map,
        p_tumor=round(p_tumor, 6),
        latency_ms=round(max(0.0, latency_ms), 2),
    )


class MLPipeline:
    """Gestionnaire des 4 modèles PyTorch locaux et du cache LRU thread-safe."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device: str = select_device()
        self.artifact_specs = load_artifact_manifest(settings.artifacts_manifest_path)
        self.vit_model: nn.Module | None = None
        self.resnet_model: nn.Module | None = None
        self.plane_model: nn.Module | None = None
        self.unet_model: nn.Module | None = None
        self.brisc_metrics: dict[str, Any] | None = None
        self.missing_artifacts: list[str] = []

        self._cache: OrderedDict[str, CachedInference] = OrderedDict()
        self._cache_lock = threading.Lock()

        self._load_all_models()
        self._load_brisc_metrics()

    def _load_all_models(self) -> None:
        logger.info("Initialisation du pipeline PyTorch sécurisé (weights_only=True) sur '%s'.", self.device)
        verify_sha = self.settings.verify_artifact_sha256

        try:
            vit = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=4, drop_rate=0.1)
            self.vit_model = load_checkpoint_strict(
                vit,
                self.settings.vit_checkpoint,
                self.device,
                spec=self.artifact_specs.get("vit_base_best.pt"),
                verify_sha256=verify_sha,
            )
            logger.info("ViT-Base chargé (weights_only=True, SHA-256 vérifié=%s) : %s", verify_sha, self.settings.vit_checkpoint.name)
        except Exception as exc:
            logger.warning("ViT-Base indisponible (%s) : %s", self.settings.vit_checkpoint.name, exc)
            self.vit_model = None
            self.missing_artifacts.append("vit_base_best.pt")

        try:
            resnet = timm.create_model("resnet50", pretrained=False, num_classes=4, drop_rate=0.2)
            self.resnet_model = load_checkpoint_strict(
                resnet,
                self.settings.resnet_checkpoint,
                self.device,
                spec=self.artifact_specs.get("resnet50_best.pt"),
                verify_sha256=verify_sha,
            )
            logger.info("ResNet50 chargé (weights_only=True, SHA-256 vérifié=%s) : %s", verify_sha, self.settings.resnet_checkpoint.name)
        except Exception as exc:
            logger.warning("ResNet50 indisponible (%s) : %s", self.settings.resnet_checkpoint.name, exc)
            self.resnet_model = None
            self.missing_artifacts.append("resnet50_best.pt")

        try:
            plane = timm.create_model("resnet50", pretrained=False, num_classes=3, drop_rate=0.2)
            self.plane_model = load_checkpoint_strict(
                plane,
                self.settings.plane_checkpoint,
                self.device,
                spec=self.artifact_specs.get("plane_resnet50_best.pt"),
                verify_sha256=verify_sha,
            )
            logger.info("BRISC plane_resnet50 chargé : %s", self.settings.plane_checkpoint.name)
        except Exception as exc:
            logger.warning("BRISC plane_resnet50 indisponible (%s) : %s", self.settings.plane_checkpoint.name, exc)
            self.plane_model = None
            self.missing_artifacts.append("plane_resnet50_best.pt")

        try:
            unet = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
            self.unet_model = load_checkpoint_strict(
                unet,
                self.settings.unet_checkpoint,
                self.device,
                spec=self.artifact_specs.get("tumor_unet_best.pt"),
                verify_sha256=verify_sha,
            )
            logger.info("BRISC tumor_unet chargé : %s", self.settings.unet_checkpoint.name)
        except Exception as exc:
            logger.warning("BRISC tumor_unet indisponible (%s) : %s", self.settings.unet_checkpoint.name, exc)
            self.unet_model = None
            self.missing_artifacts.append("tumor_unet_best.pt")

    def _load_brisc_metrics(self) -> None:
        path = self.settings.brisc_metrics_path
        if not path.is_file():
            self.brisc_metrics = None
            self.missing_artifacts.append("brisc_metrics.json")
            return
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
            self.brisc_metrics = parsed if isinstance(parsed, dict) else None
        except Exception as exc:
            logger.warning("Lecture brisc_metrics.json échouée : %s", exc)
            self.brisc_metrics = None

    def models_loaded_status(self) -> ModelsLoaded:
        return ModelsLoaded(
            vit_base=self.vit_model is not None,
            resnet50=self.resnet_model is not None,
            plane_resnet50=self.plane_model is not None,
            tumor_unet=self.unet_model is not None,
        )

    def _store_cache(self, entry: CachedInference) -> None:
        with self._cache_lock:
            self._cache[entry.cache_key] = entry
            self._cache.move_to_end(entry.cache_key)
            while len(self._cache) > self.settings.cache_size:
                self._cache.popitem(last=False)

    def get_cached(self, cache_key: str) -> CachedInference | None:
        with self._cache_lock:
            entry = self._cache.get(cache_key)
            if entry is not None:
                self._cache.move_to_end(cache_key)
            return entry

    def run_prediction(
        self,
        raw_bytes: bytes,
        filename: str,
        source: str,
        sample_id: str | None = None,
        ground_truth: DiagnosticClass | None = None,
    ) -> dict[str, Any]:
        """Exécute le prétraitement, les 4 modèles (si présents) et la cascade de localisation cohérente."""
        if self.vit_model is None or self.resnet_model is None:
            missing = []
            if self.vit_model is None:
                missing.append("vit_base_best.pt")
            if self.resnet_model is None:
                missing.append("resnet50_best.pt")
            raise RuntimeError(
                f"Modèles de diagnostic absents ou invalides dans artifacts/ : {', '.join(missing)}. "
                "Placez les checkpoints valides vérifiés dans artifacts/."
            )

        rgb = decode_image_bytes(
            raw_bytes,
            self.settings.max_upload_bytes,
            max_side=self.settings.max_image_side,
            max_pixels=self.settings.max_image_pixels,
        )
        cropped = crop_black_borders(rgb, threshold=12, margin=4)

        try:
            diag_rgb = cv2.resize(cropped, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        except cv2.error as exc:
            raise ValueError(f"Échec du redimensionnement diagnostique : {exc}") from exc

        diag_tensor_cpu = rgb_to_imagenet_tensor(diag_rgb)
        cropped_image_b64 = encode_rgb_png_b64(diag_rgb)

        lb_rgb, lb_meta = letterbox_rgb(cropped, size=IMAGE_SIZE)
        lb_tensor_cpu = rgb_to_imagenet_tensor(lb_rgb)

        with EXPLAIN_LOCK:
            diag_dev = diag_tensor_cpu.to(self.device)
            lb_dev = lb_tensor_cpu.to(self.device)

            with torch.no_grad():
                t0 = time.perf_counter()
                vit_logits = self.vit_model(diag_dev)
                vit_probs = torch.softmax(vit_logits.float(), dim=1)[0].cpu().numpy()
                vit_latency_ms = (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                resnet_logits = self.resnet_model(diag_dev)
                resnet_probs = torch.softmax(resnet_logits.float(), dim=1)[0].cpu().numpy()
                resnet_latency_ms = (time.perf_counter() - t1) * 1000.0

                plane_available = self.plane_model is not None
                plane_probs: np.ndarray | None = None
                if self.plane_model is not None:
                    plane_logits = self.plane_model(lb_dev)
                    plane_probs = torch.softmax(plane_logits.float(), dim=1)[0].cpu().numpy()

                unpadded_prob: np.ndarray | None = None
                if self.unet_model is not None:
                    unet_logits = self.unet_model(lb_dev)
                    prob_lb = torch.sigmoid(unet_logits.float())[0, 0].cpu().numpy()
                    unpadded_prob = prob_lb[
                        lb_meta.pad_y : lb_meta.pad_y + lb_meta.new_h,
                        lb_meta.pad_x : lb_meta.pad_x + lb_meta.new_w,
                    ]

            vit_pred = _probs_to_model_pred(vit_probs, vit_latency_ms)
            resnet_pred = _probs_to_model_pred(resnet_probs, resnet_latency_ms)

            # Ne JAMAIS inventer un plan axial à 100% si plane_resnet50 est absent !
            if plane_available and plane_probs is not None:
                plane_idx = int(np.argmax(plane_probs))
                plane_name: PlaneClass = PLANE_CLASSES[plane_idx]  # type: ignore[assignment]
                plane_conf = float(plane_probs[plane_idx])
                p_vertical: float | None = float(
                    plane_probs[PLANE_CLASSES.index("coronal")]
                    + plane_probs[PLANE_CLASSES.index("sagittal")]
                )
                aspect_orientation: Literal["horizontal", "vertical", "unknown"] = (
                    "vertical" if p_vertical >= 0.5 else "horizontal"
                )
            else:
                plane_name = "unknown"
                plane_conf = 0.0
                p_vertical = None
                aspect_orientation = "unknown"

            # Déclenchement localisation tenant compte des DEUX modèles
            vit_tumor = vit_pred.predicted_class != "notumor"
            resnet_tumor = resnet_pred.predicted_class != "notumor"
            if vit_tumor and resnet_tumor:
                loc_trigger: LocalizationTrigger = "both_tumor"
            elif vit_tumor:
                loc_trigger = "vit_only"
            elif resnet_tumor:
                loc_trigger = "resnet_only"
            else:
                loc_trigger = "none"

            tumor_detected = False
            loc_source: LocalizationSource = "none"
            loc_reliable = False
            fallback_model_source: Literal["resnet50"] | None = None
            fallback_target_class: DiagnosticClass | None = None
            centroid_norm: list[float] | None = None
            bbox_norm: list[float] | None = None
            area_pct = 0.0
            unet_mask_b64: str | None = None

            if loc_trigger != "none":
                accepted: tuple[np.ndarray, float, list[float], list[float]] | None = None

                # Niveau 1 : U-Net @ 0.50
                if unpadded_prob is not None:
                    accepted = extract_largest_component(unpadded_prob >= 0.50, min_area_pct=0.15)
                    if accepted is not None:
                        loc_source = "unet_0.50"
                        loc_reliable = True

                # Niveau 2 : U-Net @ 0.20
                if accepted is None and unpadded_prob is not None:
                    accepted = extract_largest_component(unpadded_prob >= 0.20, min_area_pct=0.15)
                    if accepted is not None:
                        loc_source = "unet_0.20"
                        loc_reliable = True

                # Niveau 3 : Repli Grad-CAM ResNet50 UNIQUEMENT pour la propre classe tumorale de ResNet50
                # (jamais pour la classe prédite par ViT si ResNet50 ne la prédit pas !)
                if accepted is None and resnet_tumor and self.resnet_model is not None:
                    try:
                        cam_224 = compute_resnet_gradcam_unlocked(
                            self.resnet_model,
                            diag_tensor_cpu,
                            resnet_pred.predicted_index,
                            self.device,
                        )
                        cam_crop = cv2.resize(
                            cam_224,
                            (lb_meta.new_w, lb_meta.new_h),
                            interpolation=cv2.INTER_LINEAR,
                        )
                        accepted = extract_largest_component(cam_crop > 0.65, min_area_pct=0.05)
                        if accepted is not None:
                            loc_source = "resnet_gradcam_fallback"
                            loc_reliable = False
                            fallback_model_source = "resnet50"
                            fallback_target_class = resnet_pred.predicted_class
                    except Exception as exc:
                        logger.warning("Repli Grad-CAM ResNet50 échoué : %s", exc)

                if accepted is not None:
                    comp_mask_crop, area_pct, centroid_norm, bbox_norm = accepted
                    tumor_detected = True
                    mask_224 = cv2.resize(
                        comp_mask_crop.astype(np.uint8),
                        (IMAGE_SIZE, IMAGE_SIZE),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    unet_mask_b64 = encode_mask_rgba_b64(
                        mask_224,
                        is_fallback=(loc_source == "resnet_gradcam_fallback"),
                    )

        agreement = vit_pred.predicted_class == resnet_pred.predicted_class
        review_reasons: list[str] = []
        if not agreement:
            review_reasons.append("Désaccord entre ViT-Base et ResNet50")
        if vit_pred.confidence < 0.85 or resnet_pred.confidence < 0.85:
            review_reasons.append("Confiance softmax < 85 % sur au moins un modèle")
        if not plane_available:
            review_reasons.append("Plan de coupe inconnu (plane_resnet50 absent)")
        if loc_source == "resnet_gradcam_fallback":
            review_reasons.append("Localisation approximative par Grad-CAM (≠ segmentation U-Net)")
        elif loc_trigger != "none" and not tumor_detected:
            review_reasons.append("Aucune localisation spatiale fiable extraite")

        needs_review = bool(review_reasons)
        hints = build_anatomical_hints(plane_name, centroid_norm)

        spatial_json = SpatialJSON(
            tumor_class=vit_pred.predicted_class,
            vit_confidence=round(vit_pred.confidence, 4),
            resnet_class=resnet_pred.predicted_class,
            resnet_confidence=round(resnet_pred.confidence, 4),
            models_agree=agreement,
            plane=plane_name,
            plane_available=plane_available,
            plane_confidence=round(plane_conf, 4),
            aspect_orientation=aspect_orientation,
            p_vertical=round(max(0.0, min(1.0, p_vertical)), 4) if p_vertical is not None else None,
            crop_aspect_ratio_hw=round(lb_meta.aspect_ratio_hw, 4),
            tumor_detected_in_mask=tumor_detected,
            localization_trigger=loc_trigger,
            localization_reliable=loc_reliable,
            fallback_model_source=fallback_model_source,
            fallback_target_class=fallback_target_class,
            centroid_xy_norm=centroid_norm,
            bbox_xyxy_norm=bbox_norm,
            mask_area_pct_of_crop=round(area_pct, 3),
            localization_source=loc_source,
            anatomical_hints=hints,
        )

        cache_key = uuid.uuid4().hex[:16]
        entry = CachedInference(
            cache_key=cache_key,
            filename=filename,
            source=source,
            sample_id=sample_id,
            ground_truth=ground_truth,
            diag_tensor_cpu=diag_tensor_cpu,
            cropped_image_b64=cropped_image_b64,
            unet_mask_b64=unet_mask_b64,
            vit_pred_idx=vit_pred.predicted_index,
            resnet_pred_idx=resnet_pred.predicted_index,
            spatial_json=spatial_json,
        )
        self._store_cache(entry)

        return {
            "cache_key": cache_key,
            "filename": filename,
            "source": source,
            "sample_id": sample_id,
            "ground_truth": ground_truth,
            "cropped_image_b64": cropped_image_b64,
            "unet_mask_b64": unet_mask_b64,
            "agreement": agreement,
            "needs_review": needs_review,
            "review_reasons": review_reasons,
            "vit": vit_pred,
            "resnet": resnet_pred,
            "spatial_json": spatial_json,
        }

    def run_explain(self, cache_key: str, target_class: int | None = None) -> ExplainResponse:
        """Génère Grad-CAM ResNet50, Token Grad-CAM ViT et Attention Rollout avec traçabilité de classe."""
        entry = self.get_cached(cache_key)
        if entry is None:
            raise KeyError("Entrée expirée ou introuvable dans le cache. Relancez une analyse.")

        cls_idx = entry.vit_pred_idx if target_class is None else int(target_class)
        if cls_idx < 0 or cls_idx >= len(DIAGNOSTIC_CLASSES):
            raise ValueError("Indice de classe cible invalide (0..3 attendu).")

        with self._cache_lock:
            existing = entry.explanations.get(cls_idx)
        if existing is not None:
            return existing

        warnings: list[str] = []
        matches_vit = cls_idx == entry.vit_pred_idx
        matches_resnet = cls_idx == entry.resnet_pred_idx
        cls_name: DiagnosticClass = DIAGNOSTIC_CLASSES[cls_idx]  # type: ignore[assignment]
        vit_cls_name: DiagnosticClass = DIAGNOSTIC_CLASSES[entry.vit_pred_idx]  # type: ignore[assignment]
        resnet_cls_name: DiagnosticClass = DIAGNOSTIC_CLASSES[entry.resnet_pred_idx]  # type: ignore[assignment]

        if not matches_vit:
            warnings.append(
                f"La classe expliquée ({cls_name}) diffère de la prédiction ViT-Base ({vit_cls_name})."
            )
        if not matches_resnet:
            warnings.append(
                f"La classe expliquée ({cls_name}) diffère de la prédiction ResNet50 ({resnet_cls_name})."
            )

        resnet_b64: str | None = None
        vit_b64: str | None = None
        rollout_b64: str | None = None

        with EXPLAIN_LOCK:
            if self.resnet_model is not None:
                try:
                    rcam = compute_resnet_gradcam_unlocked(
                        self.resnet_model,
                        entry.diag_tensor_cpu,
                        cls_idx,
                        self.device,
                    )
                    resnet_b64 = encode_heatmap_rgba_b64(rcam, cmap_name="inferno")
                except Exception as exc:
                    logger.warning("Grad-CAM ResNet50 échoué : %s", exc)
                    warnings.append("Grad-CAM ResNet50 indisponible pour cette coupe.")
            else:
                warnings.append("Modèle ResNet50 non chargé.")

            if self.vit_model is not None:
                try:
                    vcam = compute_vit_token_gradcam_unlocked(
                        self.vit_model,
                        entry.diag_tensor_cpu,
                        cls_idx,
                        self.device,
                    )
                    vit_b64 = encode_heatmap_rgba_b64(vcam, cmap_name="inferno")
                except Exception as exc:
                    logger.warning("Token Grad-CAM ViT échoué : %s", exc)
                    warnings.append("Token Grad-CAM ViT-Base indisponible pour cette coupe.")

                try:
                    rollout = compute_vit_attention_rollout_unlocked(
                        self.vit_model,
                        entry.diag_tensor_cpu,
                        self.device,
                    )
                    rollout_b64 = encode_heatmap_rgba_b64(rollout, cmap_name="turbo")
                except Exception as exc:
                    logger.warning("Attention Rollout ViT échoué : %s", exc)
                    warnings.append("Attention Rollout ViT-Base indisponible pour cette coupe.")
            else:
                warnings.append("Modèle ViT-Base non chargé.")

        response = ExplainResponse(
            target_class_index=cls_idx,
            target_class_name=cls_name,
            vit_predicted_class=vit_cls_name,
            resnet_predicted_class=resnet_cls_name,
            target_matches_vit=matches_vit,
            target_matches_resnet=matches_resnet,
            resnet_gradcam_b64=resnet_b64,
            vit_gradcam_b64=vit_b64,
            vit_attention_rollout_b64=rollout_b64,
            rollout_is_class_agnostic=True,
            warnings=warnings,
        )
        with self._cache_lock:
            entry.explanations[cls_idx] = response
        return response
