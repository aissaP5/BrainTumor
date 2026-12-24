"""Pipeline ML sécurisé pour la suite unifiée BRISC 2025 (ViT-Base principal + ajouts)."""

from __future__ import annotations

import collections
import io
import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.anatomy_mapper import build_anatomical_hints
from backend.artifact_manifest import ArtifactSpec, load_artifact_manifest, verify_artifact_file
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
                norm = (arr - vmin) / (vmax - vmin) * 255.0 if vmax - vmin > 1e-6 else np.zeros_like(arr)
                gray_u8 = np.clip(norm, 0, 255).astype(np.uint8)
                rgb_img = Image.fromarray(gray_u8).convert("RGB")
            elif mode in ("RGBA", "LA"):
                base = Image.new("RGB", img.size, (0, 0, 0))
                base.paste(img.convert("RGB"), mask=img.split()[-1])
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
    """Recadre les bordures noires inutiles (utilisé pour la branche BRISC orientation/segmentation)."""
    gray = img_rgb.mean(axis=2)
    fg = gray > float(threshold)
    if float(fg.mean()) < 0.02:
        return img_rgb

    ys, xs = np.where(fg)
    h_img, w_img = img_rgb.shape[:2]
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(h_img, int(ys.max()) + margin + 1)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(w_img, int(xs.max()) + margin + 1)
    if (y1 - y0) < 16 or (x1 - x0) < 16:
        return img_rgb
    return img_rgb[y0:y1, x0:x1]


def letterbox_rgb(img_rgb: np.ndarray, size: int = IMAGE_SIZE) -> tuple[np.ndarray, LetterboxMeta]:
    """Redimensionne en préservant le ratio d'aspect avec padding noir centré."""
    h, w = img_rgb.shape[:2]
    scale = min(float(size) / float(w), float(size) / float(h))
    new_w = max(1, min(size, int(round(w * scale))))
    new_h = max(1, min(size, int(round(h * scale))))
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
        crop_h=h,
        crop_w=w,
        new_h=new_h,
        new_w=new_w,
        pad_x=pad_x,
        pad_y=pad_y,
        scale=scale,
        aspect_ratio_hw=float(h) / max(1.0, float(w)),
    )
    return canvas, meta


def rgb_to_imagenet_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    """Convertit RGB uint8 (H,W,3) en tenseur float32 normalisé ImageNet (1,3,H,W)."""
    arr = img_rgb.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    norm = (arr - mean) / std
    return torch.from_numpy(np.transpose(norm, (2, 0, 1)).copy()).unsqueeze(0)


def extract_largest_component(
    binary_mask: np.ndarray,
    min_area_pct: float = 0.15,
) -> tuple[np.ndarray, float, list[float], list[float]] | None:
    """Extrait la plus grande composante connexe si son aire dépasse min_area_pct."""
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    total_px = float(mask_u8.size)
    if total_px <= 0.0 or int(mask_u8.sum()) == 0:
        return None

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return None

    best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    best_area = float(stats[best_idx, cv2.CC_STAT_AREA])
    area_pct = (best_area / total_px) * 100.0
    if area_pct < min_area_pct:
        return None

    x0 = int(stats[best_idx, cv2.CC_STAT_LEFT])
    y0 = int(stats[best_idx, cv2.CC_STAT_TOP])
    bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
    cx, cy = centroids[best_idx]

    h, w = mask_u8.shape
    comp_mask = labels == best_idx
    centroid_norm = [round(float(cx) / w, 4), round(float(cy) / h, 4)]
    bbox_norm = [
        round(float(x0) / w, 4),
        round(float(y0) / h, 4),
        round(float(min(w, x0 + bw)) / w, 4),
        round(float(min(h, y0 + bh)) / h, 4),
    ]
    return comp_mask, area_pct, centroid_norm, bbox_norm


def _probs_to_model_pred(probs: np.ndarray, latency_ms: float) -> ModelPred:
    probs_f = np.clip(probs.astype(np.float64), 0.0, 1.0)
    pred_idx = int(np.argmax(probs_f))
    pred_cls: DiagnosticClass = DIAGNOSTIC_CLASSES[pred_idx]  # type: ignore[assignment]
    prob_map: dict[DiagnosticClass, float] = {
        cls_name: round(float(probs_f[idx]), 6)  # type: ignore[index]
        for idx, cls_name in enumerate(DIAGNOSTIC_CLASSES)
    }
    notumor_idx = DIAGNOSTIC_CLASSES.index("notumor")
    p_tumor = float(np.clip(1.0 - probs_f[notumor_idx], 0.0, 1.0))
    return ModelPred(
        predicted_class=pred_cls,
        predicted_index=pred_idx,
        confidence=round(float(probs_f[pred_idx]), 6),
        probabilities=prob_map,
        p_tumor=round(p_tumor, 6),
        latency_ms=round(max(0.0, latency_ms), 2),
    )


class MLPipeline:
    """Orchestre le chargement sécurisé et l'inférence de la suite unifiée BRISC 2025."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = select_device()
        self.vit_model: nn.Module | None = None
        self.plane_model: nn.Module | None = None
        self.unet_model: nn.Module | None = None
        self.brisc_metrics: dict[str, Any] | None = None
        self.missing_artifacts: list[str] = []
        self._manifest_specs = load_artifact_manifest(settings.artifacts_manifest_path)

        self._cache: collections.OrderedDict[str, CachedInference] = collections.OrderedDict()
        self._cache_lock = threading.Lock()

        self._load_all_models()
        self._load_brisc_metrics()

    def _load_all_models(self) -> None:
        import segmentation_models_pytorch as smp
        import timm

        verify_sha = self.settings.verify_artifact_sha256
        logger.info("Initialisation du pipeline BRISC unifié (weights_only=True) sur '%s'.", self.device)

        # 1. Modèle principal requis : tumor_vit_base_best.pt (4 classes BRISC)
        try:
            vit = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=4)
            self.vit_model = load_checkpoint_strict(
                vit,
                self.settings.vit_checkpoint,
                self.device,
                spec=self._manifest_specs.get(self.settings.vit_checkpoint.name),
                verify_sha256=verify_sha,
            )
            logger.info(
                "ViT-Base principal chargé (weights_only=True, SHA-256=%s) : %s",
                verify_sha,
                self.settings.vit_checkpoint.name,
            )
        except Exception as exc:
            self.vit_model = None
            self.missing_artifacts.append(self.settings.vit_checkpoint.name)
            logger.error("Échec chargement ViT-Base (%s) : %s", self.settings.vit_checkpoint.name, exc)

        # 2. Ajout optionnel orientation : plane_resnet50_best.pt
        try:
            plane = timm.create_model("resnet50", pretrained=False, num_classes=3)
            self.plane_model = load_checkpoint_strict(
                plane,
                self.settings.plane_checkpoint,
                self.device,
                spec=self._manifest_specs.get(self.settings.plane_checkpoint.name),
                verify_sha256=verify_sha,
            )
            logger.info("Ajout orientation chargé : %s", self.settings.plane_checkpoint.name)
        except Exception as exc:
            self.plane_model = None
            self.missing_artifacts.append(self.settings.plane_checkpoint.name)
            logger.warning("Ajout orientation indisponible (%s) : %s", self.settings.plane_checkpoint.name, exc)

        # 3. Ajout optionnel segmentation : tumor_unet_best.pt
        try:
            unet = smp.Unet(
                encoder_name="resnet34",
                encoder_weights=None,
                in_channels=3,
                classes=1,
            )
            self.unet_model = load_checkpoint_strict(
                unet,
                self.settings.unet_checkpoint,
                self.device,
                spec=self._manifest_specs.get(self.settings.unet_checkpoint.name),
                verify_sha256=verify_sha,
            )
            logger.info("Ajout segmentation U-Net chargé : %s", self.settings.unet_checkpoint.name)
        except Exception as exc:
            self.unet_model = None
            self.missing_artifacts.append(self.settings.unet_checkpoint.name)
            logger.warning("Ajout segmentation U-Net indisponible (%s) : %s", self.settings.unet_checkpoint.name, exc)

    def _load_brisc_metrics(self) -> None:
        path = self.settings.brisc_metrics_path
        if not path.is_file():
            self.brisc_metrics = None
            self.missing_artifacts.append(path.name)
            return
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
            self.brisc_metrics = parsed if isinstance(parsed, dict) else None
        except Exception as exc:
            logger.warning("Lecture %s échouée : %s", path.name, exc)
            self.brisc_metrics = None

    def models_loaded_status(self) -> ModelsLoaded:
        return ModelsLoaded(
            tumor_vit_base=self.vit_model is not None,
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
        """Classification principale ViT-Base (direct_raw 224×224) + ajouts orientation/segmentation."""
        if self.vit_model is None:
            raise RuntimeError(
                f"Modèle principal absent ou invalide dans artifacts/ : {self.settings.vit_checkpoint.name}. "
                "Placez le checkpoint vérifié dans artifacts/."
            )

        rgb = decode_image_bytes(
            raw_bytes,
            self.settings.max_upload_bytes,
            max_side=self.settings.max_image_side,
            max_pixels=self.settings.max_image_pixels,
        )

        # Branche principale ViT-Base (parité vérifiée : 40/40 en direct_raw 224×224 sur BRISC test)
        try:
            diag_rgb = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        except cv2.error as exc:
            raise ValueError(f"Échec du redimensionnement diagnostique : {exc}") from exc

        diag_tensor_cpu = rgb_to_imagenet_tensor(diag_rgb)
        cropped_image_b64 = encode_rgb_png_b64(diag_rgb)

        # Branche ajout orientation/segmentation BRISC (letterbox préservant le ratio)
        cropped = crop_black_borders(rgb, threshold=12, margin=4)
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

            vit_tumor = vit_pred.predicted_class != "notumor"
            loc_trigger: LocalizationTrigger = "tumor_predicted" if vit_tumor else "none"

            tumor_detected = False
            loc_source: LocalizationSource = "none"
            loc_reliable = False
            fallback_model_source: Literal["vit_base"] | None = None
            fallback_target_class: DiagnosticClass | None = None
            centroid_norm: list[float] | None = None
            bbox_norm: list[float] | None = None
            area_pct = 0.0
            unet_mask_b64: str | None = None

            if vit_tumor:
                accepted: tuple[np.ndarray, float, list[float], list[float]] | None = None

                if unpadded_prob is not None:
                    accepted = extract_largest_component(unpadded_prob >= 0.50, min_area_pct=0.15)
                    if accepted is not None:
                        loc_source = "unet_0.50"
                        loc_reliable = True

                if accepted is None and unpadded_prob is not None:
                    accepted = extract_largest_component(unpadded_prob >= 0.20, min_area_pct=0.15)
                    if accepted is not None:
                        loc_source = "unet_0.20"
                        loc_reliable = True

                # Repli Token Grad-CAM ViT-Base (uniquement pour la propre classe tumorale ViT)
                if accepted is None and self.vit_model is not None:
                    try:
                        cam_224 = compute_vit_token_gradcam_unlocked(
                            self.vit_model,
                            diag_tensor_cpu,
                            vit_pred.predicted_index,
                            self.device,
                        )
                        accepted = extract_largest_component(cam_224 > 0.65, min_area_pct=0.05)
                        if accepted is not None:
                            loc_source = "vit_gradcam_fallback"
                            loc_reliable = False
                            fallback_model_source = "vit_base"
                            fallback_target_class = vit_pred.predicted_class
                    except Exception as exc:
                        logger.warning("Repli Token Grad-CAM ViT-Base échoué : %s", exc)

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
                        is_fallback=(loc_source == "vit_gradcam_fallback"),
                    )

        review_reasons: list[str] = []
        if vit_pred.confidence < 0.85:
            review_reasons.append("Confiance softmax modérée (< 85 %)")
        if not plane_available:
            review_reasons.append("Orientation inconnue (plane_resnet50 absent — ajout optionnel)")
        if loc_source == "vit_gradcam_fallback":
            review_reasons.append("Localisation approximative par Token Grad-CAM ViT (≠ segmentation U-Net)")
        elif vit_tumor and not tumor_detected:
            review_reasons.append("Aucune localisation spatiale fiable extraite")

        needs_review = bool(review_reasons)
        hints = build_anatomical_hints(plane_name, centroid_norm)

        spatial_json = SpatialJSON(
            tumor_class=vit_pred.predicted_class,
            vit_confidence=round(vit_pred.confidence, 4),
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
            "needs_review": needs_review,
            "review_reasons": review_reasons,
            "vit": vit_pred,
            "spatial_json": spatial_json,
        }

    def run_explain(self, cache_key: str, target_class: int | None = None) -> ExplainResponse:
        """Génère Token Grad-CAM ViT-Base et Attention Rollout avec traçabilité de classe."""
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
        cls_name: DiagnosticClass = DIAGNOSTIC_CLASSES[cls_idx]  # type: ignore[assignment]
        vit_cls_name: DiagnosticClass = DIAGNOSTIC_CLASSES[entry.vit_pred_idx]  # type: ignore[assignment]

        if not matches_vit:
            warnings.append(
                f"La classe expliquée ({cls_name}) diffère de la prédiction ViT-Base ({vit_cls_name})."
            )

        vit_b64: str | None = None
        rollout_b64: str | None = None

        with EXPLAIN_LOCK:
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
                warnings.append("Modèle ViT-Base principal non chargé.")

        response = ExplainResponse(
            target_class_index=cls_idx,
            target_class_name=cls_name,
            vit_predicted_class=vit_cls_name,
            target_matches_vit=matches_vit,
            vit_gradcam_b64=vit_b64,
            vit_attention_rollout_b64=rollout_b64,
            rollout_is_class_agnostic=True,
            warnings=warnings,
        )
        with self._cache_lock:
            entry.explanations[cls_idx] = response
        return response
