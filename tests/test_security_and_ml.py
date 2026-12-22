"""Tests sécurité chargement modèles, validation images, prétraitement et désaccord ML."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from backend.artifact_manifest import (
    ArtifactSpec,
    atomic_install_artifact,
    compute_sha256,
    verify_artifact_file,
)
from backend.config import (
    DIAGNOSTIC_CLASSES,
    IMAGE_SIZE,
    TUMOR_RADIUS_MAX,
    TUMOR_RADIUS_MIN,
    get_settings,
)
from backend.ml_pipeline import (
    MLPipeline,
    _extract_state_dict,
    crop_black_borders,
    decode_image_bytes,
    letterbox_rgb,
    rgb_to_imagenet_tensor,
)
from scripts.download_artifacts import validate_pt_file


class _FixedLogitsModel(nn.Module):
    """Modèle factice uniquement pour les tests unitaires (jamais utilisé en prod)."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self._logits = torch.tensor([logits], dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._logits.to(x.device).repeat(x.shape[0], 1)


def test_extract_state_dict_accepts_tensor_dicts_only() -> None:
    good = {"w": torch.zeros(2, 2)}
    assert set(_extract_state_dict(good).keys()) == {"w"}
    assert set(_extract_state_dict({"model_state_dict": good}).keys()) == {"w"}
    assert set(_extract_state_dict({"state_dict": good}).keys()) == {"w"}

    with pytest.raises(ValueError):
        _extract_state_dict({"w": "not-a-tensor"})
    with pytest.raises(ValueError):
        _extract_state_dict({})
    with pytest.raises(ValueError):
        _extract_state_dict(["not", "a", "dict"])


def test_validate_pt_file_uses_weights_only(tmp_path: Path) -> None:
    valid_path = tmp_path / "good.pt"
    # > 1024 octets requis
    torch.save({"layer.weight": torch.randn(64, 16)}, valid_path)
    assert validate_pt_file(valid_path) is True

    bad_path = tmp_path / "bad.pt"
    torch.save({"not_tensor": "hello" * 400}, bad_path)
    assert validate_pt_file(bad_path) is False


def test_artifact_manifest_sha256_and_atomic_install(tmp_path: Path) -> None:
    src = tmp_path / "src.bin"
    payload = b"x" * 2048
    src.write_bytes(payload)
    real_sha = compute_sha256(src)

    good_spec = ArtifactSpec(
        name="model.bin",
        role="test",
        required=True,
        source_url=None,
        expected_size_bytes=len(payload),
        expected_sha256=real_sha,
    )
    ok, _ = verify_artifact_file(src, spec=good_spec, check_sha256=True)
    assert ok is True

    bad_sha_spec = ArtifactSpec(
        name="model.bin",
        role="test",
        required=True,
        source_url=None,
        expected_size_bytes=len(payload),
        expected_sha256="0" * 64,
    )
    ok_bad, reason = verify_artifact_file(src, spec=bad_sha_spec, check_sha256=True)
    assert ok_bad is False
    assert "SHA-256" in reason

    dst = tmp_path / "installed.bin"
    ok_inst, _ = atomic_install_artifact(src, dst, spec=bad_sha_spec)
    assert ok_inst is False
    assert not dst.exists()
    assert not dst.with_suffix(".bin.tmp").exists()

    ok_inst2, _ = atomic_install_artifact(src, dst, spec=good_spec)
    assert ok_inst2 is True
    assert dst.read_bytes() == payload


def test_decode_image_security_guards(synthetic_mri_png: bytes) -> None:
    rgb = decode_image_bytes(synthetic_mri_png, max_upload_bytes=5_000_000)
    assert rgb.shape == (224, 224, 3)
    assert rgb.dtype == np.uint8

    with pytest.raises(ValueError, match="vide"):
        decode_image_bytes(b"", max_upload_bytes=5_000_000)

    with pytest.raises(ValueError, match="corrompu|invalide|non supporté"):
        decode_image_bytes(b"definitely-not-an-image", max_upload_bytes=5_000_000)

    # Format non autorisé (GIF)
    gif_buf = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(gif_buf, format="GIF")
    with pytest.raises(ValueError, match="Format d'image non supporté"):
        decode_image_bytes(gif_buf.getvalue(), max_upload_bytes=5_000_000)

    # Limite de taille en octets
    with pytest.raises(ValueError, match="trop volumineux"):
        decode_image_bytes(synthetic_mri_png, max_upload_bytes=16)

    # Limite de dimensions (côté > max_side)
    with pytest.raises(ValueError, match="excessives"):
        decode_image_bytes(synthetic_mri_png, max_upload_bytes=5_000_000, max_side=128)

    # Limite totale pixels (protection decompression bomb)
    with pytest.raises(ValueError, match="excessives"):
        decode_image_bytes(synthetic_mri_png, max_upload_bytes=5_000_000, max_side=1024, max_pixels=10_000)

    # Image 16 bits en niveaux de gris
    arr16 = np.linspace(0, 65535, 64 * 64, dtype=np.uint16).reshape(64, 64)
    buf16 = io.BytesIO()
    Image.fromarray(arr16, mode="I;16").save(buf16, format="PNG")
    rgb16 = decode_image_bytes(buf16.getvalue(), max_upload_bytes=5_000_000)
    assert rgb16.shape == (64, 64, 3)
    assert rgb16.dtype == np.uint8
    assert rgb16.max() > rgb16.min()


def test_preprocessing_crop_letterbox_and_tensor() -> None:
    canvas = np.zeros((200, 160, 3), dtype=np.uint8)
    canvas[40:160, 30:130] = 180
    cropped = crop_black_borders(canvas, threshold=12, margin=4)
    assert cropped.shape[0] < 200 and cropped.shape[1] < 160

    lb_rgb, meta = letterbox_rgb(cropped, size=IMAGE_SIZE)
    assert lb_rgb.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert meta.new_h <= IMAGE_SIZE and meta.new_w <= IMAGE_SIZE

    tensor = rgb_to_imagenet_tensor(lb_rgb)
    assert tensor.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert tensor.dtype == torch.float32


def test_missing_diagnostic_checkpoints_raise_explicitly(tmp_path: Path, synthetic_mri_png: bytes) -> None:
    base_settings = get_settings()
    settings = type(base_settings)(
        **{
            **base_settings.__dict__,
            "artifacts_dir": tmp_path,
            "artifacts_manifest_path": tmp_path / "artifacts_manifest.json",
            "vit_checkpoint": tmp_path / "vit_base_best.pt",
            "resnet_checkpoint": tmp_path / "resnet50_best.pt",
            "plane_checkpoint": tmp_path / "plane_resnet50_best.pt",
            "unet_checkpoint": tmp_path / "tumor_unet_best.pt",
            "brisc_metrics_path": tmp_path / "brisc_metrics.json",
        }
    )
    pipeline = MLPipeline(settings)
    assert pipeline.models_loaded_status().vit_base is False
    assert pipeline.models_loaded_status().resnet50 is False
    with pytest.raises(RuntimeError, match="absents ou invalides"):
        pipeline.run_prediction(synthetic_mri_png, "test.png", "upload")


def _make_stub_pipeline(vit_logits: list[float], resnet_logits: list[float]) -> MLPipeline:
    pipe = object.__new__(MLPipeline)
    pipe.settings = get_settings()
    pipe.device = "cpu"
    pipe.vit_model = _FixedLogitsModel(vit_logits)
    pipe.resnet_model = _FixedLogitsModel(resnet_logits)
    pipe.plane_model = None
    pipe.unet_model = None
    pipe.brisc_metrics = None
    pipe.missing_artifacts = ["plane_resnet50_best.pt", "tumor_unet_best.pt"]
    pipe._manifest_specs = {}
    import collections, threading

    pipe._cache = collections.OrderedDict()
    pipe._cache_lock = threading.Lock()
    return pipe


def test_disagreement_resnet_only_uses_resnet_target_class(synthetic_mri_png: bytes) -> None:
    # ViT prédit notumor (idx=2), ResNet50 prédit glioma (idx=0)
    pipe = _make_stub_pipeline(
        vit_logits=[0.0, 0.0, 5.0, 0.0],
        resnet_logits=[5.0, 0.0, 0.0, 0.0],
    )
    fake_cam = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    fake_cam[60:110, 50:100] = 0.95

    captured_targets: list[int] = []

    def fake_gradcam(_model, _tensor, target_class: int, _device: str) -> np.ndarray:
        captured_targets.append(target_class)
        return fake_cam

    with patch("backend.ml_pipeline.compute_resnet_gradcam_unlocked", side_effect=fake_gradcam):
        result = pipe.run_prediction(synthetic_mri_png, "disagree.png", "upload")

    assert result["agreement"] is False
    assert result["needs_review"] is True
    assert captured_targets == [DIAGNOSTIC_CLASSES.index("glioma")]
    sp = result["spatial_json"]
    assert sp.plane == "unknown"
    assert sp.plane_available is False
    assert sp.plane_confidence == 0.0
    assert sp.p_vertical is None
    assert sp.localization_trigger == "resnet_only"
    assert sp.localization_source == "resnet_gradcam_fallback"
    assert sp.localization_reliable is False
    assert sp.fallback_model_source == "resnet50"
    assert sp.fallback_target_class == "glioma"


def test_disagreement_vit_only_does_not_call_resnet_gradcam_with_vit_class(
    synthetic_mri_png: bytes,
) -> None:
    # ViT prédit glioma (idx=0), ResNet50 prédit notumor (idx=2)
    pipe = _make_stub_pipeline(
        vit_logits=[5.0, 0.0, 0.0, 0.0],
        resnet_logits=[0.0, 0.0, 5.0, 0.0],
    )
    with patch("backend.ml_pipeline.compute_resnet_gradcam_unlocked") as mock_cam:
        result = pipe.run_prediction(synthetic_mri_png, "vit_only.png", "upload")

    mock_cam.assert_not_called()
    sp = result["spatial_json"]
    assert sp.localization_trigger == "vit_only"
    assert sp.localization_source == "none"
    assert sp.tumor_detected_in_mask is False
    assert sp.fallback_target_class is None


def test_explain_flags_target_class_mismatch(synthetic_mri_png: bytes) -> None:
    # ViT prédit glioma (0), ResNet prédit meningioma (1), on explique pituitary (3)
    pipe = _make_stub_pipeline(
        vit_logits=[5.0, 0.0, 0.0, 0.0],
        resnet_logits=[0.0, 5.0, 0.0, 0.0],
    )
    res = pipe.run_prediction(synthetic_mri_png, "mismatch.png", "upload")
    fake_map = np.full((IMAGE_SIZE, IMAGE_SIZE), 0.5, dtype=np.float32)

    with (
        patch("backend.ml_pipeline.compute_resnet_gradcam_unlocked", return_value=fake_map),
        patch("backend.ml_pipeline.compute_vit_token_gradcam_unlocked", return_value=fake_map),
        patch("backend.ml_pipeline.compute_vit_attention_rollout_unlocked", return_value=fake_map),
    ):
        exp = pipe.run_explain(res["cache_key"], target_class=3)

    assert exp.target_class_name == "pituitary"
    assert exp.target_matches_vit is False
    assert exp.target_matches_resnet is False
    assert len(exp.warnings) >= 2


@pytest.mark.models
def test_real_checkpoints_load_and_predict_safely(synthetic_mri_png: bytes) -> None:
    settings = get_settings()
    if not (settings.vit_checkpoint.is_file() and settings.resnet_checkpoint.is_file()):
        pytest.skip("Checkpoints vit_base_best.pt / resnet50_best.pt absents.")

    pipe = MLPipeline(settings)
    status = pipe.models_loaded_status()
    assert status.vit_base is True
    assert status.resnet50 is True

    result = pipe.run_prediction(synthetic_mri_png, "synth.png", "upload")
    assert result["vit"].predicted_class in DIAGNOSTIC_CLASSES
    assert result["resnet"].predicted_class in DIAGNOSTIC_CLASSES
    if not status.plane_resnet50:
        assert result["spatial_json"].plane == "unknown"
        assert result["spatial_json"].plane_confidence == 0.0
    assert TUMOR_RADIUS_MIN < TUMOR_RADIUS_MAX
