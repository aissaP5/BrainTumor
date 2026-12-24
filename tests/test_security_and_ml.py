"""Tests sécurité chargement modèles, images, prétraitement et suite unifiée BRISC 2025."""

from __future__ import annotations

import collections
import io
import threading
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
    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self._logits = torch.tensor([logits], dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._logits.to(x.device).repeat(x.shape[0], 1)


def test_class_order_matches_brisc_unified_vit() -> None:
    assert DIAGNOSTIC_CLASSES == ("glioma", "meningioma", "pituitary", "notumor")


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

    ok_inst2, _ = atomic_install_artifact(src, dst, spec=good_spec)
    assert ok_inst2 is True
    assert dst.read_bytes() == payload


def test_decode_image_security_guards(synthetic_mri_png: bytes) -> None:
    rgb = decode_image_bytes(synthetic_mri_png, max_upload_bytes=5_000_000)
    assert rgb.shape == (224, 224, 3)

    with pytest.raises(ValueError, match="vide"):
        decode_image_bytes(b"", max_upload_bytes=5_000_000)

    with pytest.raises(ValueError, match="corrompu|invalide|non supporté"):
        decode_image_bytes(b"definitely-not-an-image", max_upload_bytes=5_000_000)

    gif_buf = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(gif_buf, format="GIF")
    with pytest.raises(ValueError, match="Format d'image non supporté"):
        decode_image_bytes(gif_buf.getvalue(), max_upload_bytes=5_000_000)

    with pytest.raises(ValueError, match="trop volumineux"):
        decode_image_bytes(synthetic_mri_png, max_upload_bytes=16)

    with pytest.raises(ValueError, match="excessives"):
        decode_image_bytes(synthetic_mri_png, max_upload_bytes=5_000_000, max_side=128)

    with pytest.raises(ValueError, match="excessives"):
        decode_image_bytes(synthetic_mri_png, max_upload_bytes=5_000_000, max_side=1024, max_pixels=10_000)

    arr16 = np.linspace(0, 65535, 64 * 64, dtype=np.uint16).reshape(64, 64)
    buf16 = io.BytesIO()
    Image.fromarray(arr16).save(buf16, format="PNG")
    rgb16 = decode_image_bytes(buf16.getvalue(), max_upload_bytes=5_000_000)
    assert rgb16.shape == (64, 64, 3)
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


def test_missing_primary_checkpoint_raises_explicitly(tmp_path: Path, synthetic_mri_png: bytes) -> None:
    base_settings = get_settings()
    settings = type(base_settings)(
        **{
            **base_settings.__dict__,
            "artifacts_dir": tmp_path,
            "artifacts_manifest_path": tmp_path / "artifacts_manifest.json",
            "vit_checkpoint": tmp_path / "tumor_vit_base_best.pt",
            "plane_checkpoint": tmp_path / "plane_resnet50_best.pt",
            "unet_checkpoint": tmp_path / "tumor_unet_best.pt",
            "brisc_metrics_path": tmp_path / "brisc_unified_metrics.json",
        }
    )
    pipeline = MLPipeline(settings)
    assert pipeline.models_loaded_status().tumor_vit_base is False
    with pytest.raises(RuntimeError, match="absent ou invalide"):
        pipeline.run_prediction(synthetic_mri_png, "test.png", "upload")


def _make_stub_pipeline(vit_logits: list[float]) -> MLPipeline:
    pipe = object.__new__(MLPipeline)
    pipe.settings = get_settings()
    pipe.device = "cpu"
    pipe.vit_model = _FixedLogitsModel(vit_logits)
    pipe.plane_model = None
    pipe.unet_model = None
    pipe.brisc_metrics = None
    pipe.missing_artifacts = ["plane_resnet50_best.pt", "tumor_unet_best.pt"]
    pipe._manifest_specs = {}
    pipe._cache = collections.OrderedDict()
    pipe._cache_lock = threading.Lock()
    return pipe


def test_tumor_without_unet_falls_back_to_vit_gradcam_and_flags_unknown_plane(
    synthetic_mri_png: bytes,
) -> None:
    # glioma=0, meningioma=1, pituitary=2, notumor=3
    pipe = _make_stub_pipeline(vit_logits=[5.0, 0.0, 0.0, 0.0])
    fake_cam = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    fake_cam[60:110, 50:100] = 0.95

    with patch("backend.ml_pipeline.compute_vit_token_gradcam_unlocked", return_value=fake_cam) as mock_cam:
        result = pipe.run_prediction(synthetic_mri_png, "tumor.png", "upload")

    mock_cam.assert_called_once()
    sp = result["spatial_json"]
    assert sp.plane == "unknown"
    assert sp.plane_available is False
    assert sp.plane_confidence == 0.0
    assert sp.p_vertical is None
    assert sp.localization_trigger == "tumor_predicted"
    assert sp.localization_source == "vit_gradcam_fallback"
    assert sp.localization_reliable is False
    assert sp.fallback_model_source == "vit_base"
    assert sp.fallback_target_class == "glioma"


def test_notumor_skips_localization_and_explain_flags_mismatch(synthetic_mri_png: bytes) -> None:
    # notumor est à l'indice 3 dans la suite BRISC unifiée !
    pipe = _make_stub_pipeline(vit_logits=[0.0, 0.0, 0.0, 5.0])
    with patch("backend.ml_pipeline.compute_vit_token_gradcam_unlocked") as mock_cam:
        res = pipe.run_prediction(synthetic_mri_png, "healthy.png", "upload")
    mock_cam.assert_not_called()
    assert res["vit"].predicted_class == "notumor"
    assert res["vit"].predicted_index == 3
    assert res["spatial_json"].localization_trigger == "none"

    fake_map = np.full((IMAGE_SIZE, IMAGE_SIZE), 0.5, dtype=np.float32)
    with (
        patch("backend.ml_pipeline.compute_vit_token_gradcam_unlocked", return_value=fake_map),
        patch("backend.ml_pipeline.compute_vit_attention_rollout_unlocked", return_value=fake_map),
    ):
        exp = pipe.run_explain(res["cache_key"], target_class=2)

    assert exp.target_class_name == "pituitary"
    assert exp.target_matches_vit is False
    assert len(exp.warnings) >= 1


@pytest.mark.models
def test_real_unified_checkpoints_load_and_predict_safely(synthetic_mri_png: bytes) -> None:
    settings = get_settings()
    if not settings.vit_checkpoint.is_file():
        pytest.skip("Checkpoint tumor_vit_base_best.pt absent.")

    pipe = MLPipeline(settings)
    status = pipe.models_loaded_status()
    assert status.tumor_vit_base is True
    assert status.plane_resnet50 is True
    assert status.tumor_unet is True

    result = pipe.run_prediction(synthetic_mri_png, "synth.png", "upload")
    assert result["vit"].predicted_class in DIAGNOSTIC_CLASSES
    assert result["spatial_json"].plane in ("axial", "coronal", "sagittal")
    assert TUMOR_RADIUS_MIN < TUMOR_RADIUS_MAX
