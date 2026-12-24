"""Tests REST API, galerie sécurisée anti path-traversal et mode aveugle strict."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app


def test_health_and_artifacts_status() -> None:
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data["calibrated_thresholds"]["validated_on_val_split"] is True
        assert abs(data["calibrated_thresholds"]["vit"] - 0.78567) < 1e-4
        assert "preprocessing_parity_note" in data and len(data["preprocessing_parity_note"]) > 10
        assert isinstance(data["missing_artifacts"], list)

        r_art = client.get("/api/artifacts/status")
        assert r_art.status_code == 200
        names = [a["name"] for a in r_art.json()["artifacts"]]
        assert "tumor_vit_base_best.pt" in names
        assert "vit_base_best.pt" not in names
        assert "resnet50_best.pt" not in names


def test_gallery_blind_mode_and_path_traversal_protection() -> None:
    with TestClient(app) as client:
        r = client.get("/api/samples")
        assert r.status_code == 200
        payload = r.json()
        assert payload["blind_safe"] is True
        samples = payload["samples"]
        if samples:
            assert samples[0]["ground_truth"] is None
            assert samples[0]["category"] is None
            r_gt = client.get(f"/api/samples/{samples[0]['id']}/ground-truth")
            assert r_gt.status_code == 200
            assert r_gt.json()["ground_truth"] in ("glioma", "meningioma", "pituitary", "notumor")

        for bad_id in ("..%2F..%2F.env", "sample/../secret", "does_not_exist_123"):
            assert client.get(f"/api/samples/{bad_id}/image").status_code == 404
            assert client.get(f"/api/samples/{bad_id}/ground-truth").status_code == 404


def test_predict_validation_errors(synthetic_mri_png: bytes) -> None:
    with TestClient(app) as client:
        assert client.post("/api/predict", data={"llm_provider": "local"}).status_code == 400
        assert (
            client.post(
                "/api/predict",
                files={"file": ("test.png", synthetic_mri_png, "image/png")},
                data={"llm_provider": "invalid_provider"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/predict",
                files={"file": ("test.png", synthetic_mri_png, "image/png")},
                data={"sample_id": "abc", "llm_provider": "local"},
            ).status_code
            == 400
        )
