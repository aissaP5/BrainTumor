"""Tests REST API, galerie sécurisée anti path-traversal et mode aveugle strict."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app


def test_health_and_artifacts_status() -> None:
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data["calibrated_thresholds"]["validated_on_val_split"] is False
        assert "preprocessing_parity_note" in data and len(data["preprocessing_parity_note"]) > 10
        assert isinstance(data["missing_artifacts"], list)

        r_art = client.get("/api/artifacts/status")
        assert r_art.status_code == 200
        assert "artifacts" in r_art.json()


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
            assert r_gt.json()["ground_truth"] in ("glioma", "meningioma", "notumor", "pituitary")

        # Tentatives de path traversal -> rejetées (404)
        for bad_id in ("..%2F..%2F.env", "sample/../secret", "does_not_exist_123"):
            r_img = client.get(f"/api/samples/{bad_id}/image")
            assert r_img.status_code == 404
            r_gt_bad = client.get(f"/api/samples/{bad_id}/ground-truth")
            assert r_gt_bad.status_code == 404


def test_predict_validation_errors(synthetic_mri_png: bytes) -> None:
    with TestClient(app) as client:
        # Ni file ni sample_id
        r_empty = client.post("/api/predict", data={"llm_provider": "local"})
        assert r_empty.status_code == 400

        # Fournisseur LLM invalide
        r_prov = client.post(
            "/api/predict",
            files={"file": ("test.png", synthetic_mri_png, "image/png")},
            data={"llm_provider": "invalid_provider"},
        )
        assert r_prov.status_code == 400

        # Les deux en même temps
        r_both = client.post(
            "/api/predict",
            files={"file": ("test.png", synthetic_mri_png, "image/png")},
            data={"sample_id": "abc", "llm_provider": "local"},
        )
        assert r_both.status_code == 400
