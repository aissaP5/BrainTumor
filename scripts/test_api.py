#!/usr/bin/env python3
"""Tests de fumée hors ligne de l'API BrainTumor Lab 3D v2 et du clamping anatomique 3D."""

from __future__ import annotations

import argparse
import base64
import io
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def make_synthetic_mri_png(size: int = 256) -> bytes:
    """Génère une coupe IRM synthétique (ellipse crânienne + lésion hyper-intense)."""
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size / 2.0, size / 2.0
    ell = ((xx - cx) / (size * 0.34)) ** 2 + ((yy - cy) / (size * 0.40)) ** 2
    img = np.zeros((size, size), dtype=np.float32)

    brain_mask = ell <= 1.0
    img[brain_mask] = 75.0 + 35.0 * np.cos(ell[brain_mask] * math.pi * 0.5)

    v1 = ((xx - (cx - size * 0.05)) / (size * 0.04)) ** 2 + ((yy - cy) / (size * 0.11)) ** 2 <= 1.0
    v2 = ((xx - (cx + size * 0.05)) / (size * 0.04)) ** 2 + ((yy - cy) / (size * 0.11)) ** 2 <= 1.0
    img[v1 | v2] = 20.0

    lesion = ((xx - size * 0.36) / (size * 0.07)) ** 2 + ((yy - size * 0.36) / (size * 0.07)) ** 2 <= 1.0
    img[lesion] = 215.0

    rgb = np.stack([img, img, img], axis=-1).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _is_inside_ellipsoid(
    point: list[float],
    bounds: dict[str, tuple[float, float, float]],
    margin: float,
    eps: float = 1e-3,
) -> bool:
    bmin = bounds["min"]
    bmax = bounds["max"]
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])
    cz = 0.5 * (bmin[2] + bmax[2])
    rx = 0.5 * (bmax[0] - bmin[0]) * margin
    ry = 0.5 * (bmax[1] - bmin[1]) * margin
    rz = 0.5 * (bmax[2] - bmin[2]) * margin
    d2 = ((point[0] - cx) / rx) ** 2 + ((point[1] - cy) / ry) ** 2 + ((point[2] - cz) / rz) ** 2
    return d2 <= (1.0 + eps)


def test_geometry_clamping() -> None:
    """Valide strictement le clamping par nœud, sellaire, sagittal, inconnu et notumor."""
    from backend.anatomy_mapper import (
        ELLIPSOID_MARGIN_ANCHOR,
        ELLIPSOID_MARGIN_TUMOR,
        NODE_BOUNDS,
        PITUITARY_MAX_OFFSET,
        SAGITTAL_MAX_LATERAL_X,
        SELLAR_ANCHOR,
        TUMOR_RADIUS_MAX,
        TUMOR_RADIUS_MIN,
        map_spatial_to_3d_local,
        validate_and_clamp_annotation,
    )
    from backend.schemas import AnatomicalHints, LLMAnatomyDraft, NearbyStructure, SpatialJSON

    def make_spatial(tumor_class: str, plane: str = "axial") -> SpatialJSON:
        is_tumor = tumor_class != "notumor"
        plane_avail = plane != "unknown"
        return SpatialJSON(
            tumor_class=tumor_class,  # type: ignore[arg-type]
            vit_confidence=0.96,
            resnet_class=tumor_class,  # type: ignore[arg-type]
            resnet_confidence=0.91,
            models_agree=True,
            plane=plane,  # type: ignore[arg-type]
            plane_available=plane_avail,
            plane_confidence=0.98 if plane_avail else 0.0,
            aspect_orientation="unknown" if not plane_avail else ("horizontal" if plane == "axial" else "vertical"),
            p_vertical=None if not plane_avail else (0.05 if plane == "axial" else 0.95),
            crop_aspect_ratio_hw=1.02,
            tumor_detected_in_mask=is_tumor,
            localization_trigger="both_tumor" if is_tumor else "none",
            localization_reliable=is_tumor,
            centroid_xy_norm=[0.32, 0.35] if is_tumor else None,
            bbox_xyxy_norm=[0.22, 0.25, 0.42, 0.45] if is_tumor else None,
            mask_area_pct_of_crop=3.2 if is_tumor else 0.0,
            localization_source="unet_0.50" if is_tumor else "none",
            anatomical_hints=AnatomicalHints(laterality="test", axis_position="test"),
        )

    draft_oob = LLMAnatomyDraft(
        has_tumor=True,
        primary_region="Test extrême",
        hemisphere="right",
        target_mesh_node="SM_Cerebrum_R.001",
        position_3d_meters=[-5.0, 5.0, 5.0],
        radius_meters=TUMOR_RADIUS_MAX,
        uncertainty_note="Note test.",
        nearby_structures=[
            NearbyStructure(
                name="Structure test hors-bornes",
                mesh_node="SM_Cerebrum_R.001",
                anchor_3d_meters=[-1.0, 1.0, 1.0],
                role="Rôle test",
                relation="Proximité test",
            )
        ],
        pedagogical_summary_fr="Synthèse académique de test.",
    )
    res_oob = validate_and_clamp_annotation(draft_oob, make_spatial("glioma"), llm_source="groq")
    assert res_oob.geometry_authoritative is True
    assert _is_inside_ellipsoid(
        res_oob.position_3d_meters,
        NODE_BOUNDS[res_oob.target_mesh_node],
        ELLIPSOID_MARGIN_TUMOR,
    )
    assert TUMOR_RADIUS_MIN <= res_oob.radius_meters <= TUMOR_RADIUS_MAX
    st0 = res_oob.nearby_structures[0]
    assert _is_inside_ellipsoid(
        st0.anchor_3d_meters,
        NODE_BOUNDS[st0.mesh_node],
        ELLIPSOID_MARGIN_ANCHOR,
    )

    res_pit = validate_and_clamp_annotation(draft_oob, make_spatial("pituitary"), llm_source="groq")
    assert res_pit.hemisphere == "midline"
    assert res_pit.target_mesh_node == "SM_Brainstem.001"
    for axis in range(3):
        assert abs(res_pit.position_3d_meters[axis] - SELLAR_ANCHOR[axis]) <= PITUITARY_MAX_OFFSET + 1e-4

    res_sag = validate_and_clamp_annotation(draft_oob, make_spatial("meningioma", plane="sagittal"), llm_source="groq")
    assert res_sag.hemisphere == "indeterminate_sagittal"
    assert abs(res_sag.position_3d_meters[0]) <= SAGITTAL_MAX_LATERAL_X + 1e-4

    res_unk = validate_and_clamp_annotation(draft_oob, make_spatial("glioma", plane="unknown"), llm_source="groq")
    assert res_unk.hemisphere == "unknown"
    assert res_unk.projection_quality == "uncertain_anchor"
    assert res_unk.nearby_structures == []

    res_nt = map_spatial_to_3d_local(make_spatial("notumor"))
    assert res_nt.has_tumor is False
    assert res_nt.projection_quality == "none"
    assert res_nt.nearby_structures == []

    print("[OK] Clamping géométrique 3D (par nœud, sellaire, sagittal, inconnu, notumor)")


def run_api_tests(client: Any, label: str) -> None:
    r_health = client.get("/api/health")
    assert r_health.status_code == 200, f"/api/health -> {r_health.status_code}"
    health = r_health.json()
    for key in (
        "device",
        "models_loaded",
        "brain_glb_available",
        "demo_samples_count",
        "llm_providers_configured",
        "calibrated_thresholds",
        "preprocessing_parity_note",
        "missing_artifacts",
    ):
        assert key in health, f"Clé manquante dans /api/health : {key}"
    assert health["calibrated_thresholds"]["validated_on_val_split"] is False
    print(
        f"[OK] GET /api/health ({label}) | device={health['device']} "
        f"| missing={health['missing_artifacts']}"
    )

    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    samples_payload = r_samples.json()
    assert samples_payload.get("blind_safe") is True
    samples = samples_payload.get("samples", [])
    if samples:
        assert samples[0]["ground_truth"] is None
        assert samples[0]["category"] is None
        r_gt = client.get(f"/api/samples/{samples[0]['id']}/ground-truth")
        assert r_gt.status_code == 200
        assert r_gt.json()["ground_truth"] in ("glioma", "meningioma", "notumor", "pituitary")
    print(f"[OK] GET /api/samples blind-safe ({len(samples)} coupes) + /ground-truth")

    r_art = client.get("/api/artifacts/status")
    assert r_art.status_code == 200
    assert "artifacts" in r_art.json()
    print("[OK] GET /api/artifacts/status")

    r_glb = client.get("/api/brain-model")
    if health["brain_glb_available"]:
        assert r_glb.status_code == 200
        assert r_glb.content[:4] == b"glTF"
        print(f"[OK] GET /api/brain-model ({len(r_glb.content) / (1024 * 1024):.2f} Mo)")
    else:
        assert r_glb.status_code == 404

    models_ready = health["models_loaded"]["vit_base"] and health["models_loaded"]["resnet50"]
    r_bad = client.post(
        "/api/predict",
        files={"file": ("corrupt.png", b"not-an-image", "image/png")},
        data={"llm_provider": "local"},
    )
    if models_ready:
        assert r_bad.status_code == 400
    else:
        assert r_bad.status_code in (400, 503)

    synth_png = make_synthetic_mri_png()
    r_pred = client.post(
        "/api/predict",
        files={"file": ("synthetic_mri.png", synth_png, "image/png")},
        data={"llm_provider": "local"},
    )
    if not models_ready:
        assert r_pred.status_code == 503
        print("[OK] POST /api/predict (503 propre sans checkpoints)")
        return

    assert r_pred.status_code == 200, f"/api/predict -> {r_pred.status_code}: {r_pred.text}"
    pred = r_pred.json()
    cache_key = pred["cache_key"]
    assert len(base64.b64decode(pred["cropped_image_b64"])) > 100
    assert pred["spatial_json"]["plane"] in ("axial", "coronal", "sagittal", "unknown")
    if not health["models_loaded"]["plane_resnet50"]:
        assert pred["spatial_json"]["plane"] == "unknown"
        assert pred["spatial_json"]["plane_confidence"] == 0.0
        assert pred["spatial_json"]["plane_available"] is False
    assert isinstance(pred["review_reasons"], list)
    assert pred["annotation_3d"]["projection_quality"] in (
        "unet_estimated",
        "gradcam_approx",
        "uncertain_anchor",
        "none",
    )
    print(
        f"[OK] POST /api/predict | vit={pred['vit']['predicted_class']} "
        f"| resnet={pred['resnet']['predicted_class']} "
        f"| plane={pred['spatial_json']['plane']} "
        f"| loc={pred['spatial_json']['localization_source']}"
    )

    if samples:
        r_blind = client.post(
            "/api/predict",
            data={"sample_id": samples[0]["id"], "llm_provider": "local", "blind_mode": "true"},
        )
        assert r_blind.status_code == 200
        assert r_blind.json()["ground_truth"] is None
        print("[OK] POST /api/predict (blind_mode=true ne divulgue pas ground_truth)")

    r_exp = client.post("/api/explain", json={"cache_key": cache_key, "target_class": 0})
    assert r_exp.status_code == 200
    exp = r_exp.json()
    assert exp["rollout_is_class_agnostic"] is True
    assert "target_matches_vit" in exp and "target_matches_resnet" in exp
    print(f"[OK] POST /api/explain | target={exp['target_class_name']} | match_vit={exp['target_matches_vit']}")

    r_remap = client.post("/api/remap-3d", json={"cache_key": cache_key, "llm_provider": "local"})
    assert r_remap.status_code == 200
    assert r_remap.json()["llm_source"] == "local_fallback"
    print("[OK] POST /api/remap-3d (local)")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test hors ligne de BrainTumor Lab 3D v2.")
    parser.add_argument("--base-url", default="", help="URL d'un serveur live (sinon TestClient in-process).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    test_geometry_clamping()
    if args.base_url:
        import httpx

        with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=90.0) as client:
            run_api_tests(client, label=args.base_url)
    else:
        from fastapi.testclient import TestClient
        from backend.main import app

        with TestClient(app) as client:
            run_api_tests(client, label="in-process TestClient")
    print("\nTous les tests de fumée ont réussi.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
