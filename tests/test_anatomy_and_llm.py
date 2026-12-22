"""Tests de cohérence anatomique 3D, limites unifiées et service LLM (repli local)."""

from __future__ import annotations

import pytest

from backend.anatomy_mapper import (
    ELLIPSOID_MARGIN_ANCHOR,
    ELLIPSOID_MARGIN_TUMOR,
    NODE_BOUNDS,
    PITUITARY_MAX_OFFSET,
    SAGITTAL_MAX_LATERAL_X,
    SELLAR_ANCHOR,
    enforce_hemisphere_node_consistency,
    map_spatial_to_3d_local,
    validate_and_clamp_annotation,
)
from backend.config import TUMOR_RADIUS_MAX, TUMOR_RADIUS_MIN, get_settings
from backend.llm_3d_service import SYSTEM_PROMPT, LLM3DService, _sanitize_error_reason
from backend.schemas import AnatomicalHints, LLMAnatomyDraft, NearbyStructure, SpatialJSON


def _is_inside_ellipsoid(point: list[float], node: str, margin: float, eps: float = 1e-3) -> bool:
    bounds = NODE_BOUNDS[node]
    bmin, bmax = bounds["min"], bounds["max"]
    cx, cy, cz = (0.5 * (bmin[i] + bmax[i]) for i in range(3))
    rx, ry, rz = (0.5 * (bmax[i] - bmin[i]) * margin for i in range(3))
    d2 = ((point[0] - cx) / rx) ** 2 + ((point[1] - cy) / ry) ** 2 + ((point[2] - cz) / rz) ** 2
    return d2 <= (1.0 + eps)


def _spatial(
    tumor_class: str = "glioma",
    resnet_class: str | None = None,
    plane: str = "axial",
    loc_source: str = "unet_0.50",
) -> SpatialJSON:
    rc = resnet_class or tumor_class
    is_tumor = tumor_class != "notumor" or rc != "notumor"
    plane_avail = plane != "unknown"
    return SpatialJSON(
        tumor_class=tumor_class,  # type: ignore[arg-type]
        vit_confidence=0.92,
        resnet_class=rc,  # type: ignore[arg-type]
        resnet_confidence=0.88,
        models_agree=(tumor_class == rc),
        plane=plane,  # type: ignore[arg-type]
        plane_available=plane_avail,
        plane_confidence=0.95 if plane_avail else 0.0,
        aspect_orientation="unknown" if not plane_avail else ("horizontal" if plane == "axial" else "vertical"),
        p_vertical=None if not plane_avail else (0.1 if plane == "axial" else 0.9),
        crop_aspect_ratio_hw=1.0,
        tumor_detected_in_mask=(loc_source != "none" and is_tumor),
        localization_trigger=(
            "both_tumor"
            if tumor_class != "notumor" and rc != "notumor"
            else "vit_only"
            if tumor_class != "notumor"
            else "resnet_only"
            if rc != "notumor"
            else "none"
        ),
        localization_reliable=(loc_source in ("unet_0.50", "unet_0.20")),
        centroid_xy_norm=[0.30, 0.35] if loc_source != "none" else None,
        bbox_xyxy_norm=[0.20, 0.25, 0.40, 0.45] if loc_source != "none" else None,
        mask_area_pct_of_crop=3.5 if loc_source != "none" else 0.0,
        localization_source=loc_source,  # type: ignore[arg-type]
        anatomical_hints=AnatomicalHints(laterality="test", axis_position="test"),
    )


def test_radius_limits_unified_in_prompt_and_schema() -> None:
    assert f"{TUMOR_RADIUS_MIN:.3f}" in SYSTEM_PROMPT
    assert f"{TUMOR_RADIUS_MAX:.3f}" in SYSTEM_PROMPT
    with pytest.raises(Exception):
        LLMAnatomyDraft(
            has_tumor=True,
            primary_region="Test",
            hemisphere="right",
            target_mesh_node="SM_Cerebrum_R.001",
            position_3d_meters=[-0.02, 0.01, 0.01],
            radius_meters=TUMOR_RADIUS_MAX + 0.01,
            uncertainty_note="Note",
            pedagogical_summary_fr="Résumé",
        )


def test_deterministic_geometry_overrides_wild_llm_draft() -> None:
    sp = _spatial("glioma", plane="axial", loc_source="unet_0.50")
    det = map_spatial_to_3d_local(sp)
    wild_draft = LLMAnatomyDraft(
        has_tumor=False,
        primary_region="Région enrichie par LLM",
        hemisphere="left",
        target_mesh_node="SM_Cerebrum_L.001",
        position_3d_meters=[0.99, 0.99, 0.99],
        radius_meters=TUMOR_RADIUS_MAX,
        uncertainty_note="Note LLM.",
        nearby_structures=[
            NearbyStructure(
                name="Structure hors maillage",
                mesh_node="SM_Cerebellum.001",
                anchor_3d_meters=[0.5, 0.5, 0.5],
                role="Test",
                relation="Test",
            )
        ],
        pedagogical_summary_fr="Explication pédagogique.",
    )
    out = validate_and_clamp_annotation(wild_draft, sp, llm_source="groq")
    assert out.geometry_authoritative is True
    assert out.has_tumor == det.has_tumor is True
    assert out.hemisphere == det.hemisphere
    assert out.target_mesh_node == det.target_mesh_node
    assert out.position_3d_meters == det.position_3d_meters
    assert out.radius_meters == det.radius_meters
    # Chaque structure voisine doit respecter les bornes de SON propre nœud GLB
    st = out.nearby_structures[0]
    assert _is_inside_ellipsoid(st.anchor_3d_meters, st.mesh_node, ELLIPSOID_MARGIN_ANCHOR)


def test_hemisphere_node_consistency() -> None:
    assert enforce_hemisphere_node_consistency("right", "SM_Cerebrum_L.001", [-0.02, 0.01, 0.01]) == (
        "right",
        "SM_Cerebrum_R.001",
    )
    assert enforce_hemisphere_node_consistency("left", "SM_Cerebrum_R.001", [0.02, 0.01, 0.01]) == (
        "left",
        "SM_Cerebrum_L.001",
    )
    assert enforce_hemisphere_node_consistency("right", "SM_Cerebellum.001", [-0.02, -0.04, -0.05]) == (
        "right",
        "SM_Cerebellum.001",
    )


def test_pituitary_sagittal_unknown_and_notumor_cases() -> None:
    pit = map_spatial_to_3d_local(_spatial("pituitary", plane="axial"))
    assert pit.hemisphere == "midline"
    assert pit.target_mesh_node == "SM_Brainstem.001"
    for i in range(3):
        assert abs(pit.position_3d_meters[i] - SELLAR_ANCHOR[i]) <= PITUITARY_MAX_OFFSET + 1e-4

    sag = map_spatial_to_3d_local(_spatial("meningioma", plane="sagittal"))
    assert sag.hemisphere == "indeterminate_sagittal"
    assert abs(sag.position_3d_meters[0]) <= SAGITTAL_MAX_LATERAL_X + 1e-4

    unk = map_spatial_to_3d_local(_spatial("glioma", plane="unknown", loc_source="unet_0.50"))
    assert unk.hemisphere == "unknown"
    assert unk.projection_quality == "uncertain_anchor"
    assert unk.nearby_structures == []

    gcam = map_spatial_to_3d_local(_spatial("notumor", resnet_class="glioma", plane="axial", loc_source="resnet_gradcam_fallback"))
    assert gcam.has_tumor is True
    assert gcam.projection_quality == "gradcam_approx"
    assert _is_inside_ellipsoid(gcam.position_3d_meters, gcam.target_mesh_node, ELLIPSOID_MARGIN_TUMOR)

    nt = map_spatial_to_3d_local(_spatial("notumor", resnet_class="notumor", plane="axial", loc_source="none"))
    assert nt.has_tumor is False
    assert nt.projection_quality == "none"
    assert nt.nearby_structures == []


def test_llm_service_defaults_local_and_sanitizes_errors() -> None:
    settings = get_settings()
    svc = LLM3DService(settings)
    sp = _spatial("glioma", plane="axial")

    out_default = svc.generate_annotation(sp, provider=None)
    assert out_default.llm_source == "local_fallback"
    assert out_default.fallback_reason is None

    # Clé API jamais exposée dans le message d'erreur assaini
    secret = "gsk_SUPER_SECRET_DO_NOT_LEAK_12345"
    msg = _sanitize_error_reason(RuntimeError(f"401 Unauthorized invalid_api_key {secret}"), "Groq", secret)
    assert secret not in msg
    assert "Clé API Groq" in msg
