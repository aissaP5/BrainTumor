"""Mapping anatomique 3D déterministe et validation stricte par nœud GLB."""

from __future__ import annotations

import math
from typing import Any, Literal

from backend.config import (
    CLASS_LABELS_FR,
    PLANE_LABELS_FR,
    TUMOR_RADIUS_MAX,
    TUMOR_RADIUS_MIN,
)
from backend.schemas import (
    AnatomicalHints,
    AnatomyAnnotation3D,
    DiagnosticClass,
    Hemisphere,
    LLMAnatomyDraft,
    LLMSource,
    NearbyStructure,
    ParenchymalNode,
    PlaneClass,
    SpatialJSON,
)

# Conventions d'axes exactes de artifacts/human_brain.glb (mètres, repère droitier) :
# +X = Hémisphère gauche (SM_Cerebrum_L.001) | -X = Hémisphère droit (SM_Cerebrum_R.001)
# +Y = Supérieur                             | -Y = Inférieur
# +Z = Antérieur (frontal)                   | -Z = Postérieur (occipital / cervelet)

GLOBAL_BRAIN_BOUNDS: dict[str, tuple[float, float, float]] = {
    "min": (-0.0680, -0.0722, -0.0865),
    "max": (0.0699, 0.0590, 0.0871),
    "size": (0.1379, 0.1312, 0.1735),
    "center": (0.0009, -0.0066, 0.0003),
}

NODE_BOUNDS: dict[ParenchymalNode, dict[str, tuple[float, float, float]]] = {
    "SM_Cerebrum_L.001": {
        "min": (0.0005, -0.0368, -0.0865),
        "max": (0.0699, 0.0585, 0.0849),
        "center": (0.0352, 0.0108, -0.0008),
    },
    "SM_Cerebrum_R.001": {
        "min": (-0.0680, -0.0370, -0.0834),
        "max": (-0.0005, 0.0590, 0.0871),
        "center": (-0.0343, 0.0110, 0.0018),
    },
    "SM_Cerebellum.001": {
        "min": (-0.0465, -0.0548, -0.0654),
        "max": (0.0465, -0.0081, -0.0092),
        "center": (0.0000, -0.0315, -0.0373),
    },
    "SM_Brainstem.001": {
        "min": (-0.0269, -0.0722, -0.0300),
        "max": (0.0269, -0.0069, 0.0618),
        "center": (0.0000, -0.0395, 0.0159),
    },
}

PARENCHYMAL_NODES: tuple[ParenchymalNode, ...] = (
    "SM_Cerebrum_L.001",
    "SM_Cerebrum_R.001",
    "SM_Cerebellum.001",
    "SM_Brainstem.001",
)

VASCULAR_NODES: tuple[str, ...] = (
    "SM_PiaArteries_L.001",
    "SM_PiaArteries_R.001",
    "SM_PiaMCA_L.001",
    "SM_PiaMCA_R.001",
    "SM_PiaVeins_L.001",
    "SM_PiaVeins_R.001",
)

ALL_GLB_NODES: tuple[str, ...] = PARENCHYMAL_NODES + VASCULAR_NODES

SELLAR_ANCHOR: tuple[float, float, float] = (0.0, -0.024, 0.015)
PITUITARY_MAX_OFFSET: float = 0.008
ELLIPSOID_MARGIN_TUMOR: float = 0.85
ELLIPSOID_MARGIN_ANCHOR: float = 0.94
SAGITTAL_MAX_LATERAL_X: float = 0.012


def _round_vec3(vec: tuple[float, float, float] | list[float]) -> list[float]:
    return [round(float(vec[0]), 4), round(float(vec[1]), 4), round(float(vec[2]), 4)]


def _sanitize_coord(value: float, fallback: float = 0.0) -> float:
    fv = float(value)
    return fv if math.isfinite(fv) else fallback


def _clamp_scalar(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def clamp_inside_ellipsoid(
    point: list[float] | tuple[float, float, float],
    bounds: dict[str, tuple[float, float, float]],
    margin_factor: float = ELLIPSOID_MARGIN_TUMOR,
) -> list[float]:
    """Projette un point 3D à l'intérieur d'un ellipsoïde inscrit aux bornes réelles."""
    b_min = bounds["min"]
    b_max = bounds["max"]

    cx = 0.5 * (b_min[0] + b_max[0])
    cy = 0.5 * (b_min[1] + b_max[1])
    cz = 0.5 * (b_min[2] + b_max[2])

    rx = max(0.001, 0.5 * (b_max[0] - b_min[0]) * margin_factor)
    ry = max(0.001, 0.5 * (b_max[1] - b_min[1]) * margin_factor)
    rz = max(0.001, 0.5 * (b_max[2] - b_min[2]) * margin_factor)

    px = _sanitize_coord(point[0], cx)
    py = _sanitize_coord(point[1], cy)
    pz = _sanitize_coord(point[2], cz)

    ux = (px - cx) / rx
    uy = (py - cy) / ry
    uz = (pz - cz) / rz
    norm = math.sqrt(ux * ux + uy * uy + uz * uz)

    if norm > 1.0:
        scale = 0.996 / norm
        px = cx + ux * scale * rx
        py = cy + uy * scale * ry
        pz = cz + uz * scale * rz

    return _round_vec3((px, py, pz))


def clamp_for_node(
    point: list[float] | tuple[float, float, float],
    node: ParenchymalNode,
    margin_factor: float = ELLIPSOID_MARGIN_ANCHOR,
) -> list[float]:
    """Projette strictement un point dans les bornes ellipsoïdales du nœud GLB déclaré."""
    return clamp_inside_ellipsoid(point, NODE_BOUNDS[node], margin_factor=margin_factor)


def enforce_hemisphere_node_consistency(
    hemisphere: Hemisphere,
    node: ParenchymalNode,
    position: list[float],
) -> tuple[Hemisphere, ParenchymalNode]:
    """Garantit la cohérence entre hémisphère déclaré, signe X et nœud Blender."""
    if node == "SM_Cerebrum_L.001":
        if hemisphere == "right":
            return "right", "SM_Cerebrum_R.001"
        if hemisphere not in ("left", "midline", "indeterminate_sagittal", "unknown"):
            return ("left" if position[0] >= 0 else "right"), (
                "SM_Cerebrum_L.001" if position[0] >= 0 else "SM_Cerebrum_R.001"
            )
    if node == "SM_Cerebrum_R.001":
        if hemisphere == "left":
            return "left", "SM_Cerebrum_L.001"
    return hemisphere, node


def _clamp_pituitary_position(point: list[float] | tuple[float, float, float]) -> list[float]:
    sx, sy, sz = SELLAR_ANCHOR
    px = _clamp_scalar(_sanitize_coord(point[0], sx), sx - PITUITARY_MAX_OFFSET, sx + PITUITARY_MAX_OFFSET)
    py = _clamp_scalar(_sanitize_coord(point[1], sy), sy - PITUITARY_MAX_OFFSET, sy + PITUITARY_MAX_OFFSET)
    pz = _clamp_scalar(_sanitize_coord(point[2], sz), sz - PITUITARY_MAX_OFFSET, sz + PITUITARY_MAX_OFFSET)
    return clamp_for_node((px, py, pz), "SM_Brainstem.001", margin_factor=ELLIPSOID_MARGIN_ANCHOR)


def estimate_radius_from_area(mask_area_pct_of_crop: float, tumor_class: DiagnosticClass) -> float:
    """Estime un rayon 3D pédagogique monotone selon sqrt(aire du masque %)."""
    safe_area = max(0.0, min(float(mask_area_pct_of_crop), 36.0))
    if safe_area <= 0.0:
        base = 0.010 if tumor_class == "pituitary" else 0.012
        return _clamp_scalar(base, TUMOR_RADIUS_MIN, TUMOR_RADIUS_MAX)
    radius = 0.007 + 0.0040 * math.sqrt(safe_area)
    if tumor_class == "pituitary":
        radius = min(radius, 0.016)
    return round(_clamp_scalar(radius, TUMOR_RADIUS_MIN, TUMOR_RADIUS_MAX), 4)


def _select_active_tumor_class(spatial: SpatialJSON) -> DiagnosticClass:
    """Détermine la classe tumorale retenue pour la projection lorsqu'au moins un modèle détecte une lésion."""
    if spatial.tumor_class != "notumor":
        return spatial.tumor_class
    if spatial.resnet_class != "notumor":
        return spatial.resnet_class
    return "notumor"


def _compute_projection_quality(
    spatial: SpatialJSON,
    has_tumor: bool,
) -> Literal["unet_estimated", "gradcam_approx", "uncertain_anchor", "none"]:
    if not has_tumor:
        return "none"
    if not spatial.plane_available or spatial.plane == "unknown":
        return "uncertain_anchor"
    if spatial.localization_source in ("unet_0.50", "unet_0.20") and spatial.models_agree:
        return "unet_estimated"
    if spatial.localization_source == "resnet_gradcam_fallback":
        return "gradcam_approx"
    return "uncertain_anchor"


def build_anatomical_hints(
    plane: PlaneClass,
    centroid_xy_norm: list[float] | None,
) -> AnatomicalHints:
    """Applique la convention radiologique française selon le plan de coupe détecté."""
    if plane == "unknown":
        return AnatomicalHints(
            laterality="Indéterminable (plan de coupe inconnu)",
            axis_position="Indéterminable (classificateur de plan BRISC absent)",
            plane_warning=(
                "Le modèle plane_resnet50_best.pt est absent : aucune latéralité "
                "ni orientation antéro-postérieure ne peut être déduite de façon fiable."
            ),
        )

    cx, cy = (centroid_xy_norm[0], centroid_xy_norm[1]) if centroid_xy_norm else (0.5, 0.5)
    cx = _clamp_scalar(float(cx), 0.0, 1.0)
    cy = _clamp_scalar(float(cy), 0.0, 1.0)

    if plane == "axial":
        if cx < 0.45:
            laterality = "Hémisphère droit (-X, convention radiologique)"
        elif cx > 0.55:
            laterality = "Hémisphère gauche (+X, convention radiologique)"
        else:
            laterality = "Ligne médiane / région paramédiane"

        if cy < 0.40:
            axis_position = "Antérieur / lobe frontal (+Z)"
        elif cy > 0.60:
            axis_position = "Postérieur / lobe occipital ou cervelet (-Z)"
        else:
            axis_position = "Région centrale / pariéto-temporale"
        return AnatomicalHints(laterality=laterality, axis_position=axis_position)

    if plane == "coronal":
        if cx < 0.45:
            laterality = "Hémisphère droit (-X, convention radiologique)"
        elif cx > 0.55:
            laterality = "Hémisphère gauche (+X, convention radiologique)"
        else:
            laterality = "Ligne médiane / région paramédiane"

        if cy < 0.40:
            axis_position = "Supérieur / pariétal-frontal (+Y)"
        elif cy > 0.60:
            axis_position = "Inférieur / base ou fosse postérieure (-Y)"
        else:
            axis_position = "Région centrale / temporo-insulaire"
        return AnatomicalHints(laterality=laterality, axis_position=axis_position)

    # Plan sagittal : latéralité indéterminable sur une coupe unique
    laterality = "Indéterminable sur une coupe sagittale unique"
    if cy < 0.40:
        axis_position = "Supérieur / convexité (+Y)"
    elif cy > 0.60:
        axis_position = "Inférieur / base du crâne ou tronc (-Y)"
    else:
        axis_position = "Région centrale"
    sagittal_warning = (
        "Attention : l'orientation antéro-postérieure selon Z sur une coupe sagittale "
        "unique dépend du sens d'acquisition (nez à gauche vs nez à droite)."
    )
    return AnatomicalHints(
        laterality=laterality,
        axis_position=axis_position,
        sagittal_warning=sagittal_warning,
    )


def _infer_region_and_structures(
    tumor_class: DiagnosticClass,
    plane: PlaneClass,
    hemisphere: Hemisphere,
    pos: list[float],
) -> tuple[str, list[NearbyStructure]]:
    _, py, pz = pos

    if tumor_class == "pituitary":
        return (
            "Région hypophysaire (selle turcique)",
            [
                NearbyStructure(
                    name="Chiasma optique",
                    mesh_node="SM_Brainstem.001",
                    anchor_3d_meters=clamp_for_node([0.0, -0.015, 0.022], "SM_Brainstem.001"),
                    role="Croisement des voies visuelles ; une compression suprasellaire peut provoquer une hémianopsie bitemporale.",
                    relation="Juste au-dessus et en avant (suprasellaire)",
                ),
                NearbyStructure(
                    name="Hypothalamus",
                    mesh_node="SM_Brainstem.001",
                    anchor_3d_meters=clamp_for_node([0.0, -0.010, 0.010], "SM_Brainstem.001"),
                    role="Régulation endocrinienne, thermique, circadienne et végétative.",
                    relation="Supérieur / postérieur à la tige pituitaire",
                ),
                NearbyStructure(
                    name="Tronc cérébral (mésencéphale / pont)",
                    mesh_node="SM_Brainstem.001",
                    anchor_3d_meters=clamp_for_node([0.0, -0.036, -0.008], "SM_Brainstem.001"),
                    role="Relais des faisceaux moteurs, sensitifs et des noyaux des nerfs crâniens.",
                    relation="Postérieur et inférieur à la selle turcique",
                ),
                NearbyStructure(
                    name="Lobe frontal basal gauche (gyrus orbitaire)",
                    mesh_node="SM_Cerebrum_L.001",
                    anchor_3d_meters=clamp_for_node([0.012, -0.018, 0.036], "SM_Cerebrum_L.001"),
                    role="Fonctions olfactives et modulation comportementale orbitofrontale.",
                    relation="Antéro-supérieur à la loge sellaire",
                ),
            ],
        )

    if plane == "unknown":
        return (
            f"Localisation indéterminée — plan inconnu ({CLASS_LABELS_FR[tumor_class]})",
            [],
        )

    side_label = {
        "right": "droit",
        "left": "gauche",
        "midline": "médian",
        "indeterminate_sagittal": "(latéralité indéterminable en sagittal)",
        "unknown": "(latéralité inconnue)",
    }[hemisphere]
    side_sign = -1.0 if hemisphere == "right" else 1.0
    cortex_node: ParenchymalNode = "SM_Cerebrum_R.001" if hemisphere == "right" else "SM_Cerebrum_L.001"

    # Cervelet / fosse postérieure
    if py < -0.015 and pz < -0.012:
        region = (
            f"Fosse postérieure / Cervelet {side_label}"
            if hemisphere in ("right", "left")
            else "Fosse postérieure / Cervelet"
        )
        structures = [
            NearbyStructure(
                name="Cervelet",
                mesh_node="SM_Cerebellum.001",
                anchor_3d_meters=clamp_for_node(
                    [0.016 * side_sign if hemisphere in ("left", "right") else 0.0, -0.032, -0.038],
                    "SM_Cerebellum.001",
                ),
                role="Coordination motrice, équilibre postural et apprentissage moteur.",
                relation="Structure directement concernée",
            ),
            NearbyStructure(
                name="Tronc cérébral (pont / bulbe)",
                mesh_node="SM_Brainstem.001",
                anchor_3d_meters=clamp_for_node([0.0, -0.038, -0.008], "SM_Brainstem.001"),
                role="Voies vitales cardio-respiratoires et conduction cortico-spinale.",
                relation="Antérieur à la fosse cérébelleuse",
            ),
            NearbyStructure(
                name=f"Lobe occipital {side_label}" if hemisphere in ("right", "left") else "Cortex occipital",
                mesh_node=cortex_node,
                anchor_3d_meters=clamp_for_node(
                    [0.022 * side_sign if hemisphere in ("left", "right") else 0.012, 0.006, -0.068],
                    cortex_node,
                ),
                role="Traitement primaire et associatif de la vision.",
                relation="Supérieur (au-dessus de la tente du cervelet)",
            ),
        ]
        return region, structures

    # Tronc cérébral
    if py < -0.020 and pz >= -0.012:
        return (
            "Tronc cérébral / base centrale",
            [
                NearbyStructure(
                    name="Tronc cérébral",
                    mesh_node="SM_Brainstem.001",
                    anchor_3d_meters=clamp_for_node([0.0, -0.039, 0.004], "SM_Brainstem.001"),
                    role="Passage obligé des fibres motrices/sensitives et contrôle autonome vital.",
                    relation="Structure centrale adjacente",
                ),
                NearbyStructure(
                    name="Cervelet",
                    mesh_node="SM_Cerebellum.001",
                    anchor_3d_meters=clamp_for_node([0.0, -0.032, -0.038], "SM_Cerebellum.001"),
                    role="Coordination motrice et stabilité posturale.",
                    relation="Postérieur au tronc cérébral",
                ),
                NearbyStructure(
                    name="Région hypophysaire",
                    mesh_node="SM_Brainstem.001",
                    anchor_3d_meters=clamp_for_node([0.0, -0.024, 0.015], "SM_Brainstem.001"),
                    role="Contrôle endocrinien central via l'axe hypothalamo-hypophysaire.",
                    relation="Antéro-supérieure",
                ),
            ],
        )

    prefix = "Convexité méningée — " if tumor_class == "meningioma" else ""
    if pz > 0.022:
        lobe_name = "Lobe frontal"
        structures = [
            NearbyStructure(
                name=f"Cortex moteur frontal {side_label}" if hemisphere in ("right", "left") else "Cortex moteur frontal",
                mesh_node=cortex_node,
                anchor_3d_meters=clamp_for_node(
                    [0.036 * side_sign if hemisphere in ("left", "right") else 0.012, 0.038, 0.008],
                    cortex_node,
                ),
                role="Commande motrice volontaire de l'hémicorps controlatéral.",
                relation="Postérieur / supérieur dans le lobe frontal",
            ),
            NearbyStructure(
                name="Cortex préfrontal",
                mesh_node=cortex_node,
                anchor_3d_meters=clamp_for_node(
                    [0.028 * side_sign if hemisphere in ("left", "right") else 0.008, 0.022, 0.062],
                    cortex_node,
                ),
                role="Fonctions exécutives, planification, attention et prise de décision.",
                relation="Antérieur / médial",
            ),
            NearbyStructure(
                name="Aire motrice du langage (Broca)" if hemisphere == "left" else "Cortex prémoteur latéral",
                mesh_node=cortex_node,
                anchor_3d_meters=clamp_for_node(
                    [0.050 * side_sign if hemisphere in ("left", "right") else 0.018, 0.008, 0.032],
                    cortex_node,
                ),
                role="Production articulée du langage (hémisphère dominant gauche)."
                if hemisphere == "left"
                else "Planification et coordination des séquences motrices.",
                relation="Latéro-inférieur",
            ),
        ]
    elif pz < -0.028:
        lobe_name = "Lobe occipital"
        structures = [
            NearbyStructure(
                name="Cortex visuel primaire (aire V1)",
                mesh_node=cortex_node,
                anchor_3d_meters=clamp_for_node(
                    [0.018 * side_sign if hemisphere in ("left", "right") else 0.008, 0.008, -0.072],
                    cortex_node,
                ),
                role="Intégration corticale primaire des signaux rétiniens.",
                relation="Postéro-médial",
            ),
            NearbyStructure(
                name="Lobe pariétal postérieur",
                mesh_node=cortex_node,
                anchor_3d_meters=clamp_for_node(
                    [0.034 * side_sign if hemisphere in ("left", "right") else 0.012, 0.036, -0.034],
                    cortex_node,
                ),
                role="Intégration visuo-spatiale et représentation du schéma corporel.",
                relation="Supéro-antérieur",
            ),
            NearbyStructure(
                name="Cervelet",
                mesh_node="SM_Cerebellum.001",
                anchor_3d_meters=clamp_for_node(
                    [0.020 * side_sign if hemisphere in ("left", "right") else 0.0, -0.030, -0.042],
                    "SM_Cerebellum.001",
                ),
                role="Équilibre, posture et coordination motrice fine.",
                relation="Inférieur (sous la tente du cervelet)",
            ),
        ]
    elif py < 0.002:
        lobe_name = "Lobe temporal"
        structures = [
            NearbyStructure(
                name="Région hippocampique / limbique",
                mesh_node=cortex_node,
                anchor_3d_meters=clamp_for_node(
                    [0.024 * side_sign if hemisphere in ("left", "right") else 0.010, -0.010, -0.004],
                    cortex_node,
                ),
                role="Consolidation de la mémoire épisodique et navigation spatiale.",
                relation="Médial / profond",
            ),
            NearbyStructure(
                name="Aire de Wernicke (langage)" if hemisphere == "left" else "Cortex auditif associatif",
                mesh_node=cortex_node,
                anchor_3d_meters=clamp_for_node(
                    [0.052 * side_sign if hemisphere in ("left", "right") else 0.018, 0.004, -0.020],
                    cortex_node,
                ),
                role="Compréhension du langage parlé et écrit."
                if hemisphere == "left"
                else "Analyse auditive complexe et prosodie.",
                relation="Latéro-postérieur",
            ),
            NearbyStructure(
                name="Tronc cérébral",
                mesh_node="SM_Brainstem.001",
                anchor_3d_meters=clamp_for_node([0.0, -0.035, 0.004], "SM_Brainstem.001"),
                role="Relais vital des voies motrices, sensitives et autonomes.",
                relation="Inféro-médial",
            ),
        ]
    else:
        lobe_name = "Lobe pariétal"
        structures = [
            NearbyStructure(
                name="Cortex somatosensoriel primaire",
                mesh_node=cortex_node,
                anchor_3d_meters=clamp_for_node(
                    [0.038 * side_sign if hemisphere in ("left", "right") else 0.012, 0.042, -0.008],
                    cortex_node,
                ),
                role="Perception tactile, proprioceptive et thermique controlatérale.",
                relation="Antéro-supérieur",
            ),
            NearbyStructure(
                name="Cortex moteur primaire",
                mesh_node=cortex_node,
                anchor_3d_meters=clamp_for_node(
                    [0.036 * side_sign if hemisphere in ("left", "right") else 0.012, 0.040, 0.010],
                    cortex_node,
                ),
                role="Exécution de la motricité volontaire.",
                relation="Antérieur (en avant du sillon central)",
            ),
            NearbyStructure(
                name="Carrefour pariéto-occipital",
                mesh_node=cortex_node,
                anchor_3d_meters=clamp_for_node(
                    [0.030 * side_sign if hemisphere in ("left", "right") else 0.010, 0.022, -0.048],
                    cortex_node,
                ),
                role="Intégration multisensorielle et coordination œil-main.",
                relation="Postéro-inférieur",
            ),
        ]

    if hemisphere in ("right", "left"):
        region = f"{prefix}{lobe_name} {side_label}"
    elif hemisphere == "midline":
        region = f"{prefix}{lobe_name} médian / paramédian"
    else:
        region = f"{prefix}{lobe_name} (plan sagittal, latéralité indéterminable)"

    if tumor_class == "meningioma":
        structures.append(
            NearbyStructure(
                name="Enveloppes méningées / faux du cerveau",
                mesh_node=cortex_node,
                anchor_3d_meters=clamp_for_node(
                    [0.012 * side_sign if hemisphere in ("left", "right") else 0.0, 0.048, pz * 0.7],
                    cortex_node,
                ),
                role="Protection mécanique du parenchyme et drainage veineux dural.",
                relation="Interface corticale superficielle (extra-axiale)",
            )
        )

    if plane == "sagittal" and len(structures) > 4:
        structures = structures[:4]
    return region, structures


def _build_uncertainty_note(spatial: SpatialJSON) -> str:
    notes = [
        "Estimation anatomique pédagogique depuis une coupe 2D unique (pas une reconstruction volumétrique 3D réelle)."
    ]
    if not spatial.plane_available or spatial.plane == "unknown":
        notes.append(
            "Plan de coupe inconnu (plane_resnet50_best.pt absent) : aucune interprétation "
            "latérale ou antéro-postérieure ne doit être tirée."
        )
    elif spatial.plane == "sagittal":
        notes.append(
            "Latéralité gauche/droite indéterminable en sagittal unique et orientation "
            "antéro-postérieure dépendante du sens d'acquisition."
        )
    if spatial.localization_source == "resnet_gradcam_fallback":
        notes.append(
            "Localisation approximative issue du repli Grad-CAM ResNet50 "
            "(un Grad-CAM n'est pas un masque de segmentation)."
        )
    elif spatial.localization_source == "none" and spatial.localization_trigger != "none":
        notes.append("Aucun masque tumoral fiable extrait : marqueur 3D purement indicatif.")
    if not spatial.models_agree:
        notes.append(
            "Désaccord entre ViT-Base et ResNet50 : revue humaine experte indispensable."
        )
    return " ".join(notes)[:600]


def map_spatial_to_3d_local(
    spatial: SpatialJSON,
    fallback_reason: str | None = None,
) -> AnatomyAnnotation3D:
    """Cartographie déterministe hors ligne faisant autorité sur la géométrie 3D."""
    active_class = _select_active_tumor_class(spatial)
    plane = spatial.plane
    plane_fr = PLANE_LABELS_FR.get(plane, plane)
    class_fr = CLASS_LABELS_FR.get(active_class, active_class)

    # Aucune tumeur détectée par aucun des deux modèles
    if active_class == "notumor":
        summary = (
            f"Sur cette coupe ({plane_fr.lower()}), les deux architectures ViT-Base "
            f"({spatial.vit_confidence * 100:.1f} %) et ResNet50 ({spatial.resnet_confidence * 100:.1f} %) "
            "concordent sur l'absence de masse détectée. Aucun marqueur tumoral 3D n'est affiché."
        )
        return AnatomyAnnotation3D(
            has_tumor=False,
            primary_region="Aucune lésion tumorale détectée",
            hemisphere="unknown" if plane == "unknown" else ("indeterminate_sagittal" if plane == "sagittal" else "midline"),
            target_mesh_node="SM_Cerebrum_L.001",
            position_3d_meters=[0.0, 0.0, 0.0],
            radius_meters=TUMOR_RADIUS_MIN,
            uncertainty_note=(
                "Estimation issue d'une coupe 2D unique ; une classification saine sur une "
                "seule coupe n'exclut pas une lésion située sur un autre niveau."
            ),
            nearby_structures=[],
            pedagogical_summary_fr=summary,
            llm_source="local_fallback",
            fallback_reason=fallback_reason,
            projection_quality="none",
            geometry_authoritative=True,
        )

    cx, cy = (spatial.centroid_xy_norm[0], spatial.centroid_xy_norm[1]) if spatial.centroid_xy_norm else (0.5, 0.5)
    cx = _clamp_scalar(float(cx), 0.0, 1.0)
    cy = _clamp_scalar(float(cy), 0.0, 1.0)

    if active_class == "pituitary":
        hemisphere: Hemisphere = "midline"
        target_node: ParenchymalNode = "SM_Brainstem.001"
        raw_pos = [
            SELLAR_ANCHOR[0] + (cx - 0.5) * 0.008 if plane in ("axial", "coronal") else 0.0,
            SELLAR_ANCHOR[1] + (0.5 - cy) * 0.006 if plane != "unknown" else SELLAR_ANCHOR[1],
            SELLAR_ANCHOR[2] + (0.5 - cx) * 0.006 if plane == "sagittal" else SELLAR_ANCHOR[2],
        ]
        clamped_pos = _clamp_pituitary_position(raw_pos)
    elif plane == "unknown":
        hemisphere = "unknown"
        target_node = "SM_Cerebrum_L.001"
        clamped_pos = [0.0009, -0.0066, 0.0003]
    elif plane == "sagittal":
        hemisphere = "indeterminate_sagittal"
        py = (0.5 - cy) * 0.092 + (0.012 if active_class == "meningioma" else 0.004)
        pz = (0.5 - cx) * 0.136
        if py < -0.015 and pz < -0.012 and active_class == "glioma":
            target_node = "SM_Cerebellum.001"
            clamped_pos = clamp_for_node([0.0, py, pz], "SM_Cerebellum.001", ELLIPSOID_MARGIN_TUMOR)
        elif py < -0.020 and pz >= -0.012 and active_class == "glioma":
            target_node = "SM_Brainstem.001"
            clamped_pos = clamp_for_node([0.0, py, pz], "SM_Brainstem.001", ELLIPSOID_MARGIN_TUMOR)
        else:
            target_node = "SM_Cerebrum_L.001"
            clamped_pos = clamp_inside_ellipsoid([0.0, py, pz], GLOBAL_BRAIN_BOUNDS, ELLIPSOID_MARGIN_TUMOR)
    else:
        if cx < 0.45:
            hemisphere = "right"
            target_node = "SM_Cerebrum_R.001"
        elif cx > 0.55:
            hemisphere = "left"
            target_node = "SM_Cerebrum_L.001"
        else:
            hemisphere = "midline"
            target_node = "SM_Cerebrum_L.001" if cx >= 0.5 else "SM_Cerebrum_R.001"

        px = (cx - 0.5) * 0.116
        if plane == "axial":
            pz = (0.5 - cy) * 0.146
            py = 0.028 if active_class == "meningioma" else 0.014
            if cy > 0.72 and abs(cx - 0.5) < 0.24 and active_class == "glioma":
                target_node = "SM_Cerebellum.001"
                py = -0.031
                pz = -0.038
        else:
            py = (0.5 - cy) * 0.094 + (0.014 if active_class == "meningioma" else 0.005)
            pz = 0.024 if active_class == "meningioma" else 0.012
            if cy > 0.72 and abs(cx - 0.5) < 0.22 and active_class == "glioma":
                target_node = "SM_Cerebellum.001"
                pz = -0.036

        if hemisphere == "midline" and target_node in ("SM_Cerebrum_L.001", "SM_Cerebrum_R.001"):
            clamped_pos = clamp_inside_ellipsoid([px, py, pz], GLOBAL_BRAIN_BOUNDS, ELLIPSOID_MARGIN_TUMOR)
        else:
            clamped_pos = clamp_for_node([px, py, pz], target_node, ELLIPSOID_MARGIN_TUMOR)

    hemisphere, target_node = enforce_hemisphere_node_consistency(hemisphere, target_node, clamped_pos)
    radius = estimate_radius_from_area(spatial.mask_area_pct_of_crop, active_class)
    primary_region, nearby = _infer_region_and_structures(active_class, plane, hemisphere, clamped_pos)
    uncertainty_note = _build_uncertainty_note(spatial)
    projection_quality = _compute_projection_quality(spatial, has_tumor=True)

    loc_label = {
        "unet_0.50": "segmentation U-Net (seuil 0,50)",
        "unet_0.20": "segmentation U-Net élargie (seuil 0,20)",
        "resnet_gradcam_fallback": "repli Grad-CAM ResNet50 (approximatif, ≠ segmentation)",
        "none": "absence de masque tumoral fiable",
    }[spatial.localization_source]

    trigger_note = {
        "both_tumor": "les deux modèles prédisent une lésion tumorale",
        "vit_only": f"seul ViT-Base prédit une lésion ({CLASS_LABELS_FR[spatial.tumor_class]}) ; ResNet50 classe Sain",
        "resnet_only": f"seul ResNet50 prédit une lésion ({CLASS_LABELS_FR[spatial.resnet_class]}) ; ViT-Base classe Sain",
        "none": "",
    }[spatial.localization_trigger]

    plane_text = (
        f"coupe {plane_fr.lower()} (confiance {spatial.plane_confidence * 100:.1f} %)"
        if spatial.plane_available and plane != "unknown"
        else "coupe de plan inconnu (classificateur BRISC absent)"
    )

    summary = (
        f"Sur cette {plane_text}, le profil retenu pour l'inspection est compatible avec un "
        f"{class_fr.lower()} ({trigger_note}). "
        f"Source spatiale : {loc_label} ({spatial.mask_area_pct_of_crop:.2f} % de la zone recadrée), "
        f"projection pédagogique « {primary_region} » (rayon estimé {radius * 1000:.1f} mm). "
        "Représentation strictement académique, non diagnostique."
    )

    return AnatomyAnnotation3D(
        has_tumor=True,
        primary_region=primary_region,
        hemisphere=hemisphere,
        target_mesh_node=target_node,
        position_3d_meters=clamped_pos,
        radius_meters=radius,
        uncertainty_note=uncertainty_note,
        nearby_structures=nearby,
        pedagogical_summary_fr=summary,
        llm_source="local_fallback",
        fallback_reason=fallback_reason,
        projection_quality=projection_quality,
        geometry_authoritative=True,
    )


def validate_and_clamp_annotation(
    draft: LLMAnatomyDraft,
    spatial: SpatialJSON,
    llm_source: LLMSource,
    fallback_reason: str | None = None,
) -> AnatomyAnnotation3D:
    """
    Architecture déterministe-first : la géométrie, l'hémisphère, le nœud GLB, le rayon
    et les bornes spatiales restent sous contrôle du moteur déterministe.
    Le LLM enrichit uniquement les descriptions pédagogiques et les structures voisines
    (strictement bornées dans le nœud GLB qu'elles prétendent représenter).
    """
    base = map_spatial_to_3d_local(spatial, fallback_reason=fallback_reason)
    if not base.has_tumor:
        return base.model_copy(
            update={
                "pedagogical_summary_fr": draft.pedagogical_summary_fr.strip() or base.pedagogical_summary_fr,
                "uncertainty_note": draft.uncertainty_note.strip()[:600] or base.uncertainty_note,
                "llm_source": llm_source,
                "fallback_reason": fallback_reason,
            }
        )

    # Le moteur déterministe fait autorité sur la géométrie dès que le plan est inconnu
    # ou en désaccord / repli. Même en accord, les bornes par nœud restent imposées.
    sanitized_nearby: list[NearbyStructure] = []
    if spatial.plane != "unknown":
        for item in draft.nearby_structures[:5]:
            node: ParenchymalNode = (
                item.mesh_node if item.mesh_node in PARENCHYMAL_NODES else base.target_mesh_node
            )
            anchor = clamp_for_node(item.anchor_3d_meters, node, ELLIPSOID_MARGIN_ANCHOR)
            # En plan sagittal, maintenir une faible déviation latérale sur les structures médianes
            if spatial.plane == "sagittal" and node in ("SM_Cerebrum_L.001", "SM_Cerebrum_R.001"):
                anchor[0] = round(_clamp_scalar(anchor[0], -SAGITTAL_MAX_LATERAL_X, SAGITTAL_MAX_LATERAL_X), 4)
            sanitized_nearby.append(
                NearbyStructure(
                    name=item.name.strip(),
                    mesh_node=node,
                    anchor_3d_meters=anchor,
                    role=item.role.strip(),
                    relation=item.relation.strip(),
                )
            )

    if not sanitized_nearby:
        sanitized_nearby = base.nearby_structures

    uncertainty_note = draft.uncertainty_note.strip()
    if spatial.plane == "unknown" and "inconnu" not in uncertainty_note.lower():
        uncertainty_note = f"{uncertainty_note} {_build_uncertainty_note(spatial)}"
    elif spatial.plane == "sagittal" and "sagittal" not in uncertainty_note.lower():
        uncertainty_note = f"{uncertainty_note} {_build_uncertainty_note(spatial)}"
    if spatial.localization_source == "resnet_gradcam_fallback" and "grad-cam" not in uncertainty_note.lower():
        uncertainty_note = (
            f"{uncertainty_note} Localisation issue du repli Grad-CAM ResNet50 "
            "(≠ masque de segmentation)."
        )
    if not spatial.models_agree and "désaccord" not in uncertainty_note.lower():
        uncertainty_note = (
            f"{uncertainty_note} Désaccord ViT-Base / ResNet50 : revue humaine recommandée."
        )

    primary_region = base.primary_region
    if spatial.plane != "unknown" and draft.primary_region.strip():
        primary_region = draft.primary_region.strip()[:160]

    return AnatomyAnnotation3D(
        has_tumor=base.has_tumor,
        primary_region=primary_region,
        hemisphere=base.hemisphere,
        target_mesh_node=base.target_mesh_node,
        position_3d_meters=base.position_3d_meters,
        radius_meters=base.radius_meters,
        uncertainty_note=uncertainty_note[:600],
        nearby_structures=sanitized_nearby,
        pedagogical_summary_fr=draft.pedagogical_summary_fr.strip()[:1400] or base.pedagogical_summary_fr,
        llm_source=llm_source,
        fallback_reason=fallback_reason,
        projection_quality=base.projection_quality,
        geometry_authoritative=True,
    )


def get_glb_metadata() -> dict[str, Any]:
    """Expose les bornes métriques exactes pour diagnostic et tests automatisés."""
    return {
        "global_bounds": GLOBAL_BRAIN_BOUNDS,
        "node_bounds": NODE_BOUNDS,
        "parenchymal_nodes": list(PARENCHYMAL_NODES),
        "vascular_nodes": list(VASCULAR_NODES),
        "all_nodes": list(ALL_GLB_NODES),
        "sellar_anchor": list(SELLAR_ANCHOR),
    }
