export type DiagnosticClass = "glioma" | "meningioma" | "notumor" | "pituitary";
export type PlaneClass = "axial" | "coronal" | "sagittal" | "unknown";
export type AspectOrientation = "horizontal" | "vertical" | "unknown";
export type LocalizationSource =
  | "unet_0.50"
  | "unet_0.20"
  | "resnet_gradcam_fallback"
  | "none";
export type LocalizationTrigger =
  | "both_tumor"
  | "vit_only"
  | "resnet_only"
  | "none";
export type ProjectionQuality =
  | "unet_estimated"
  | "gradcam_approx"
  | "uncertain_anchor"
  | "none";
export type Hemisphere =
  | "right"
  | "left"
  | "midline"
  | "indeterminate_sagittal"
  | "unknown";
export type LLMProvider = "groq" | "gemini" | "local";
export type LLMSource = "groq" | "gemini" | "local_fallback";
export type ParenchymalNode =
  | "SM_Cerebrum_L.001"
  | "SM_Cerebrum_R.001"
  | "SM_Cerebellum.001"
  | "SM_Brainstem.001";

export const DIAGNOSTIC_CLASSES: readonly DiagnosticClass[] = [
  "glioma",
  "meningioma",
  "notumor",
  "pituitary",
] as const;

export const CLASS_LABELS_FR: Record<DiagnosticClass, string> = {
  glioma: "Gliome",
  meningioma: "Méningiome",
  notumor: "Sain (sans tumeur)",
  pituitary: "Adénome hypophysaire",
};

export const PLANE_LABELS_FR: Record<PlaneClass, string> = {
  axial: "Axiale",
  coronal: "Coronale",
  sagittal: "Sagittale",
  unknown: "Inconnu (modèle absent)",
};

export const LOCALIZATION_LABELS_FR: Record<LocalizationSource, string> = {
  "unet_0.50": "U-Net 0,50",
  "unet_0.20": "U-Net 0,20",
  resnet_gradcam_fallback: "Repli Grad-CAM (approx.)",
  none: "Aucun masque",
};

export const PROJECTION_QUALITY_LABELS_FR: Record<ProjectionQuality, string> = {
  unet_estimated: "Projection estimée (masque U-Net 2D)",
  gradcam_approx: "Localisation approximative (Grad-CAM ≠ masque)",
  uncertain_anchor: "Ancrage incertain (plan inconnu / sans masque)",
  none: "Aucun marqueur projeté",
};

export const HEMISPHERE_LABELS_FR: Record<Hemisphere, string> = {
  right: "Hémisphère droit (−X)",
  left: "Hémisphère gauche (+X)",
  midline: "Ligne médiane",
  indeterminate_sagittal: "Indéterminable (sagittal)",
  unknown: "Indéterminé (plan inconnu)",
};

export interface AnatomicalHints {
  laterality: string;
  axis_position: string;
  sagittal_warning?: string | null;
  plane_warning?: string | null;
}

export interface SpatialJSON {
  tumor_class: DiagnosticClass;
  vit_confidence: number;
  resnet_class: DiagnosticClass;
  resnet_confidence: number;
  models_agree: boolean;
  plane: PlaneClass;
  plane_available: boolean;
  plane_confidence: number;
  aspect_orientation: AspectOrientation;
  p_vertical: number | null;
  crop_aspect_ratio_hw: number;
  tumor_detected_in_mask: boolean;
  localization_trigger: LocalizationTrigger;
  localization_reliable: boolean;
  fallback_model_source: "resnet50" | null;
  fallback_target_class: DiagnosticClass | null;
  centroid_xy_norm: number[] | null;
  bbox_xyxy_norm: number[] | null;
  mask_area_pct_of_crop: number;
  localization_source: LocalizationSource;
  anatomical_hints: AnatomicalHints;
}

export interface NearbyStructure {
  name: string;
  mesh_node: ParenchymalNode;
  anchor_3d_meters: [number, number, number];
  role: string;
  relation: string;
}

export interface AnatomyAnnotation3D {
  has_tumor: boolean;
  primary_region: string;
  hemisphere: Hemisphere;
  target_mesh_node: ParenchymalNode;
  position_3d_meters: [number, number, number];
  radius_meters: number;
  uncertainty_note: string;
  nearby_structures: NearbyStructure[];
  pedagogical_summary_fr: string;
  llm_source: LLMSource;
  fallback_reason: string | null;
  projection_quality: ProjectionQuality;
  geometry_authoritative: boolean;
}

export interface ModelPred {
  predicted_class: DiagnosticClass;
  predicted_index: number;
  confidence: number;
  probabilities: Record<DiagnosticClass, number>;
  p_tumor: number;
  latency_ms: number;
}

export interface ModelsLoaded {
  vit_base: boolean;
  resnet50: boolean;
  plane_resnet50: boolean;
  tumor_unet: boolean;
}

export interface LLMProvidersConfigured {
  groq: boolean;
  gemini: boolean;
}

export interface CalibratedThresholds {
  standard: number;
  resnet: number;
  vit: number;
  validated_on_val_split: boolean;
  provenance_note: string;
}

export interface HealthResponse {
  device: string;
  models_loaded: ModelsLoaded;
  brain_glb_available: boolean;
  demo_samples_count: number;
  brisc_metrics: Record<string, unknown> | null;
  llm_providers_configured: LLMProvidersConfigured;
  calibrated_thresholds: CalibratedThresholds;
  preprocessing_parity_note: string;
  missing_artifacts: string[];
}

export interface SampleItem {
  id: string;
  filename: string;
  category: string | null;
  ground_truth: DiagnosticClass | null;
  thumbnail_url: string;
}

export interface SamplesResponse {
  samples: SampleItem[];
  blind_safe: boolean;
}

export interface GroundTruthResponse {
  sample_id: string;
  category: string;
  ground_truth: DiagnosticClass;
}

export interface PredictResponse {
  cache_key: string;
  filename: string;
  source: "upload" | "gallery";
  sample_id: string | null;
  ground_truth: DiagnosticClass | null;
  cropped_image_b64: string;
  unet_mask_b64: string | null;
  agreement: boolean;
  needs_review: boolean;
  review_reasons: string[];
  vit: ModelPred;
  resnet: ModelPred;
  spatial_json: SpatialJSON;
  annotation_3d: AnatomyAnnotation3D;
}

export interface ExplainResponse {
  target_class_index: number;
  target_class_name: DiagnosticClass;
  vit_predicted_class: DiagnosticClass;
  resnet_predicted_class: DiagnosticClass;
  target_matches_vit: boolean;
  target_matches_resnet: boolean;
  resnet_gradcam_b64: string | null;
  vit_gradcam_b64: string | null;
  vit_attention_rollout_b64: string | null;
  rollout_is_class_agnostic: boolean;
  warnings: string[];
}

export interface LocalHistoryEntry {
  timestamp: string;
  filename: string;
  source: "upload" | "gallery";
  vitClass: DiagnosticClass;
  vitConfidence: number;
  resnetClass: DiagnosticClass;
  resnetConfidence: number;
  agreement: boolean;
  plane: PlaneClass;
  localizationSource: LocalizationSource;
  projectionQuality: ProjectionQuality;
}

export type LayerKey =
  | "base"
  | "unet"
  | "resnet_gradcam"
  | "vit_gradcam"
  | "vit_rollout"
  | "compare";

export type BrainLayerId =
  | "cerebrumL"
  | "cerebrumR"
  | "cerebellum"
  | "brainstem"
  | "vascular"
  | "slicePlane"
  | "landmarks";

export type BrainCameraPreset =
  | "reset"
  | "face"
  | "right"
  | "left"
  | "top"
  | "back"
  | "tumor";
