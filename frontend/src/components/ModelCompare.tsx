import { useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Box,
  CheckCircle2,
  Clock,
  Eye,
  Info,
  SlidersHorizontal,
} from "lucide-react";
import { toPngDataUrl } from "../api";
import {
  CLASS_LABELS_FR,
  DIAGNOSTIC_CLASSES,
  LOCALIZATION_LABELS_FR,
  PLANE_LABELS_FR,
  type CalibratedThresholds,
  type DiagnosticClass,
  type LocalizationSource,
  type ModelPred,
  type PlaneClass,
} from "../types";

interface ModelCompareProps {
  vit: ModelPred;
  croppedImageB64: string;
  unetMaskB64: string | null;
  localizationSource: LocalizationSource;
  maskAreaPct: number;
  plane: PlaneClass;
  planeAvailable: boolean;
  planeConfidence: number;
  needsReview: boolean;
  reviewReasons?: string[];
  groundTruth: DiagnosticClass | null;
  blindMode: boolean;
  revealTruth: boolean;
  thresholds: CalibratedThresholds;
  onOpenAddon3D: () => void;
}

function formatPct(value: number): string {
  return `${(value * 100).toFixed(1)} %`;
}

function formatThr(value: number): string {
  return value.toFixed(4).replace(".", ",");
}

export function ModelCompare({
  vit,
  croppedImageB64,
  unetMaskB64,
  localizationSource,
  maskAreaPct,
  plane,
  planeAvailable,
  planeConfidence,
  needsReview,
  reviewReasons = [],
  groundTruth,
  blindMode,
  revealTruth,
  thresholds,
  onOpenAddon3D,
}: ModelCompareProps) {
  const [vitThreshold, setVitThreshold] = useState<number>(thresholds.vit);
  const [showOverlay, setShowOverlay] = useState<boolean>(true);

  useEffect(() => {
    setVitThreshold(thresholds.vit);
  }, [thresholds.vit]);

  const vitPositive = vit.p_tumor >= vitThreshold;
  const isHealthy = vit.predicted_class === "notumor";
  const showTruth = groundTruth !== null && (!blindMode || revealTruth);
  const matchesTruth = showTruth && groundTruth === vit.predicted_class;
  const isFallback = localizationSource === "vit_gradcam_fallback";

  return (
    <section
      className="panel-card cls-primary-panel"
      aria-label="Classification principale ViT-Base BRISC 2025"
    >
      {/* En-tête verdict principal */}
      <div className="cls-hero-card">
        <div className="cls-hero-main">
          <div className="cls-eyebrow">
            <span>Résultat principal · Classification 4 classes</span>
            <span className="latency-chip tabular">
              <Clock size={12} aria-hidden="true" />
              {vit.latency_ms.toFixed(0)} ms
            </span>
          </div>
          <div className="cls-verdict-row">
            <h3 className="cls-verdict-title">
              {CLASS_LABELS_FR[vit.predicted_class]}
            </h3>
            <span
              className={`cls-verdict-score tabular ${
                isHealthy ? "verdict-ok" : "verdict-tumor"
              }`}
            >
              {formatPct(vit.confidence)}
            </span>
          </div>
          <div className="status-pill-group">
            {isHealthy ? (
              <span className="status-chip chip-ok">
                <CheckCircle2 size={14} aria-hidden="true" />
                Aucune tumeur prédite
              </span>
            ) : (
              <span className="status-chip chip-danger">
                <AlertTriangle size={14} aria-hidden="true" />
                Suspicion tumorale ({CLASS_LABELS_FR[vit.predicted_class]})
              </span>
            )}
            <span className="status-chip chip-muted">
              ViT-Base · BRISC 2025 (85,8 M params)
            </span>
            {showTruth && (
              <span className={`status-chip ${matchesTruth ? "chip-ok" : "chip-warn"}`}>
                Vérité : {CLASS_LABELS_FR[groundTruth]} ({matchesTruth ? "Correct" : "Erreur"})
              </span>
            )}
          </div>
        </div>

        <button
          type="button"
          className="addon-jump-btn"
          onClick={onOpenAddon3D}
        >
          <Box size={15} aria-hidden="true" />
          <div className="addon-jump-copy">
            <strong>Ajout : Orientation &amp; 3D</strong>
            <span>
              {planeAvailable
                ? `Plan ${PLANE_LABELS_FR[plane]} (${formatPct(planeConfidence)})`
                : "Plan inconnu"}
            </span>
          </div>
          <ArrowRight size={15} aria-hidden="true" />
        </button>
      </div>

      {needsReview && reviewReasons.length > 0 && (
        <div className="inline-warn" role="note">
          <AlertTriangle size={15} aria-hidden="true" />
          <span>
            <strong>Revue humaine recommandée :</strong> {reviewReasons.join(" · ")}
          </span>
        </div>
      )}

      {/* Corps principal : Distribution 4 classes + Aperçu IRM */}
      <div className="cls-body-grid">
        <div className="compare-model-card">
          <div className="compare-model-head">
            <div>
              <h4>Probabilités par classe (softmax)</h4>
              <span className="muted-caption">
                Scores bruts non cliniques · 0: Gliome · 1: Méningiome · 2: Hypophyse · 3: Sain
              </span>
            </div>
          </div>

          <div className="prob-bar-list">
            {DIAGNOSTIC_CLASSES.map((cls) => {
              const val = vit.probabilities[cls] ?? 0;
              const isTop = cls === vit.predicted_class;
              const barClass = isTop
                ? isHealthy
                  ? "prob-fill-teal"
                  : needsReview
                    ? "prob-fill-amber"
                    : "prob-fill-teal"
                : "prob-fill-ice";
              return (
                <div key={cls} className="prob-bar-row">
                  <div className="prob-bar-meta">
                    <span className={isTop ? "prob-name-active" : "prob-name"}>
                      {CLASS_LABELS_FR[cls]}
                    </span>
                    <span className="tabular prob-val">{formatPct(val)}</span>
                  </div>
                  <div
                    className="prob-track prob-track-lg"
                    role="progressbar"
                    aria-label={`Probabilité ${CLASS_LABELS_FR[cls]}`}
                    aria-valuenow={Math.round(val * 100)}
                    aria-valuemin={0}
                    aria-valuemax={100}
                  >
                    <div
                      className={`prob-fill ${barClass}`}
                      style={{ width: `${Math.max(2, Math.min(100, val * 100))}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="cls-mri-preview-card">
          <div className="compare-model-head">
            <div>
              <h4>Coupe analysée (224×224)</h4>
              <span className="muted-caption">
                {unetMaskB64
                  ? `${LOCALIZATION_LABELS_FR[localizationSource]} · ${maskAreaPct.toFixed(2)} %`
                  : "Aucun masque superposé"}
              </span>
            </div>
            {unetMaskB64 && (
              <button
                type="button"
                className="btn-link-teal"
                onClick={() => setShowOverlay((v) => !v)}
              >
                <Eye size={13} aria-hidden="true" />
                {showOverlay ? "Masquer" : "Afficher"}
              </button>
            )}
          </div>
          <div className="cls-mri-frame">
            <img
              src={toPngDataUrl(croppedImageB64)}
              alt="Coupe IRM 224x224 analysée par ViT-Base"
              className="cls-mri-img"
            />
            {unetMaskB64 && showOverlay && (
              <img
                src={toPngDataUrl(unetMaskB64)}
                alt={isFallback ? "Repli Grad-CAM ViT" : "Masque de segmentation U-Net"}
                className="cls-mri-overlay"
              />
            )}
          </div>
          {isFallback && (
            <span className="muted-caption">
              Approx. Grad-CAM ViT (≠ masque de segmentation U-Net).
            </span>
          )}
        </div>
      </div>

      {/* Simulateur de triage binaire calibré */}
      <div className="triage-simulator">
        <div className="triage-head">
          <div className="triage-title">
            <SlidersHorizontal size={16} aria-hidden="true" />
            <span>Triage binaire · P(Tumeur) = 1 − P(Sain)</span>
          </div>
          <span
            className={`status-chip ${
              thresholds.validated_on_val_split ? "chip-ok" : "chip-warn"
            }`}
          >
            {thresholds.validated_on_val_split
              ? "Seuil BRISC calibré"
              : "Seuil non validé"}
          </span>
        </div>

        <div className="triage-model-panel">
          <div className="triage-model-head">
            <span className="triage-model-name">
              P(Tumeur) = <strong className="tabular">{formatPct(vit.p_tumor)}</strong>
            </span>
            <span className="threshold-readout tabular">
              Seuil actif : <strong>{formatThr(vitThreshold)}</strong>
            </span>
          </div>

          <div className="preset-row" role="group" aria-label="Préréglages seuil ViT">
            <button
              type="button"
              className={`preset-btn ${
                Math.abs(vitThreshold - thresholds.standard) < 0.001
                  ? "preset-btn-active"
                  : ""
              }`}
              onClick={() => setVitThreshold(thresholds.standard)}
            >
              Standard 0,50
            </button>
            <button
              type="button"
              className={`preset-btn ${
                Math.abs(vitThreshold - thresholds.vit) < 0.001
                  ? "preset-btn-active"
                  : ""
              }`}
              onClick={() => setVitThreshold(thresholds.vit)}
            >
              Calibré BRISC {formatThr(thresholds.vit)}
            </button>
          </div>

          <div className="slider-wrap">
            <label htmlFor="vit-threshold-slider" className="sr-only">
              Seuil de triage binaire ViT-Base
            </label>
            <input
              id="vit-threshold-slider"
              type="range"
              min={0.05}
              max={0.95}
              step={0.005}
              value={vitThreshold}
              onChange={(event) => setVitThreshold(Number(event.target.value))}
            />
            <div className="slider-scale tabular" aria-hidden="true">
              <span>0,05</span>
              <span>0,50</span>
              <span>0,95</span>
            </div>
          </div>

          <div className="triage-result-box">
            <span className="triage-prob">
              Décision triage binaire (distincte de la classe 4-way)
            </span>
            <span className={`status-chip ${vitPositive ? "chip-danger" : "chip-ok"}`}>
              {vitPositive ? "Alerte tumeur" : "Classé sain"}
            </span>
          </div>
        </div>

        <p className="inline-hint">
          <Info size={13} aria-hidden="true" className="inline-icon" />
          {thresholds.provenance_note}
        </p>
      </div>
    </section>
  );
}
