import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Clock, Info, SlidersHorizontal } from "lucide-react";
import {
  CLASS_LABELS_FR,
  DIAGNOSTIC_CLASSES,
  type CalibratedThresholds,
  type DiagnosticClass,
  type ModelPred,
} from "../types";

interface ModelCompareProps {
  vit: ModelPred;
  resnet: ModelPred;
  agreement: boolean;
  needsReview: boolean;
  reviewReasons?: string[];
  groundTruth: DiagnosticClass | null;
  blindMode: boolean;
  revealTruth: boolean;
  thresholds: CalibratedThresholds;
}

function formatPct(value: number): string {
  return `${(value * 100).toFixed(1)} %`;
}

function formatThr(value: number): string {
  return value.toFixed(4).replace(".", ",");
}

function ModelProbabilityCard({
  title,
  subtitle,
  pred,
  needsReview,
}: {
  title: string;
  subtitle: string;
  pred: ModelPred;
  needsReview: boolean;
}) {
  return (
    <div className="compare-model-card">
      <div className="compare-model-head">
        <div>
          <h4>{title}</h4>
          <span className="muted-caption">{subtitle}</span>
        </div>
        <span className="latency-chip tabular">
          <Clock size={12} aria-hidden="true" />
          {pred.latency_ms.toFixed(0)} ms
        </span>
      </div>

      <div className="compare-winner-row">
        <span className="compare-winner-label">
          Classe 4-way : {CLASS_LABELS_FR[pred.predicted_class]}
        </span>
        <span className="compare-winner-score tabular">
          {formatPct(pred.confidence)}
        </span>
      </div>

      <div className="prob-bar-list">
        {DIAGNOSTIC_CLASSES.map((cls) => {
          const val = pred.probabilities[cls] ?? 0;
          const isTop = cls === pred.predicted_class;
          const barClass = isTop
            ? needsReview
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
                className="prob-track"
                role="progressbar"
                aria-label={`${title} ${CLASS_LABELS_FR[cls]}`}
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
  );
}

export function ModelCompare({
  vit,
  resnet,
  agreement,
  needsReview,
  reviewReasons = [],
  groundTruth,
  blindMode,
  revealTruth,
  thresholds,
}: ModelCompareProps) {
  // Deux seuils STRICTEMENT INDÉPENDANTS : chaque seuil ne s'applique qu'à son propre modèle.
  const [vitThreshold, setVitThreshold] = useState<number>(thresholds.vit);
  const [resnetThreshold, setResnetThreshold] = useState<number>(thresholds.resnet);

  useEffect(() => {
    setVitThreshold(thresholds.vit);
    setResnetThreshold(thresholds.resnet);
  }, [thresholds.vit, thresholds.resnet]);

  const vitPositive = vit.p_tumor >= vitThreshold;
  const resnetPositive = resnet.p_tumor >= resnetThreshold;
  const showTruth = groundTruth !== null && (!blindMode || revealTruth);

  return (
    <section className="panel-card" aria-label="Comparaison ViT-Base et ResNet50">
      <div className="panel-head-row">
        <div>
          <h3>Comparaison ViT-Base vs ResNet50</h3>
          <p className="panel-sub">
            Scores softmax sur les 4 classes diagnostiques (non calibrés cliniquement) et
            latence CPU/GPU par coupe.
          </p>
        </div>
        <div className="status-pill-group">
          {agreement ? (
            <span className="status-chip chip-ok">
              <CheckCircle2 size={14} aria-hidden="true" />
              Accord des modèles
            </span>
          ) : (
            <span className="status-chip chip-warn">
              <AlertTriangle size={14} aria-hidden="true" />
              Désaccord détecté
            </span>
          )}
          {needsReview && (
            <span className="status-chip chip-danger">
              <AlertTriangle size={14} aria-hidden="true" />
              Revue humaine nécessaire
            </span>
          )}
          {showTruth && (
            <span className="status-chip chip-navy">
              Vérité terrain : {CLASS_LABELS_FR[groundTruth]}
            </span>
          )}
        </div>
      </div>

      {reviewReasons.length > 0 && (
        <div className="inline-warn" role="note">
          <AlertTriangle size={15} aria-hidden="true" />
          <span>
            <strong>Motifs de revue humaine :</strong> {reviewReasons.join(" · ")}
          </span>
        </div>
      )}

      <div className="compare-grid">
        <ModelProbabilityCard
          title="ViT-Base"
          subtitle="vit_base_patch16_224 · 85,8 M params"
          pred={vit}
          needsReview={!agreement || vit.confidence < 0.85}
        />
        <ModelProbabilityCard
          title="ResNet50"
          subtitle="resnet50 · 23,5 M params"
          pred={resnet}
          needsReview={!agreement || resnet.confidence < 0.85}
        />
      </div>

      <div className="triage-simulator">
        <div className="triage-head">
          <div className="triage-title">
            <SlidersHorizontal size={16} aria-hidden="true" />
            <span>
              Simulateur de triage binaire indépendant · P(Tumeur) = 1 − P(Sain)
            </span>
          </div>
          <span
            className={`status-chip ${
              thresholds.validated_on_val_split ? "chip-ok" : "chip-warn"
            }`}
          >
            {thresholds.validated_on_val_split
              ? "Seuils validés sur validation"
              : "Seuils non re-validés sur val"}
          </span>
        </div>

        <p className="inline-hint">
          <Info size={13} aria-hidden="true" className="inline-icon" />
          La <strong>classe prédite (4 classes)</strong> ci-dessus est distincte du{" "}
          <strong>triage binaire</strong> ci-dessous. Chaque curseur ne s&apos;applique
          qu&apos;à son propre modèle.
          {thresholds.provenance_note ? ` ${thresholds.provenance_note}` : ""}
        </p>

        <div className="triage-results-grid">
          {/* Contrôle ViT-Base indépendant */}
          <div className="triage-model-panel">
            <div className="triage-model-head">
              <span className="triage-model-name">ViT-Base</span>
              <span className="threshold-readout tabular">
                Seuil ViT : <strong>{formatThr(vitThreshold)}</strong>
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
                Réf. ViT {formatThr(thresholds.vit)}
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
              <span className="triage-prob tabular">
                P(Tumeur) = <strong>{formatPct(vit.p_tumor)}</strong>
              </span>
              <span className={`status-chip ${vitPositive ? "chip-danger" : "chip-ok"}`}>
                {vitPositive ? "Alerte tumeur (ViT)" : "Classé sain (ViT)"}
              </span>
            </div>
            <span className="muted-caption">
              Classe 4-way : {CLASS_LABELS_FR[vit.predicted_class]}
            </span>
          </div>

          {/* Contrôle ResNet50 indépendant */}
          <div className="triage-model-panel">
            <div className="triage-model-head">
              <span className="triage-model-name">ResNet50</span>
              <span className="threshold-readout tabular">
                Seuil ResNet : <strong>{formatThr(resnetThreshold)}</strong>
              </span>
            </div>
            <div className="preset-row" role="group" aria-label="Préréglages seuil ResNet">
              <button
                type="button"
                className={`preset-btn ${
                  Math.abs(resnetThreshold - thresholds.standard) < 0.001
                    ? "preset-btn-active"
                    : ""
                }`}
                onClick={() => setResnetThreshold(thresholds.standard)}
              >
                Standard 0,50
              </button>
              <button
                type="button"
                className={`preset-btn ${
                  Math.abs(resnetThreshold - thresholds.resnet) < 0.001
                    ? "preset-btn-active"
                    : ""
                }`}
                onClick={() => setResnetThreshold(thresholds.resnet)}
              >
                Réf. ResNet {formatThr(thresholds.resnet)}
              </button>
            </div>
            <div className="slider-wrap">
              <label htmlFor="resnet-threshold-slider" className="sr-only">
                Seuil de triage binaire ResNet50
              </label>
              <input
                id="resnet-threshold-slider"
                type="range"
                min={0.05}
                max={0.95}
                step={0.005}
                value={resnetThreshold}
                onChange={(event) => setResnetThreshold(Number(event.target.value))}
              />
              <div className="slider-scale tabular" aria-hidden="true">
                <span>0,05</span>
                <span>0,50</span>
                <span>0,95</span>
              </div>
            </div>
            <div className="triage-result-box">
              <span className="triage-prob tabular">
                P(Tumeur) = <strong>{formatPct(resnet.p_tumor)}</strong>
              </span>
              <span className={`status-chip ${resnetPositive ? "chip-danger" : "chip-ok"}`}>
                {resnetPositive ? "Alerte tumeur (ResNet)" : "Classé sain (ResNet)"}
              </span>
            </div>
            <span className="muted-caption">
              Classe 4-way : {CLASS_LABELS_FR[resnet.predicted_class]}
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}
