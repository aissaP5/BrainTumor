import { useEffect, useRef, useState } from "react";
import { AlertCircle, Eye, Layers, Loader2, Sparkles } from "lucide-react";
import { toPngDataUrl } from "../api";
import {
  CLASS_LABELS_FR,
  DIAGNOSTIC_CLASSES,
  LOCALIZATION_LABELS_FR,
  type DiagnosticClass,
  type ExplainResponse,
  type LayerKey,
  type LocalizationSource,
} from "../types";

interface Lightbox2DProps {
  croppedImageB64: string;
  unetMaskB64: string | null;
  localizationSource: LocalizationSource;
  fallbackTargetClass?: DiagnosticClass | null;
  maskAreaPct: number;
  explain: ExplainResponse | null;
  explainLoading: boolean;
  explainError: string | null;
  targetClass: number | null;
  onTargetClassChange: (cls: number | null) => void;
  predictedClassLabel: string;
  compact?: boolean;
}

function CompositeCanvas({
  baseB64,
  overlayB64,
  opacity,
  altLabel,
}: {
  baseB64: string;
  overlayB64: string | null;
  opacity: number;
  altLabel: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const baseImgRef = useRef<HTMLImageElement | null>(null);
  const overlayImgRef = useRef<HTMLImageElement | null>(null);
  const [drawTick, setDrawTick] = useState(0);

  useEffect(() => {
    let active = true;
    const img = new Image();
    img.onload = () => {
      if (!active) return;
      baseImgRef.current = img;
      setDrawTick((t) => t + 1);
    };
    img.src = toPngDataUrl(baseB64);
    return () => {
      active = false;
    };
  }, [baseB64]);

  useEffect(() => {
    if (!overlayB64) {
      overlayImgRef.current = null;
      setDrawTick((t) => t + 1);
      return;
    }
    let active = true;
    const img = new Image();
    img.onload = () => {
      if (!active) return;
      overlayImgRef.current = img;
      setDrawTick((t) => t + 1);
    };
    img.src = toPngDataUrl(overlayB64);
    return () => {
      active = false;
    };
  }, [overlayB64]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#0b0f19";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const baseImg = baseImgRef.current;
    if (baseImg) {
      ctx.globalAlpha = 1;
      ctx.drawImage(baseImg, 0, 0, canvas.width, canvas.height);
    }

    const overlayImg = overlayImgRef.current;
    if (overlayImg && opacity > 0) {
      ctx.globalAlpha = Math.max(0, Math.min(1, opacity / 100));
      ctx.drawImage(overlayImg, 0, 0, canvas.width, canvas.height);
      ctx.globalAlpha = 1;
    }
  }, [opacity, drawTick]);

  return (
    <canvas
      ref={canvasRef}
      width={224}
      height={224}
      className="lightbox-canvas"
      role="img"
      aria-label={altLabel}
    />
  );
}

const LAYER_OPTIONS: Array<{ key: LayerKey; label: string }> = [
  { key: "base", label: "IRM recadrée (224×224)" },
  { key: "unet", label: "Localisation / Masque" },
  { key: "resnet_gradcam", label: "Grad-CAM (ResNet50)" },
  { key: "vit_gradcam", label: "Token Grad-CAM (ViT)" },
  { key: "vit_rollout", label: "Attention Rollout" },
  { key: "compare", label: "Vue comparée (3)" },
];

export function Lightbox2D({
  croppedImageB64,
  unetMaskB64,
  localizationSource,
  fallbackTargetClass = null,
  maskAreaPct,
  explain,
  explainLoading,
  explainError,
  targetClass,
  onTargetClassChange,
  predictedClassLabel,
  compact = false,
}: Lightbox2DProps) {
  const [activeLayer, setActiveLayer] = useState<LayerKey>("unet");
  const [opacity, setOpacity] = useState<number>(72);

  const isFallbackMask = localizationSource === "resnet_gradcam_fallback";

  const activeOverlay = (() => {
    if (activeLayer === "base") return null;
    if (activeLayer === "unet") return unetMaskB64;
    if (activeLayer === "resnet_gradcam") return explain?.resnet_gradcam_b64 ?? null;
    if (activeLayer === "vit_gradcam") return explain?.vit_gradcam_b64 ?? null;
    if (activeLayer === "vit_rollout") return explain?.vit_attention_rollout_b64 ?? null;
    return null;
  })();

  const layerNeedsExplain =
    activeLayer === "resnet_gradcam" ||
    activeLayer === "vit_gradcam" ||
    activeLayer === "vit_rollout" ||
    activeLayer === "compare";

  const targetMismatchVit = Boolean(explain && !explain.target_matches_vit);
  const targetMismatchResnet = Boolean(explain && !explain.target_matches_resnet);

  return (
    <section
      className={`panel-card lightbox-panel ${compact ? "lightbox-compact" : ""}`}
      aria-label="Inspection 2D et explicabilité"
    >
      <div className="panel-head-row">
        <div>
          <h3>
            <Layers size={16} aria-hidden="true" className="inline-icon" />
            Inspection 2D &amp; Explicabilité
          </h3>
          <p className="panel-sub">
            Superposition sur la coupe 224×224. Distinction explicite entre masque U-Net et
            carte d&apos;attention Grad-CAM (Grad-CAM ≠ masque de segmentation).
          </p>
        </div>

        <div className="lightbox-meta-badges">
          <span
            className={`status-chip ${
              localizationSource === "none"
                ? "chip-muted"
                : isFallbackMask
                  ? "chip-warn"
                  : "chip-ok"
            }`}
          >
            {LOCALIZATION_LABELS_FR[localizationSource]}
            {maskAreaPct > 0 ? ` · ${maskAreaPct.toFixed(2)} %` : ""}
          </span>
          {activeLayer === "vit_rollout" && (
            <span className="status-chip chip-navy">Indépendant de la classe</span>
          )}
          {layerNeedsExplain && targetMismatchVit && (
            <span className="status-chip chip-warn">≠ prédiction ViT</span>
          )}
          {layerNeedsExplain && targetMismatchResnet && (
            <span className="status-chip chip-warn">≠ prédiction ResNet50</span>
          )}
        </div>
      </div>

      <div className="layer-pill-bar" role="tablist" aria-label="Calques 2D">
        {LAYER_OPTIONS.map((opt) => (
          <button
            key={opt.key}
            type="button"
            role="tab"
            aria-selected={activeLayer === opt.key}
            className={`layer-pill ${activeLayer === opt.key ? "layer-pill-active" : ""}`}
            onClick={() => setActiveLayer(opt.key)}
          >
            {opt.key === "unet"
              ? isFallbackMask
                ? "Approx. Grad-CAM"
                : "Masque U-Net"
              : opt.label}
          </button>
        ))}
      </div>

      <div className="lightbox-controls-row">
        <div className="control-inline">
          <label htmlFor={`opacity-slider-${compact ? "c" : "m"}`}>
            <Eye size={14} aria-hidden="true" />
            Opacité calque
          </label>
          <input
            id={`opacity-slider-${compact ? "c" : "m"}`}
            type="range"
            min={0}
            max={100}
            step={1}
            value={opacity}
            onChange={(event) => setOpacity(Number(event.target.value))}
          />
          <span className="tabular control-val">{opacity} %</span>
        </div>

        <div className="control-inline">
          <label htmlFor={`target-class-${compact ? "c" : "m"}`}>
            <Sparkles size={14} aria-hidden="true" />
            Classe cible
          </label>
          <select
            id={`target-class-${compact ? "c" : "m"}`}
            value={targetClass === null ? "auto" : String(targetClass)}
            onChange={(event) => {
              const val = event.target.value;
              onTargetClassChange(val === "auto" ? null : Number(val));
            }}
          >
            <option value="auto">Auto (ViT : {predictedClassLabel})</option>
            {DIAGNOSTIC_CLASSES.map((cls, idx) => (
              <option key={cls} value={String(idx)}>
                {CLASS_LABELS_FR[cls]}
              </option>
            ))}
          </select>
        </div>
      </div>

      {activeLayer === "vit_rollout" && (
        <p className="inline-hint">
          L&apos;<strong>Attention Rollout (ViT-Base)</strong> est indépendant de la classe
          cible : il agrège l&apos;attention résiduelle des 12 blocs depuis le token CLS.
        </p>
      )}

      {isFallbackMask && activeLayer === "unet" && (
        <div className="inline-warn" role="note">
          <AlertCircle size={15} aria-hidden="true" />
          <span>
            <strong>Grad-CAM ≠ masque de segmentation :</strong> cette zone provient
            exclusivement de ResNet50
            {fallbackTargetClass
              ? ` (classe cible ResNet50 : ${CLASS_LABELS_FR[fallbackTargetClass]})`
              : ""}
            . Elle ne délimite pas une frontière tumorale exacte.
          </span>
        </div>
      )}

      {explainError && (
        <div className="inline-error" role="alert">
          <AlertCircle size={15} aria-hidden="true" />
          <span>{explainError}</span>
        </div>
      )}

      {explain?.warnings && explain.warnings.length > 0 && layerNeedsExplain && (
        <div className="inline-warn" role="note">
          <AlertCircle size={15} aria-hidden="true" />
          <span>{explain.warnings.join(" ")}</span>
        </div>
      )}

      <div className="lightbox-stage-dark">
        {explainLoading && layerNeedsExplain && (
          <div className="stage-loading-overlay">
            <Loader2 size={20} className="spin" aria-hidden="true" />
            <span>Calcul des cartes d&apos;explicabilité...</span>
          </div>
        )}

        {activeLayer === "compare" ? (
          <div className="compare-3-grid">
            <figure className="compare-3-card">
              <CompositeCanvas
                baseB64={croppedImageB64}
                overlayB64={explain?.resnet_gradcam_b64 ?? null}
                opacity={opacity}
                altLabel="IRM avec superposition Grad-CAM ResNet50"
              />
              <figcaption>
                <strong>
                  Grad-CAM {targetMismatchResnet ? "(≠ ResNet)" : ""}
                </strong>
                <span>ResNet50 · couche layer4</span>
              </figcaption>
            </figure>
            <figure className="compare-3-card">
              <CompositeCanvas
                baseB64={croppedImageB64}
                overlayB64={explain?.vit_gradcam_b64 ?? null}
                opacity={opacity}
                altLabel="IRM avec superposition Token Grad-CAM ViT-Base"
              />
              <figcaption>
                <strong>
                  Token Grad-CAM {targetMismatchVit ? "(≠ ViT)" : ""}
                </strong>
                <span>ViT-Base · bloc 12 norm1</span>
              </figcaption>
            </figure>
            <figure className="compare-3-card">
              <CompositeCanvas
                baseB64={croppedImageB64}
                overlayB64={explain?.vit_attention_rollout_b64 ?? null}
                opacity={opacity}
                altLabel="IRM avec superposition Attention Rollout ViT-Base"
              />
              <figcaption>
                <strong>Attention Rollout</strong>
                <span>ViT-Base · indépendant classe</span>
              </figcaption>
            </figure>
          </div>
        ) : (
          <div className="single-canvas-wrap">
            <CompositeCanvas
              baseB64={croppedImageB64}
              overlayB64={activeOverlay}
              opacity={activeLayer === "base" ? 0 : opacity}
              altLabel={`Coupe IRM 224×224 — calque ${activeLayer}`}
            />
            {activeLayer === "unet" && !unetMaskB64 && (
              <div className="stage-note-pill">
                Aucun masque tumoral retenu (coupe classée saine ou localisation indisponible).
              </div>
            )}
            {activeLayer === "unet" && isFallbackMask && unetMaskB64 && (
              <div className="stage-note-pill stage-note-warn">
                Repli Grad-CAM ResNet50 actif : localisation approximative (≠ segmentation U-Net).
              </div>
            )}
            {activeLayer !== "base" &&
              activeLayer !== "unet" &&
              !explainLoading &&
              !activeOverlay && (
                <div className="stage-note-pill">
                  Carte d&apos;explicabilité non disponible pour cette coupe.
                </div>
              )}
          </div>
        )}
      </div>

      <div className="lightbox-legend">
        <span>
          <strong>Repère :</strong> colormap <code>inferno</code> (Grad-CAM) ·{" "}
          <code>turbo</code> (Rollout) · contour{" "}
          <span className={isFallbackMask ? "legend-amber" : "legend-teal"}>
            {isFallbackMask
              ? "ambre hachuré (repli Grad-CAM ≠ masque)"
              : "teal (masque U-Net 2D)"}
          </span>
        </span>
        {explain && (
          <span className="tabular">
            Classe expliquée : <strong>{CLASS_LABELS_FR[explain.target_class_name]}</strong>{" "}
            (ViT : {CLASS_LABELS_FR[explain.vit_predicted_class]} · ResNet :{" "}
            {CLASS_LABELS_FR[explain.resnet_predicted_class]})
          </span>
        )}
      </div>
    </section>
  );
}
