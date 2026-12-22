import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type DragEvent,
} from "react";
import {
  Activity,
  AlertTriangle,
  Box,
  Brain,
  CheckCircle2,
  Columns2,
  Cpu,
  Download,
  Eye,
  EyeOff,
  FileImage,
  History,
  Info,
  Layers,
  Loader2,
  MapPin,
  Printer,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Shuffle,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import {
  fetchExplain,
  fetchGroundTruth,
  fetchHealth,
  fetchSamples,
  predictSample,
  predictUpload,
  remap3D,
} from "./api";
import { Brain3DViewer } from "./components/Brain3DViewer";
import { Lightbox2D } from "./components/Lightbox2D";
import { ModelCompare } from "./components/ModelCompare";
import {
  CLASS_LABELS_FR,
  HEMISPHERE_LABELS_FR,
  LOCALIZATION_LABELS_FR,
  PLANE_LABELS_FR,
  PROJECTION_QUALITY_LABELS_FR,
  type AnatomyAnnotation3D,
  type CalibratedThresholds,
  type DiagnosticClass,
  type ExplainResponse,
  type HealthResponse,
  type LLMProvider,
  type LocalHistoryEntry,
  type PredictResponse,
  type SampleItem,
} from "./types";

type InputTab = "upload" | "gallery";
type MainView = "3d" | "2d" | "split";

const HISTORY_STORAGE_KEY = "btlab3d_local_history_v1";
const HISTORY_MAX_ITEMS = 25;

const CATEGORY_LABELS_FR: Record<string, string> = {
  all: "Tout",
  vit_wins: "ViT gagne",
  resnet_wins: "ResNet gagne",
  both_wrong: "2 erreurs",
  clean: "Sains",
};

const DEFAULT_THRESHOLDS: CalibratedThresholds = {
  standard: 0.5,
  resnet: 0.3572,
  vit: 0.693,
  validated_on_val_split: false,
  provenance_note:
    "Seuils repris du rapport académique antérieur (non re-validés localement faute de val_predictions.csv).",
};

function readStoredHistory(): LocalHistoryEntry[] {
  try {
    const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    return Array.isArray(parsed) ? (parsed.slice(0, HISTORY_MAX_ITEMS) as LocalHistoryEntry[]) : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [healthPopoverOpen, setHealthPopoverOpen] = useState(false);

  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [categoryFilter, setCategoryFilter] = useState<string>("all");
  const [blindMode, setBlindMode] = useState(true);
  const [revealedTruth, setRevealedTruth] = useState<{
    sampleId: string;
    category: string;
    groundTruth: DiagnosticClass;
  } | null>(null);
  const [revealLoading, setRevealLoading] = useState(false);

  const [inputTab, setInputTab] = useState<InputTab>("upload");
  const [mainView, setMainView] = useState<MainView>("3d");
  const [dragActive, setDragActive] = useState(false);

  // Confidentialité : mode LOCAL strictement par défaut, même si des clés sont présentes dans .env.
  // Les clés API sont gérées exclusivement côté serveur (.env), jamais saisies dans l'interface.
  const [llmProvider, setLlmProvider] = useState<LLMProvider>("local");
  const [remoteDisclosureOpen, setRemoteDisclosureOpen] = useState<LLMProvider | null>(null);

  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [annotation, setAnnotation] = useState<AnatomyAnnotation3D | null>(null);
  const [predictLoading, setPredictLoading] = useState(false);
  const [remapLoading, setRemapLoading] = useState(false);
  const [predictError, setPredictError] = useState<string | null>(null);

  const [explainCache, setExplainCache] = useState<Record<string, ExplainResponse>>({});
  const [explainTargetClass, setExplainTargetClass] = useState<number | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [explainError, setExplainError] = useState<string | null>(null);

  const [selectedStructureIdx, setSelectedStructureIdx] = useState<number | null>(null);
  const [focusRequest, setFocusRequest] = useState<{
    position: [number, number, number];
    nonce: number;
  } | null>(null);
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);

  // Historique local métadonnées uniquement, soumis au consentement explicite (aucune image stockée).
  const [historyConsent, setHistoryConsent] = useState(false);
  const [localHistory, setLocalHistory] = useState<LocalHistoryEntry[]>([]);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);

  // Séquences monotones pour éviter toute réponse asynchrone obsolète.
  const predictSeqRef = useRef(0);
  const explainSeqRef = useRef(0);
  const remapSeqRef = useRef(0);

  // Chargement initial : santé + galerie sans vérité terrain (blindMode=true par défaut).
  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      fetchHealth(controller.signal).catch((err: unknown) => {
        setHealthError(err instanceof Error ? err.message : "Backend hors ligne.");
        return null;
      }),
      fetchSamples(controller.signal, false).catch(() => ({
        samples: [],
        blind_safe: true,
      })),
    ]).then(([healthRes, samplesRes]) => {
      if (controller.signal.aborted) return;
      if (healthRes) {
        setHealth(healthRes);
        setHealthError(null);
      }
      setSamples(samplesRes.samples ?? []);
    });
    return () => controller.abort();
  }, []);

  // Rechargement de la galerie lorsque l'utilisateur active/désactive explicitement le mode aveugle.
  const reloadSamples = useCallback(async (nextBlindMode: boolean) => {
    try {
      const res = await fetchSamples(undefined, !nextBlindMode);
      setSamples(res.samples ?? []);
      if (nextBlindMode) {
        setCategoryFilter("all");
      }
    } catch {
      // On conserve la liste précédente si le rafraîchissement échoue.
    }
  }, []);

  // Charge l'historique uniquement après consentement explicite.
  useEffect(() => {
    if (historyConsent) {
      setLocalHistory(readStoredHistory());
    } else {
      setLocalHistory([]);
    }
  }, [historyConsent]);

  useEffect(() => {
    if (!healthPopoverOpen) return;
    const handleClickOutside = (event: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(event.target as Node)) {
        setHealthPopoverOpen(false);
      }
    };
    window.addEventListener("mousedown", handleClickOutside);
    return () => window.removeEventListener("mousedown", handleClickOutside);
  }, [healthPopoverOpen]);

  const recordHistoryIfConsented = useCallback(
    (res: PredictResponse) => {
      if (!historyConsent) return;
      const entry: LocalHistoryEntry = {
        timestamp: new Date().toISOString(),
        filename: res.filename,
        source: res.source,
        vitClass: res.vit.predicted_class,
        vitConfidence: res.vit.confidence,
        resnetClass: res.resnet.predicted_class,
        resnetConfidence: res.resnet.confidence,
        agreement: res.agreement,
        plane: res.spatial_json.plane,
        localizationSource: res.spatial_json.localization_source,
        projectionQuality: res.annotation_3d.projection_quality,
      };
      setLocalHistory((prev) => {
        const next = [entry, ...prev].slice(0, HISTORY_MAX_ITEMS);
        try {
          window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(next));
        } catch {
          // Ignore les erreurs de quota navigateur.
        }
        return next;
      });
    },
    [historyConsent]
  );

  const handleClearHistory = () => {
    setLocalHistory([]);
    try {
      window.localStorage.removeItem(HISTORY_STORAGE_KEY);
    } catch {
      // no-op
    }
  };

  const currentExplainKey = useMemo(() => {
    if (!prediction) return "";
    const cls =
      explainTargetClass === null ? prediction.vit.predicted_index : explainTargetClass;
    return `${prediction.cache_key}:${cls}`;
  }, [prediction, explainTargetClass]);

  const activeExplain = currentExplainKey ? explainCache[currentExplainKey] ?? null : null;

  const ensureExplainLoaded = useCallback(
    async (cacheKey: string, targetClass: number | null, predVitIdx: number) => {
      const resolvedIdx = targetClass === null ? predVitIdx : targetClass;
      const storeKey = `${cacheKey}:${resolvedIdx}`;
      if (explainCache[storeKey]) return;

      const seq = ++explainSeqRef.current;
      setExplainLoading(true);
      setExplainError(null);
      try {
        const res = await fetchExplain({ cacheKey, targetClass });
        if (seq !== explainSeqRef.current) return;
        setExplainCache((prev) => ({
          ...prev,
          [storeKey]: res,
        }));
      } catch (err) {
        if (seq !== explainSeqRef.current) return;
        setExplainError(
          err instanceof Error
            ? err.message
            : "Impossible de générer les cartes d'explicabilité."
        );
      } finally {
        if (seq === explainSeqRef.current) {
          setExplainLoading(false);
        }
      }
    },
    [explainCache]
  );

  useEffect(() => {
    if (!prediction) return;
    if (mainView === "2d" || mainView === "split") {
      void ensureExplainLoaded(
        prediction.cache_key,
        explainTargetClass,
        prediction.vit.predicted_index
      );
    }
  }, [mainView, prediction, explainTargetClass, ensureExplainLoaded]);

  const applyNewPrediction = useCallback(
    (res: PredictResponse, sampleId: string | null) => {
      setPrediction(res);
      setAnnotation(res.annotation_3d);
      setActiveSampleId(sampleId);
      setRevealedTruth(null);
      setSelectedStructureIdx(null);
      setExplainTargetClass(null);
      setExplainError(null);
      setMainView("3d");
      if (res.annotation_3d.has_tumor) {
        setFocusRequest({
          position: res.annotation_3d.position_3d_meters,
          nonce: Date.now(),
        });
      }
      recordHistoryIfConsented(res);
    },
    [recordHistoryIfConsented]
  );

  const handleResetToUpload = () => {
    predictSeqRef.current += 1;
    explainSeqRef.current += 1;
    remapSeqRef.current += 1;
    setPrediction(null);
    setAnnotation(null);
    setActiveSampleId(null);
    setSelectedStructureIdx(null);
    setFocusRequest(null);
    setPredictError(null);
    setPredictLoading(false);
    setRemapLoading(false);
    setExplainLoading(false);
    setExplainError(null);
    setExplainTargetClass(null);
    setRevealedTruth(null);
  };

  const handleUploadFile = async (file: File) => {
    const seq = ++predictSeqRef.current;
    setPredictLoading(true);
    setPredictError(null);
    try {
      const res = await predictUpload({
        file,
        llmProvider,
      });
      if (seq !== predictSeqRef.current) return;
      applyNewPrediction(res, null);
    } catch (err) {
      if (seq !== predictSeqRef.current) return;
      setPredictError(
        err instanceof Error ? err.message : "Échec de l'analyse de l'image IRM."
      );
    } finally {
      if (seq === predictSeqRef.current) {
        setPredictLoading(false);
      }
    }
  };

  const handleSelectSample = async (sampleId: string, alsoExplain = false) => {
    const seq = ++predictSeqRef.current;
    setPredictLoading(true);
    setPredictError(null);
    try {
      const res = await predictSample({
        sampleId,
        llmProvider,
        blindMode,
      });
      if (seq !== predictSeqRef.current) return;
      applyNewPrediction(res, sampleId);
      if (alsoExplain) {
        const expSeq = ++explainSeqRef.current;
        setExplainLoading(true);
        try {
          const exp = await fetchExplain({
            cacheKey: res.cache_key,
            targetClass: null,
          });
          if (expSeq !== explainSeqRef.current) return;
          setExplainCache((prev) => ({
            ...prev,
            [`${res.cache_key}:${res.vit.predicted_index}`]: exp,
          }));
        } catch (expErr) {
          if (expSeq !== explainSeqRef.current) return;
          setExplainError(
            expErr instanceof Error ? expErr.message : "Explicabilité indisponible."
          );
        } finally {
          if (expSeq === explainSeqRef.current) {
            setExplainLoading(false);
          }
        }
      }
    } catch (err) {
      if (seq !== predictSeqRef.current) return;
      setPredictError(
        err instanceof Error ? err.message : "Impossible d'analyser cet échantillon."
      );
    } finally {
      if (seq === predictSeqRef.current) {
        setPredictLoading(false);
      }
    }
  };

  const executeProviderSwitch = async (nextProvider: LLMProvider) => {
    setLlmProvider(nextProvider);
    setRemoteDisclosureOpen(null);
    if (!prediction) return;

    const seq = ++remapSeqRef.current;
    setRemapLoading(true);
    try {
      const updated = await remap3D({
        cacheKey: prediction.cache_key,
        llmProvider: nextProvider,
      });
      if (seq !== remapSeqRef.current) return;
      setAnnotation(updated);
      setSelectedStructureIdx(null);
      if (updated.has_tumor) {
        setFocusRequest({ position: updated.position_3d_meters, nonce: Date.now() });
      }
    } catch (err) {
      if (seq !== remapSeqRef.current) return;
      setPredictError(
        err instanceof Error ? err.message : "Échec de la mise à jour LLM 3D."
      );
    } finally {
      if (seq === remapSeqRef.current) {
        setRemapLoading(false);
      }
    }
  };

  const handleProviderButtonClick = (nextProvider: LLMProvider) => {
    if (nextProvider === "local") {
      void executeProviderSwitch("local");
      return;
    }
    if (llmProvider === nextProvider) return;
    // Activation distante : consentement explicite avec divulgation des données transmises.
    setRemoteDisclosureOpen(nextProvider);
  };

  const handleRevealGroundTruth = async () => {
    const sampleId = prediction?.sample_id ?? activeSampleId;
    if (!sampleId) return;
    if (revealedTruth?.sampleId === sampleId) {
      setRevealedTruth(null);
      return;
    }
    setRevealLoading(true);
    try {
      const res = await fetchGroundTruth(sampleId);
      setRevealedTruth({
        sampleId: res.sample_id,
        category: res.category,
        groundTruth: res.ground_truth,
      });
    } catch (err) {
      setPredictError(
        err instanceof Error ? err.message : "Impossible de récupérer la vérité terrain."
      );
    } finally {
      setRevealLoading(false);
    }
  };

  const handleExportJson = () => {
    if (!prediction || !annotation) return;
    const payload = {
      exported_at: new Date().toISOString(),
      disclaimer:
        "Prototype académique pédagogique — hors usage clinique. Aucune image brute incluse.",
      filename: prediction.filename,
      source: prediction.source,
      agreement: prediction.agreement,
      needs_review: prediction.needs_review,
      review_reasons: prediction.review_reasons,
      vit: prediction.vit,
      resnet: prediction.resnet,
      spatial_json: prediction.spatial_json,
      annotation_3d: annotation,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `braintumor_lab_analyse_${prediction.cache_key}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const availableProviders = useMemo<LLMProvider[]>(() => {
    const list: LLMProvider[] = ["local"];
    if (health?.llm_providers_configured.groq) {
      list.push("groq");
    }
    if (health?.llm_providers_configured.gemini) {
      list.push("gemini");
    }
    return list;
  }, [health]);

  const filteredSamples = useMemo(() => {
    if (categoryFilter === "all" || blindMode) return samples;
    return samples.filter((s) => s.category === categoryFilter);
  }, [samples, categoryFilter, blindMode]);

  const handleRandomExplain = () => {
    const pool = filteredSamples.length > 0 ? filteredSamples : samples;
    if (pool.length === 0) return;
    const chosen = pool[Math.floor(Math.random() * pool.length)];
    void handleSelectSample(chosen.id, true);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      void handleUploadFile(file);
    }
  };

  const loadedModelsCount = health
    ? Object.values(health.models_loaded).filter(Boolean).length
    : 0;

  const llmBadge = useMemo(() => {
    if (!annotation) {
      if (llmProvider === "groq") return { label: "Groq actif", tone: "teal" as const };
      if (llmProvider === "gemini") return { label: "Gemini actif", tone: "teal" as const };
      return { label: "Mode local", tone: "muted" as const };
    }
    if (annotation.llm_source === "groq") return { label: "Groq", tone: "teal" as const };
    if (annotation.llm_source === "gemini") return { label: "Gemini", tone: "teal" as const };
    if (annotation.fallback_reason) return { label: "Repli local", tone: "amber" as const };
    return { label: "Local", tone: "muted" as const };
  }, [annotation, llmProvider]);

  const activeStructure =
    annotation && selectedStructureIdx !== null
      ? annotation.nearby_structures[selectedStructureIdx] ?? null
      : null;

  const effectiveGroundTruth: DiagnosticClass | null =
    prediction?.ground_truth ??
    (revealedTruth && revealedTruth.sampleId === (prediction?.sample_id ?? activeSampleId)
      ? revealedTruth.groundTruth
      : null);

  const showTruthNow = effectiveGroundTruth !== null && (!blindMode || revealedTruth !== null);

  return (
    <div className="app-shell">
      <div className="app-frame">
        {/* RAIL LATÉRAL TEAL */}
        <aside className="side-rail" aria-label="Source IRM et télémétrie">
          <div className="brand-row">
            <span className="brand-mark" aria-hidden="true">
              <Brain size={20} />
            </span>
            <div>
              <h1 className="brand-title">BrainTumor Lab 3D</h1>
              <span className="brand-sub">Diagnostic IRM · 3D local</span>
            </div>
          </div>

          <nav className="rail-nav" aria-label="Source de l'image IRM">
            <button
              type="button"
              className={`rail-nav-btn ${inputTab === "upload" ? "rail-nav-active" : ""}`}
              onClick={() => setInputTab("upload")}
            >
              <Upload size={16} aria-hidden="true" />
              <span>Importer IRM 2D</span>
            </button>
            <button
              type="button"
              className={`rail-nav-btn ${inputTab === "gallery" ? "rail-nav-active" : ""}`}
              onClick={() => setInputTab("gallery")}
            >
              <FileImage size={16} aria-hidden="true" />
              <span className="tabular">Jeu de test ({samples.length})</span>
            </button>
          </nav>

          <div className="rail-card">
            {inputTab === "upload" ? (
              <div className="upload-box-wrap">
                <div
                  className={`dropzone ${dragActive ? "dropzone-active" : ""}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragActive(true);
                  }}
                  onDragLeave={() => setDragActive(false)}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      fileInputRef.current?.click();
                    }
                  }}
                  aria-label="Importer une coupe IRM cérébrale 2D"
                >
                  <span className="dropzone-icon" aria-hidden="true">
                    {predictLoading ? (
                      <Loader2 size={20} className="spin" />
                    ) : (
                      <Upload size={20} />
                    )}
                  </span>
                  <strong>
                    {predictLoading ? "Analyse en cours…" : "Déposer une IRM 2D"}
                  </strong>
                  <span className="dropzone-hint">
                    PNG, JPG, TIFF, BMP, WEBP · traitement 100 % local
                  </span>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*"
                    className="sr-only"
                    onChange={(event) => {
                      const f = event.target.files?.[0];
                      if (f) {
                        void handleUploadFile(f);
                      }
                      event.target.value = "";
                    }}
                  />
                </div>
              </div>
            ) : (
              <div className="gallery-box">
                {samples.length > 0 && (
                  <>
                    {!blindMode && (
                      <div className="gallery-filters" role="group" aria-label="Filtrer la galerie">
                        {["all", "vit_wins", "resnet_wins", "both_wrong", "clean"].map((cat) => (
                          <button
                            key={cat}
                            type="button"
                            className={`filter-pill ${categoryFilter === cat ? "filter-pill-active" : ""}`}
                            onClick={() => setCategoryFilter(cat)}
                          >
                            {CATEGORY_LABELS_FR[cat]}
                          </button>
                        ))}
                      </div>
                    )}

                    <button
                      type="button"
                      className="btn-rail-primary"
                      disabled={predictLoading}
                      onClick={handleRandomExplain}
                    >
                      <Shuffle size={14} aria-hidden="true" />
                      Cas aléatoire &amp; 3D
                    </button>

                    <div className="blind-row">
                      <label className="blind-toggle">
                        <input
                          type="checkbox"
                          checked={blindMode}
                          onChange={(e) => {
                            const nextBlind = e.target.checked;
                            setBlindMode(nextBlind);
                            setRevealedTruth(null);
                            void reloadSamples(nextBlind);
                          }}
                        />
                        <span>Mode aveugle strict</span>
                      </label>
                      {prediction?.sample_id && blindMode && (
                        <button
                          type="button"
                          className="btn-link-teal"
                          disabled={revealLoading}
                          onClick={() => void handleRevealGroundTruth()}
                        >
                          {revealedTruth ? (
                            <EyeOff size={13} aria-hidden="true" />
                          ) : (
                            <Eye size={13} aria-hidden="true" />
                          )}
                          {revealLoading
                            ? "…"
                            : revealedTruth
                              ? "Masquer"
                              : "Révéler vérité"}
                        </button>
                      )}
                    </div>
                  </>
                )}

                {filteredSamples.length === 0 ? (
                  <div className="gallery-empty">
                    <p>
                      Aucune coupe dans <code>artifacts/demo_samples/</code> pour le
                      moment. Utilisez l&apos;onglet <strong>Importer IRM 2D</strong>.
                    </p>
                  </div>
                ) : (
                  <ul className="sample-list" aria-label="Échantillons du jeu de test">
                    {filteredSamples.map((sample) => {
                      const active = activeSampleId === sample.id;
                      const catLabel = sample.category
                        ? CATEGORY_LABELS_FR[sample.category] ?? sample.category
                        : "Masqué (aveugle)";
                      const gtLabel =
                        sample.ground_truth && !blindMode
                          ? ` · ${CLASS_LABELS_FR[sample.ground_truth]}`
                          : "";
                      return (
                        <li key={sample.id}>
                          <button
                            type="button"
                            className={`sample-item ${active ? "sample-item-active" : ""}`}
                            onClick={() => void handleSelectSample(sample.id)}
                            disabled={predictLoading}
                          >
                            <img
                              src={sample.thumbnail_url}
                              alt={`Coupe test ${sample.id}`}
                              loading="lazy"
                            />
                            <div className="sample-meta">
                              <span className="sample-name">{sample.filename}</span>
                              <span className="sample-sub">
                                {catLabel}
                                {gtLabel}
                              </span>
                            </div>
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </div>
            )}
          </div>

          {prediction && (
            <div className="rail-card rail-telemetry" aria-label="Télémétrie spatiale ML">
              <div className="telemetry-head">
                <Activity size={15} aria-hidden="true" />
                <span>Télémétrie spatiale</span>
              </div>
              <dl className="telemetry-grid">
                <div>
                  <dt>Plan</dt>
                  <dd>{PLANE_LABELS_FR[prediction.spatial_json.plane]}</dd>
                </div>
                <div>
                  <dt>Confiance</dt>
                  <dd className="tabular">
                    {prediction.spatial_json.plane_available
                      ? `${(prediction.spatial_json.plane_confidence * 100).toFixed(1)} %`
                      : "N/A"}
                  </dd>
                </div>
                <div>
                  <dt>Localisation</dt>
                  <dd>{LOCALIZATION_LABELS_FR[prediction.spatial_json.localization_source]}</dd>
                </div>
                <div>
                  <dt>Surface</dt>
                  <dd className="tabular">
                    {prediction.spatial_json.mask_area_pct_of_crop.toFixed(2)} %
                  </dd>
                </div>
                <div className="telemetry-span-2">
                  <dt>Hémisphère</dt>
                  <dd>{annotation ? HEMISPHERE_LABELS_FR[annotation.hemisphere] : "—"}</dd>
                </div>
              </dl>
            </div>
          )}

          {/* Historique local métadonnées uniquement (opt-in) */}
          <div className="rail-card rail-history">
            <div className="history-head">
              <span className="telemetry-head" style={{ marginBottom: 0 }}>
                <History size={14} aria-hidden="true" />
                Historique local
              </span>
              {historyConsent && localHistory.length > 0 && (
                <button
                  type="button"
                  className="btn-link-teal"
                  onClick={handleClearHistory}
                  aria-label="Effacer l'historique local"
                >
                  <Trash2 size={12} aria-hidden="true" />
                </button>
              )}
            </div>
            <label className="blind-toggle" style={{ fontSize: "0.74rem", marginTop: 6 }}>
              <input
                type="checkbox"
                checked={historyConsent}
                onChange={(e) => setHistoryConsent(e.target.checked)}
              />
              <span>Conserver les métadonnées (sans image)</span>
            </label>
            {historyConsent && localHistory.length > 0 && (
              <ul className="history-list">
                {localHistory.slice(0, 5).map((item, idx) => (
                  <li key={`${item.timestamp}-${idx}`}>
                    <span className="history-name">{item.filename}</span>
                    <span className="history-meta tabular">
                      {CLASS_LABELS_FR[item.vitClass]} · {(item.vitConfidence * 100).toFixed(0)}%
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div className="rail-system-card">
            <div className="rail-system-row">
              <Cpu size={14} aria-hidden="true" />
              <span>
                {health
                  ? `${health.device.toUpperCase()} · ${loadedModelsCount}/4 modèles`
                  : "Connexion…"}
              </span>
            </div>
            <div className="rail-system-row">
              <ShieldCheck size={14} aria-hidden="true" />
              <span>Local par défaut · clés serveur (.env)</span>
            </div>
          </div>
        </aside>

        {/* SURFACE DE TRAVAIL PRINCIPALE */}
        <main className="workspace-main">
          <header className="topbar">
            <div className="topbar-left">
              <div className="topbar-title-row">
                <h2>{prediction ? prediction.filename : "Importer une coupe IRM 2D"}</h2>
                {prediction && (
                  <span
                    className={`status-chip ${
                      prediction.needs_review
                        ? "chip-warn"
                        : prediction.vit.predicted_class === "notumor"
                          ? "chip-ok"
                          : "chip-navy"
                    }`}
                  >
                    {CLASS_LABELS_FR[prediction.vit.predicted_class]} ·{" "}
                    <span className="tabular">
                      {(prediction.vit.confidence * 100).toFixed(1)} %
                    </span>
                  </span>
                )}
                {showTruthNow && effectiveGroundTruth && (
                  <span className="status-chip chip-ok">
                    Vérité : {CLASS_LABELS_FR[effectiveGroundTruth]}
                  </span>
                )}
              </div>
              <p className="academic-disclaimer">
                Prototype académique — Estimation 3D pédagogique depuis coupe 2D unique, hors usage clinique.
              </p>
            </div>

            <div className="topbar-controls">
              <div className="llm-switch" role="group" aria-label="Moteur d'analyse 3D">
                {availableProviders.map((prov) => (
                  <button
                    key={prov}
                    type="button"
                    className={`llm-btn ${llmProvider === prov ? "llm-btn-active" : ""}`}
                    onClick={() => handleProviderButtonClick(prov)}
                    disabled={remapLoading}
                  >
                    {prov === "groq" ? "Groq" : prov === "gemini" ? "Gemini" : "Local"}
                  </button>
                ))}
              </div>

              <span className={`llm-status-pill llm-tone-${llmBadge.tone}`}>
                <span className="llm-dot" aria-hidden="true" />
                {remapLoading ? "Mise à jour…" : llmBadge.label}
              </span>

              {prediction && (
                <>
                  <button
                    type="button"
                    className="btn-outline-sm no-print"
                    onClick={handleExportJson}
                  >
                    <Download size={14} aria-hidden="true" />
                    JSON
                  </button>
                  <button
                    type="button"
                    className="btn-outline-sm no-print"
                    onClick={() => window.print()}
                  >
                    <Printer size={14} aria-hidden="true" />
                    PDF
                  </button>
                  <button
                    type="button"
                    className="btn-outline-sm no-print"
                    onClick={handleResetToUpload}
                  >
                    <RotateCcw size={14} aria-hidden="true" />
                    Nouvelle image
                  </button>
                </>
              )}

              <div className="popover-anchor no-print" ref={popoverRef}>
                <button
                  type="button"
                  className="btn-outline-sm"
                  aria-expanded={healthPopoverOpen}
                  onClick={() => setHealthPopoverOpen((v) => !v)}
                >
                  <Info size={14} aria-hidden="true" />
                  Système
                </button>
                {healthPopoverOpen && (
                  <div className="health-popover" role="region" aria-label="État des modèles et artefacts">
                    <h4>État local</h4>
                    {healthError ? (
                      <p className="popover-err">{healthError}</p>
                    ) : health ? (
                      <>
                        <ul className="health-list">
                          <li>
                            <span>Matériel</span>
                            <strong className="tabular">{health.device.toUpperCase()}</strong>
                          </li>
                          <li>
                            <span>ViT-Base</span>
                            <strong className={health.models_loaded.vit_base ? "txt-ok" : "txt-err"}>
                              {health.models_loaded.vit_base ? "Chargé" : "Absent"}
                            </strong>
                          </li>
                          <li>
                            <span>ResNet50</span>
                            <strong className={health.models_loaded.resnet50 ? "txt-ok" : "txt-err"}>
                              {health.models_loaded.resnet50 ? "Chargé" : "Absent"}
                            </strong>
                          </li>
                          <li>
                            <span>plane_resnet50</span>
                            <strong className={health.models_loaded.plane_resnet50 ? "txt-ok" : "txt-warn"}>
                              {health.models_loaded.plane_resnet50 ? "Chargé" : "Absent"}
                            </strong>
                          </li>
                          <li>
                            <span>tumor_unet</span>
                            <strong className={health.models_loaded.tumor_unet ? "txt-ok" : "txt-warn"}>
                              {health.models_loaded.tumor_unet ? "Chargé" : "Absent"}
                            </strong>
                          </li>
                          <li>
                            <span>human_brain.glb</span>
                            <strong className={health.brain_glb_available ? "txt-ok" : "txt-err"}>
                              {health.brain_glb_available ? "Disponible" : "Manquant"}
                            </strong>
                          </li>
                          <li>
                            <span>Jeu de test</span>
                            <strong className="tabular">{health.demo_samples_count} coupes</strong>
                          </li>
                        </ul>
                        {health.preprocessing_parity_note && (
                          <p className="popover-note">{health.preprocessing_parity_note}</p>
                        )}
                      </>
                    ) : (
                      <p>Vérification…</p>
                    )}
                  </div>
                )}
              </div>
            </div>
          </header>

          {/* Bannière de consentement explicite avant tout envoi vers un fournisseur LLM distant */}
          {remoteDisclosureOpen && (
            <div className="alert-banner alert-warn" role="alertdialog" aria-label="Confirmation envoi LLM distant">
              <ShieldAlert size={18} aria-hidden="true" />
              <div style={{ flex: 1 }}>
                <strong>
                  Activer le fournisseur distant {remoteDisclosureOpen === "groq" ? "Groq" : "Gemini"} ?
                </strong>
                <p style={{ margin: "3px 0 0", fontSize: "0.8rem" }}>
                  Seul le <strong>JSON spatial structuré</strong> (classes, scores, plan, centroïde)
                  est transmis pour enrichir les descriptions pédagogiques.{" "}
                  <strong>L&apos;image IRM brute n&apos;est jamais envoyée.</strong>
                </p>
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <button
                  type="button"
                  className="btn-outline-sm"
                  onClick={() => setRemoteDisclosureOpen(null)}
                >
                  Rester local
                </button>
                <button
                  type="button"
                  className="btn-primary"
                  style={{ padding: "6px 12px", marginTop: 0 }}
                  onClick={() => void executeProviderSwitch(remoteDisclosureOpen)}
                >
                  Confirmer {remoteDisclosureOpen === "groq" ? "Groq" : "Gemini"}
                </button>
              </div>
            </div>
          )}

          {predictError && (
            <div className="alert-banner alert-danger" role="alert">
              <AlertTriangle size={16} aria-hidden="true" />
              <span>{predictError}</span>
            </div>
          )}

          {prediction && !prediction.spatial_json.plane_available && (
            <div className="alert-banner alert-warn" role="note">
              <AlertTriangle size={16} aria-hidden="true" />
              <span>
                <strong>Plan IRM inconnu :</strong> le classificateur{" "}
                <code>plane_resnet50_best.pt</code> est absent. Aucune confiance axiale
                artificielle n&apos;est appliquée et la latéralité anatomique 3D reste indéterminée.
              </span>
            </div>
          )}

          {/* AVANT UPLOAD : AUCUN RENDU 3D */}
          {!prediction ? (
            <div className="landing-stage">
              <div
                className={`landing-dropzone ${dragActive ? "dropzone-active" : ""}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
              >
                <span className="landing-icon-wrap" aria-hidden="true">
                  {predictLoading ? (
                    <Loader2 size={30} className="spin" />
                  ) : (
                    <Upload size={30} />
                  )}
                </span>
                <h3>
                  {predictLoading
                    ? "Analyse de l'IRM en cours…"
                    : "Déposez votre image IRM ici"}
                </h3>
                <p>
                  L&apos;analyse s&apos;exécute localement en mode{" "}
                  <strong>CPU-first (mode LLM local par défaut)</strong> avec comparaison{" "}
                  <strong>ViT-Base / ResNet50</strong>, explicabilité et projection 3D
                  pédagogique.
                </p>
                <button
                  type="button"
                  className="btn-primary"
                  disabled={predictLoading}
                  onClick={(e) => {
                    e.stopPropagation();
                    fileInputRef.current?.click();
                  }}
                >
                  <Upload size={16} aria-hidden="true" />
                  Choisir une image IRM
                </button>
              </div>

              <section className="panel-card landing-gallery-card">
                <div className="panel-head-row">
                  <div>
                    <h3>
                      <FileImage size={16} aria-hidden="true" className="inline-icon" />
                      Jeu de test existant ({samples.length})
                    </h3>
                    <p className="panel-sub">
                      {blindMode
                        ? "Mode aveugle strict actif : les catégories et vérités terrain ne sont pas transmises avant révélation."
                        : "Sélectionnez directement une coupe de test pour lancer l'analyse."}
                    </p>
                  </div>
                  {samples.length > 0 && (
                    <button
                      type="button"
                      className="btn-outline-sm"
                      disabled={predictLoading}
                      onClick={handleRandomExplain}
                    >
                      <Shuffle size={14} aria-hidden="true" />
                      Tester une image aléatoire
                    </button>
                  )}
                </div>

                {samples.length === 0 ? (
                  <p className="landing-empty-note">
                    Aucune image de test n&apos;est encore présente dans{" "}
                    <code>artifacts/demo_samples/</code>. Placez vos coupes via{" "}
                    <code>scripts/prepare_samples.py</code> ou importez directement une image
                    IRM ci-dessus.
                  </p>
                ) : (
                  <div className="landing-sample-grid">
                    {samples.slice(0, 8).map((sample) => (
                      <button
                        key={sample.id}
                        type="button"
                        className="landing-sample-card"
                        disabled={predictLoading}
                        onClick={() => void handleSelectSample(sample.id)}
                      >
                        <img
                          src={sample.thumbnail_url}
                          alt={`Échantillon ${sample.id}`}
                          loading="lazy"
                        />
                        <div className="landing-sample-info">
                          <span className="sample-name">{sample.filename}</span>
                          <span className="sample-sub">
                            {sample.category
                              ? CATEGORY_LABELS_FR[sample.category] ?? sample.category
                              : "Mode aveugle"}
                          </span>
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </section>
            </div>
          ) : (
            <>
              <div className="view-bar no-print">
                <div className="view-tabs" role="tablist" aria-label="Mode d'affichage">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={mainView === "3d"}
                    className={`view-tab ${mainView === "3d" ? "view-tab-active" : ""}`}
                    onClick={() => setMainView("3d")}
                  >
                    <Box size={15} aria-hidden="true" />
                    Cerveau 3D &amp; Anatomie
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={mainView === "2d"}
                    className={`view-tab ${mainView === "2d" ? "view-tab-active" : ""}`}
                    onClick={() => setMainView("2d")}
                  >
                    <Layers size={15} aria-hidden="true" />
                    Inspection 2D &amp; Explicabilité
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={mainView === "split"}
                    className={`view-tab view-tab-split ${mainView === "split" ? "view-tab-active" : ""}`}
                    onClick={() => setMainView("split")}
                  >
                    <Columns2 size={15} aria-hidden="true" />
                    Modèle 3D + IRM
                  </button>
                </div>

                {predictLoading && (
                  <span className="topbar-busy">
                    <Loader2 size={14} className="spin" aria-hidden="true" />
                    Nouvelle analyse en cours…
                  </span>
                )}
              </div>

              <div className="workspace-content">
                {mainView === "3d" && (
                  <>
                    <Brain3DViewer
                      brainGlbAvailable={health ? health.brain_glb_available : true}
                      annotation={annotation}
                      plane={prediction.spatial_json.plane}
                      croppedImageB64={prediction.cropped_image_b64}
                      selectedStructureIndex={selectedStructureIdx}
                      onSelectStructure={setSelectedStructureIdx}
                      focusRequest={focusRequest}
                    />
                    {renderAnatomyPanel()}
                  </>
                )}

                {mainView === "2d" && (
                  <>
                    <Lightbox2D
                      croppedImageB64={prediction.cropped_image_b64}
                      unetMaskB64={prediction.unet_mask_b64}
                      localizationSource={prediction.spatial_json.localization_source}
                      fallbackTargetClass={prediction.spatial_json.fallback_target_class}
                      maskAreaPct={prediction.spatial_json.mask_area_pct_of_crop}
                      explain={activeExplain}
                      explainLoading={explainLoading}
                      explainError={explainError}
                      targetClass={explainTargetClass}
                      onTargetClassChange={(cls) => setExplainTargetClass(cls)}
                      predictedClassLabel={CLASS_LABELS_FR[prediction.vit.predicted_class]}
                    />
                    <ModelCompare
                      vit={prediction.vit}
                      resnet={prediction.resnet}
                      agreement={prediction.agreement}
                      needsReview={prediction.needs_review}
                      reviewReasons={prediction.review_reasons}
                      groundTruth={effectiveGroundTruth}
                      blindMode={blindMode}
                      revealTruth={revealedTruth !== null}
                      thresholds={health?.calibrated_thresholds ?? DEFAULT_THRESHOLDS}
                    />
                  </>
                )}

                {mainView === "split" && (
                  <>
                    <div className="split-grid">
                      <Brain3DViewer
                        brainGlbAvailable={health ? health.brain_glb_available : true}
                        annotation={annotation}
                        plane={prediction.spatial_json.plane}
                        croppedImageB64={prediction.cropped_image_b64}
                        selectedStructureIndex={selectedStructureIdx}
                        onSelectStructure={setSelectedStructureIdx}
                        focusRequest={focusRequest}
                        compact
                      />
                      <Lightbox2D
                        croppedImageB64={prediction.cropped_image_b64}
                        unetMaskB64={prediction.unet_mask_b64}
                        localizationSource={prediction.spatial_json.localization_source}
                        fallbackTargetClass={prediction.spatial_json.fallback_target_class}
                        maskAreaPct={prediction.spatial_json.mask_area_pct_of_crop}
                        explain={activeExplain}
                        explainLoading={explainLoading}
                        explainError={explainError}
                        targetClass={explainTargetClass}
                        onTargetClassChange={(cls) => setExplainTargetClass(cls)}
                        predictedClassLabel={CLASS_LABELS_FR[prediction.vit.predicted_class]}
                        compact
                      />
                    </div>
                    {renderAnatomyPanel()}
                    <ModelCompare
                      vit={prediction.vit}
                      resnet={prediction.resnet}
                      agreement={prediction.agreement}
                      needsReview={prediction.needs_review}
                      reviewReasons={prediction.review_reasons}
                      groundTruth={effectiveGroundTruth}
                      blindMode={blindMode}
                      revealTruth={revealedTruth !== null}
                      thresholds={health?.calibrated_thresholds ?? DEFAULT_THRESHOLDS}
                    />
                  </>
                )}
              </div>
            </>
          )}
        </main>
      </div>
    </div>
  );

  function renderAnatomyPanel() {
    if (!prediction || !annotation) return null;

    return (
      <section className="panel-card anatomy-card" aria-label="Synthèse anatomique 3D">
        <div className="panel-head-row">
          <div>
            <h3>
              <Sparkles size={16} aria-hidden="true" className="inline-icon" />
              {annotation.primary_region}
            </h3>
            <p className="panel-sub tabular">
              {annotation.has_tumor
                ? `${annotation.target_mesh_node} · [${annotation.position_3d_meters
                    .map((v) => v.toFixed(3))
                    .join(", ")}] m · Rayon ${(annotation.radius_meters * 1000).toFixed(1)} mm`
                : "Aucun marqueur tumoral projeté sur le maillage 3D."}
            </p>
          </div>
          <div className="status-pill-group">
            <span
              className={`status-chip ${
                annotation.projection_quality === "unet_estimated"
                  ? "chip-ok"
                  : annotation.projection_quality === "gradcam_approx"
                    ? "chip-warn"
                    : "chip-muted"
              }`}
            >
              {PROJECTION_QUALITY_LABELS_FR[annotation.projection_quality]}
            </span>
            {prediction.agreement ? (
              <span className="status-chip chip-ok">
                <CheckCircle2 size={13} aria-hidden="true" />
                ViT / ResNet d&apos;accord
              </span>
            ) : (
              <span className="status-chip chip-warn">
                <AlertTriangle size={13} aria-hidden="true" />
                Désaccord · revue recommandée
              </span>
            )}
          </div>
        </div>

        {prediction.review_reasons.length > 0 && (
          <div className="inline-warn" role="note">
            <AlertTriangle size={15} aria-hidden="true" />
            <span>
              <strong>Revue humaine :</strong> {prediction.review_reasons.join(" · ")}
            </span>
          </div>
        )}

        {annotation.fallback_reason && (
          <div className="inline-warn">
            <AlertTriangle size={15} aria-hidden="true" />
            <span>{annotation.fallback_reason}</span>
          </div>
        )}

        <p className="anatomy-summary">{annotation.pedagogical_summary_fr}</p>

        <div className="uncertainty-box">
          <Info size={15} aria-hidden="true" />
          <span>{annotation.uncertainty_note}</span>
        </div>

        {annotation.nearby_structures.length > 0 && (
          <div className="structures-section">
            <h4>Structures fonctionnelles voisines (cliquez pour zoomer)</h4>
            <div className="structures-grid">
              {annotation.nearby_structures.map((st, idx) => {
                const isSelected = selectedStructureIdx === idx;
                return (
                  <button
                    key={`${st.name}-${idx}`}
                    type="button"
                    className={`structure-card ${isSelected ? "structure-card-active" : ""}`}
                    onClick={() => {
                      setSelectedStructureIdx(idx);
                      setFocusRequest({
                        position: st.anchor_3d_meters,
                        nonce: Date.now(),
                      });
                    }}
                  >
                    <div className="structure-card-head">
                      <MapPin size={14} aria-hidden="true" />
                      <strong>{st.name}</strong>
                    </div>
                    <span className="structure-relation">{st.relation}</span>
                    <p className="structure-role">{st.role}</p>
                  </button>
                );
              })}
            </div>

            {activeStructure && (
              <div className="structure-detail-strip" role="status">
                <strong>Zoom actif : {activeStructure.name}</strong>
                <span>
                  {activeStructure.mesh_node} · [{activeStructure.anchor_3d_meters
                    .map((v) => v.toFixed(3))
                    .join(", ")}] m
                </span>
              </div>
            )}
          </div>
        )}
      </section>
    );
  }
}
