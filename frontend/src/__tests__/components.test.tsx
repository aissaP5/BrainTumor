import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "../App";
import { Brain3DViewer } from "../components/Brain3DViewer";
import { Lightbox2D } from "../components/Lightbox2D";
import { ModelCompare } from "../components/ModelCompare";
import type { CalibratedThresholds, ExplainResponse, ModelPred } from "../types";

const BASE_THRESHOLDS: CalibratedThresholds = {
  standard: 0.5,
  resnet: 0.3572,
  vit: 0.693,
  validated_on_val_split: false,
  provenance_note: "Note provenance test.",
};

const VIT_PRED: ModelPred = {
  predicted_class: "glioma",
  predicted_index: 0,
  confidence: 0.62,
  probabilities: { glioma: 0.62, meningioma: 0.08, notumor: 0.25, pituitary: 0.05 },
  p_tumor: 0.6,
  latency_ms: 85,
};

const RESNET_PRED: ModelPred = {
  predicted_class: "notumor",
  predicted_index: 2,
  confidence: 0.55,
  probabilities: { glioma: 0.25, meningioma: 0.1, notumor: 0.55, pituitary: 0.1 },
  p_tumor: 0.45,
  latency_ms: 42,
};

describe("ModelCompare — seuils indépendants", () => {
  it("applique le seuil ViT uniquement à ViT et le seuil ResNet uniquement à ResNet", () => {
    render(
      <ModelCompare
        vit={VIT_PRED}
        resnet={RESNET_PRED}
        agreement={false}
        needsReview={true}
        reviewReasons={["Désaccord entre ViT-Base et ResNet50"]}
        groundTruth={null}
        blindMode={true}
        revealTruth={false}
        thresholds={BASE_THRESHOLDS}
      />
    );

    // Par défaut : ViT (0.60 < 0.693) => sain ; ResNet (0.45 >= 0.3572) => alerte
    expect(screen.getByText("Classé sain (ViT)")).toBeInTheDocument();
    expect(screen.getByText("Alerte tumeur (ResNet)")).toBeInTheDocument();
    expect(screen.getByText("Seuils non re-validés sur val")).toBeInTheDocument();
    expect(screen.getByText("Désaccord détecté")).toBeInTheDocument();

    // Déplacer uniquement le curseur ViT à 0.30 => ViT bascule en alerte, ResNet ne change pas
    const vitSlider = screen.getByLabelText("Seuil de triage binaire ViT-Base");
    fireEvent.change(vitSlider, { target: { value: "0.3" } });
    expect(screen.getByText("Alerte tumeur (ViT)")).toBeInTheDocument();
    expect(screen.getByText("Alerte tumeur (ResNet)")).toBeInTheDocument();

    // Déplacer uniquement le curseur ResNet à 0.80 => ResNet bascule en sain, ViT reste alerte
    const resnetSlider = screen.getByLabelText("Seuil de triage binaire ResNet50");
    fireEvent.change(resnetSlider, { target: { value: "0.8" } });
    expect(screen.getByText("Alerte tumeur (ViT)")).toBeInTheDocument();
    expect(screen.getByText("Classé sain (ResNet)")).toBeInTheDocument();
  });
});

describe("Lightbox2D — alertes de classe cible et Grad-CAM ≠ masque", () => {
  it("affiche un avertissement clair sur repli Grad-CAM et divergence de classe", () => {
    const explain: ExplainResponse = {
      target_class_index: 3,
      target_class_name: "pituitary",
      vit_predicted_class: "glioma",
      resnet_predicted_class: "notumor",
      target_matches_vit: false,
      target_matches_resnet: false,
      resnet_gradcam_b64: null,
      vit_gradcam_b64: null,
      vit_attention_rollout_b64: null,
      rollout_is_class_agnostic: true,
      warnings: ["La classe expliquée diffère."],
    };

    render(
      <Lightbox2D
        croppedImageB64="iVBORw0KGgo="
        unetMaskB64="iVBORw0KGgo="
        localizationSource="resnet_gradcam_fallback"
        fallbackTargetClass="glioma"
        maskAreaPct={4.2}
        explain={explain}
        explainLoading={false}
        explainError={null}
        targetClass={3}
        onTargetClassChange={() => {}}
        predictedClassLabel="Gliome"
      />
    );

    expect(screen.getAllByText(/Grad-CAM ≠ masque de segmentation/i).length).toBeGreaterThanOrEqual(1);
    fireEvent.click(screen.getByRole("tab", { name: "Grad-CAM (ResNet50)" }));
    expect(screen.getByText("≠ prédiction ViT")).toBeInTheDocument();
    expect(screen.getByText("≠ prédiction ResNet50")).toBeInTheDocument();
  });
});

describe("Brain3DViewer — repli propre GLB absent", () => {
  it("affiche un état de repli compréhensible sans maillage", () => {
    render(
      <Brain3DViewer
        brainGlbAvailable={false}
        annotation={null}
        plane="unknown"
        croppedImageB64={null}
        selectedStructureIndex={null}
        onSelectStructure={() => {}}
        focusRequest={null}
      />
    );
    expect(screen.getByText("Maillage 3D introuvable")).toBeInTheDocument();
  });
});

describe("App — confidentialité LLM local par défaut et mode aveugle", () => {
  it("reste en mode local même si Groq est configuré côté serveur et exige une confirmation", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url === "/api/health") {
        return {
          ok: true,
          json: async () => ({
            device: "cpu",
            models_loaded: {
              vit_base: true,
              resnet50: true,
              plane_resnet50: false,
              tumor_unet: false,
            },
            brain_glb_available: false,
            demo_samples_count: 1,
            brisc_metrics: null,
            llm_providers_configured: { groq: true, gemini: false },
            calibrated_thresholds: BASE_THRESHOLDS,
            preprocessing_parity_note: "Note parité.",
            missing_artifacts: ["plane_resnet50_best.pt"],
          }),
        };
      }
      if (url === "/api/samples") {
        return {
          ok: true,
          json: async () => ({
            blind_safe: true,
            samples: [
              {
                id: "s1",
                filename: "coupe_s1.jpg",
                category: null,
                ground_truth: null,
                thumbnail_url: "/api/samples/s1/image",
              },
            ],
          }),
        };
      }
      return { ok: false, status: 404, json: async () => ({ detail: "Introuvable" }) };
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Groq" })).toBeInTheDocument();
    });

    // Par défaut : Mode local strict malgré groq=true côté serveur
    expect(screen.getByText("Mode local")).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledWith("/api/samples", expect.anything());

    // Clic sur Groq => demande de consentement explicite avant toute activation
    fireEvent.click(screen.getByRole("button", { name: "Groq" }));
    expect(
      screen.getByText(/Activer le fournisseur distant Groq/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/L'image IRM brute n'est jamais envoyée/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Rester local" }));
    expect(screen.queryByText(/Activer le fournisseur distant Groq/i)).not.toBeInTheDocument();

    vi.unstubAllGlobals();
  });
});
