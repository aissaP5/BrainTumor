import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "../App";
import { Brain3DViewer } from "../components/Brain3DViewer";
import { Lightbox2D } from "../components/Lightbox2D";
import { ModelCompare } from "../components/ModelCompare";
import type { CalibratedThresholds, ExplainResponse, ModelPred } from "../types";

const BASE_THRESHOLDS: CalibratedThresholds = {
  standard: 0.5,
  vit: 0.78567,
  validated_on_val_split: true,
  provenance_note: "Seuil calibré BRISC 2025.",
};

const VIT_PRED: ModelPred = {
  predicted_class: "glioma",
  predicted_index: 0,
  confidence: 0.94,
  probabilities: { glioma: 0.94, meningioma: 0.03, pituitary: 0.01, notumor: 0.02 },
  p_tumor: 0.65,
  latency_ms: 82,
};

describe("ModelCompare — Classification principale ViT-Base & triage calibré", () => {
  it("affiche le verdict principal, les 4 classes et le bouton vers l'ajout 3D", () => {
    const onOpenAddon = vi.fn();
    render(
      <ModelCompare
        vit={VIT_PRED}
        croppedImageB64="iVBORw0KGgo="
        unetMaskB64={null}
        localizationSource="none"
        maskAreaPct={0}
        plane="axial"
        planeAvailable={true}
        planeConfidence={0.99}
        needsReview={false}
        reviewReasons={[]}
        groundTruth={null}
        blindMode={true}
        revealTruth={false}
        thresholds={BASE_THRESHOLDS}
        onOpenAddon3D={onOpenAddon}
      />
    );

    expect(screen.getByRole("heading", { name: "Gliome" })).toBeInTheDocument();
    expect(screen.getByText("Seuil BRISC calibré")).toBeInTheDocument();
    // 0.65 < 0.78567 => Classé sain au seuil calibré
    expect(screen.getByText("Classé sain")).toBeInTheDocument();

    // Passer au seuil standard 0.50 => Alerte tumeur
    fireEvent.click(screen.getByRole("button", { name: "Standard 0,50" }));
    expect(screen.getByText("Alerte tumeur")).toBeInTheDocument();

    // Bouton d'accès à l'ajout 3D & Orientation
    fireEvent.click(screen.getByRole("button", { name: /Ajout : Orientation & 3D/i }));
    expect(onOpenAddon).toHaveBeenCalledTimes(1);
  });
});

describe("Lightbox2D — explicabilité ViT-Base et alerte Grad-CAM ≠ masque", () => {
  it("affiche un avertissement clair sur repli Grad-CAM et divergence de classe", () => {
    const explain: ExplainResponse = {
      target_class_index: 2,
      target_class_name: "pituitary",
      vit_predicted_class: "glioma",
      target_matches_vit: false,
      vit_gradcam_b64: null,
      vit_attention_rollout_b64: null,
      rollout_is_class_agnostic: true,
      warnings: ["La classe expliquée diffère."],
    };

    render(
      <Lightbox2D
        croppedImageB64="iVBORw0KGgo="
        unetMaskB64="iVBORw0KGgo="
        localizationSource="vit_gradcam_fallback"
        fallbackTargetClass="glioma"
        maskAreaPct={4.2}
        explain={explain}
        explainLoading={false}
        explainError={null}
        targetClass={2}
        onTargetClassChange={() => {}}
        predictedClassLabel="Gliome"
      />
    );

    expect(screen.getByText("≠ prédiction ViT")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "Approx. Grad-CAM" }));
    expect(screen.getAllByText(/Grad-CAM ≠ masque de segmentation/i).length).toBeGreaterThanOrEqual(1);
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

describe("App — Classification en premier, mode aveugle strict", () => {
  it("charge la galerie sans vérité terrain et présente la classification comme fonction principale", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url === "/api/health") {
        return {
          ok: true,
          json: async () => ({
            device: "cpu",
            models_loaded: {
              tumor_vit_base: true,
              plane_resnet50: true,
              tumor_unet: true,
            },
            brain_glb_available: false,
            demo_samples_count: 1,
            brisc_metrics: null,
            llm_providers_configured: { groq: true, gemini: false },
            calibrated_thresholds: BASE_THRESHOLDS,
            preprocessing_parity_note: "Parité 40/40.",
            missing_artifacts: [],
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
                plane_code: null,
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
      expect(screen.getByText("Classification IRM cérébrale")).toBeInTheDocument();
    });
    expect(fetchMock).toHaveBeenCalledWith("/api/samples", expect.anything());
    vi.unstubAllGlobals();
  });
});
