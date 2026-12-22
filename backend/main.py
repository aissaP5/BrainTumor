"""Point d'entrée FastAPI de BrainTumor Lab 3D (API REST + build frontend SPA)."""

from __future__ import annotations

import logging
import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.artifact_manifest import load_artifact_manifest, verify_artifact_file
from backend.config import (
    CALIBRATED_RESNET_THRESHOLD,
    CALIBRATED_STANDARD_THRESHOLD,
    CALIBRATED_VIT_THRESHOLD,
    THRESHOLDS_PROVENANCE_NOTE,
    Settings,
    get_settings,
)
from backend.gallery_index import GalleryIndex
from backend.llm_3d_service import LLM3DService
from backend.ml_pipeline import MLPipeline
from backend.schemas import (
    AnatomyAnnotation3D,
    CalibratedThresholds,
    DiagnosticClass,
    ExplainRequest,
    ExplainResponse,
    GroundTruthResponse,
    HealthResponse,
    LLMProvider,
    LLMProvidersConfigured,
    PredictResponse,
    Remap3DRequest,
    SamplesResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("braintumor_lab.api")

PREPROCESSING_PARITY_NOTE = (
    "Prétraitement d'inférence (RGB, recadrage bordures noires, redimensionnement 224×224 / "
    "letterbox, normalisation ImageNet) audité localement. Le script d'entraînement original "
    "étant absent du dépôt, la parité exacte avec l'entraînement ne peut être prouvée sans ce code."
)


def _normalize_provider(raw: str | None) -> LLMProvider:
    # Confidentialité par défaut : si le client ne choisit pas explicitement un fournisseur, 'local' s'applique.
    candidate = (raw or "local").strip().lower()
    if candidate in ("groq", "gemini", "local"):
        return candidate  # type: ignore[return-value]
    raise HTTPException(
        status_code=400,
        detail="Fournisseur LLM invalide (attendu : groq, gemini ou local).",
    )


def _guess_image_media_type(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(str(path))
    if guessed and guessed.startswith("image/"):
        return guessed
    return "image/jpeg"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.settings = settings
    app.state.ml_pipeline = MLPipeline(settings)
    app.state.gallery = GalleryIndex(settings)
    app.state.llm_service = LLM3DService(settings)
    logger.info(
        "BrainTumor Lab 3D prêt | device=%s | glb=%s | galerie=%d | manquants=%s",
        app.state.ml_pipeline.device,
        settings.brain_glb_path.is_file(),
        app.state.gallery.count(),
        app.state.ml_pipeline.missing_artifacts or "aucun",
    )
    yield


def create_app() -> FastAPI:
    settings: Settings = get_settings()
    app = FastAPI(
        title="BrainTumor Lab 3D API",
        version="2.0.0",
        description=(
            "API locale hors ligne de classification IRM 2D, segmentation, explicabilité "
            "et projection anatomique 3D pédagogique (prototype académique, hors usage clinique)."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-LLM-API-Key"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        cfg: Settings = request.app.state.settings
        pipeline: MLPipeline = request.app.state.ml_pipeline
        gallery: GalleryIndex = request.app.state.gallery
        llm_service: LLM3DService = request.app.state.llm_service
        groq_ok, gemini_ok = llm_service.providers_configured()

        return HealthResponse(
            device=pipeline.device,
            models_loaded=pipeline.models_loaded_status(),
            brain_glb_available=cfg.brain_glb_path.is_file(),
            demo_samples_count=gallery.count(),
            brisc_metrics=pipeline.brisc_metrics,
            llm_providers_configured=LLMProvidersConfigured(groq=groq_ok, gemini=gemini_ok),
            calibrated_thresholds=CalibratedThresholds(
                standard=CALIBRATED_STANDARD_THRESHOLD,
                resnet=CALIBRATED_RESNET_THRESHOLD,
                vit=CALIBRATED_VIT_THRESHOLD,
                validated_on_val_split=False,
                provenance_note=THRESHOLDS_PROVENANCE_NOTE,
            ),
            preprocessing_parity_note=PREPROCESSING_PARITY_NOTE,
            missing_artifacts=list(pipeline.missing_artifacts),
        )

    @app.get("/api/artifacts/status")
    def artifacts_status(request: Request) -> dict[str, Any]:
        """Retourne l'état de présence et d'intégrité des artefacts déclarés dans le manifeste."""
        cfg: Settings = request.app.state.settings
        specs = load_artifact_manifest(cfg.artifacts_manifest_path)
        items: list[dict[str, Any]] = []
        for name, spec in specs.items():
            path = cfg.artifacts_dir / name
            # On ne recalcule pas le SHA-256 complet des gros fichiers à chaque appel HTTP ;
            # la vérification SHA-256 complète a lieu au chargement des modèles.
            ok, reason = verify_artifact_file(path, spec=spec, check_sha256=False)
            items.append(
                {
                    "name": spec.name,
                    "role": spec.role,
                    "required": spec.required,
                    "present": ok,
                    "status_detail": reason,
                    "size_bytes": path.stat().st_size if path.is_file() else None,
                    "expected_size_bytes": spec.expected_size_bytes,
                    "sha256_declared": spec.expected_sha256 is not None,
                    "sha256_checked_at_load": cfg.verify_artifact_sha256,
                    "architecture": spec.architecture,
                    "status_note": spec.status_note,
                }
            )
        return {"manifest_found": bool(specs), "artifacts": items}

    @app.get("/api/samples", response_model=SamplesResponse)
    def list_samples(
        request: Request,
        include_truth: bool = Query(
            default=False,
            description="Si false (défaut), masque category, filename réel et ground_truth.",
        ),
    ) -> SamplesResponse:
        gallery: GalleryIndex = request.app.state.gallery
        return SamplesResponse(
            samples=gallery.list_samples(include_truth=include_truth),
            blind_safe=not include_truth,
        )

    @app.get("/api/samples/{sample_id}/ground-truth", response_model=GroundTruthResponse)
    def get_sample_ground_truth(sample_id: str, request: Request) -> GroundTruthResponse:
        gallery: GalleryIndex = request.app.state.gallery
        truth = gallery.get_ground_truth(sample_id)
        if truth is None:
            raise HTTPException(
                status_code=404,
                detail="Échantillon de démonstration introuvable.",
            )
        return truth

    @app.get("/api/samples/{sample_id}/image")
    def get_sample_image(sample_id: str, request: Request) -> Response:
        gallery: GalleryIndex = request.app.state.gallery
        result = gallery.read_image_bytes(sample_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Échantillon de démonstration introuvable.")
        raw_bytes, entry = result
        return Response(
            content=raw_bytes,
            media_type=_guess_image_media_type(entry.file_path),
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.post("/api/predict", response_model=PredictResponse)
    async def predict(
        request: Request,
        file: UploadFile | None = File(default=None),
        sample_id: str | None = Form(default=None),
        llm_provider: str | None = Form(default=None),
        blind_mode: bool = Form(default=False),
        x_llm_api_key: str | None = Header(default=None, alias="X-LLM-API-Key"),
    ) -> PredictResponse:
        cfg: Settings = request.app.state.settings
        pipeline: MLPipeline = request.app.state.ml_pipeline
        gallery: GalleryIndex = request.app.state.gallery
        llm_service: LLM3DService = request.app.state.llm_service

        provider = _normalize_provider(llm_provider)
        cleaned_sample_id = (sample_id or "").strip()

        if file is not None and cleaned_sample_id:
            raise HTTPException(
                status_code=400,
                detail="Fournissez soit un fichier IRM, soit un sample_id, pas les deux.",
            )
        if file is None and not cleaned_sample_id:
            raise HTTPException(
                status_code=400,
                detail="Aucune image IRM fournie (champ 'file' ou 'sample_id' requis).",
            )

        ground_truth: DiagnosticClass | None = None
        if file is not None:
            raw_bytes = await file.read(cfg.max_upload_bytes + 1)
            if len(raw_bytes) > cfg.max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Image trop volumineuse (limite : {cfg.max_upload_mb} Mo).",
                )
            filename = Path(file.filename or "irm_importee.png").name
            source = "upload"
            resolved_sample_id: str | None = None
        else:
            gallery_res = gallery.read_image_bytes(cleaned_sample_id)
            if gallery_res is None:
                raise HTTPException(
                    status_code=404,
                    detail="Échantillon de la galerie introuvable.",
                )
            raw_bytes, entry = gallery_res
            filename = f"coupe_{entry.sample_id}.jpg" if blind_mode else entry.filename
            ground_truth = None if blind_mode else entry.ground_truth
            source = "gallery"
            resolved_sample_id = entry.sample_id

        try:
            ml_result = pipeline.run_prediction(
                raw_bytes=raw_bytes,
                filename=filename,
                source=source,
                sample_id=resolved_sample_id,
                ground_truth=ground_truth,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        annotation_3d = llm_service.generate_annotation(
            spatial=ml_result["spatial_json"],
            provider=provider,
            session_api_key=x_llm_api_key,
        )

        return PredictResponse(
            cache_key=ml_result["cache_key"],
            filename=ml_result["filename"],
            source=ml_result["source"],
            sample_id=ml_result["sample_id"],
            ground_truth=None if blind_mode else ml_result["ground_truth"],
            cropped_image_b64=ml_result["cropped_image_b64"],
            unet_mask_b64=ml_result["unet_mask_b64"],
            agreement=ml_result["agreement"],
            needs_review=ml_result["needs_review"],
            review_reasons=ml_result["review_reasons"],
            vit=ml_result["vit"],
            resnet=ml_result["resnet"],
            spatial_json=ml_result["spatial_json"],
            annotation_3d=annotation_3d,
        )

    @app.post("/api/remap-3d", response_model=AnatomyAnnotation3D)
    def remap_3d(
        payload: Remap3DRequest,
        request: Request,
        x_llm_api_key: str | None = Header(default=None, alias="X-LLM-API-Key"),
    ) -> AnatomyAnnotation3D:
        pipeline: MLPipeline = request.app.state.ml_pipeline
        llm_service: LLM3DService = request.app.state.llm_service

        entry = pipeline.get_cached(payload.cache_key)
        if entry is None:
            raise HTTPException(
                status_code=404,
                detail="Analyse expirée du cache mémoire. Veuillez relancer la prédiction.",
            )
        return llm_service.generate_annotation(
            spatial=entry.spatial_json,
            provider=payload.llm_provider,
            session_api_key=x_llm_api_key,
        )

    @app.post("/api/explain", response_model=ExplainResponse)
    def explain(payload: ExplainRequest, request: Request) -> ExplainResponse:
        pipeline: MLPipeline = request.app.state.ml_pipeline
        try:
            return pipeline.run_explain(
                cache_key=payload.cache_key,
                target_class=payload.target_class,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/brain-model")
    def get_brain_model(request: Request) -> FileResponse:
        cfg: Settings = request.app.state.settings
        glb_path = cfg.brain_glb_path
        if not glb_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Modèle 3D introuvable : placez artifacts/human_brain.glb dans le dossier artifacts/.",
            )
        return FileResponse(
            path=str(glb_path),
            media_type="model/gltf-binary",
            filename="human_brain.glb",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    # Service des fichiers statiques frontend/dist en mode production locale (single-process)
    dist_dir = settings.frontend_dist_dir.resolve()
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> Response:
        if full_path.startswith("api/") or full_path == "api":
            return JSONResponse(status_code=404, content={"detail": "Route API introuvable."})

        if dist_dir.is_dir():
            if full_path:
                candidate = (dist_dir / full_path).resolve()
                if candidate.is_relative_to(dist_dir) and candidate.is_file():
                    return FileResponse(path=str(candidate))
            index_file = dist_dir / "index.html"
            if index_file.is_file():
                return FileResponse(path=str(index_file), media_type="text/html")

        return JSONResponse(
            status_code=200,
            content={
                "app": "BrainTumor Lab 3D",
                "status": "api_only",
                "message": "Build frontend absent (frontend/dist). Exécutez npm run build dans frontend/ ou utilisez Vite dev sur :5173.",
            },
        )

    return app


app = create_app()
