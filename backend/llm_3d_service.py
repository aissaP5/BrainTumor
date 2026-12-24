"""Service LLM texte-seulement (Groq / Gemini) avec repli déterministe local garanti."""

from __future__ import annotations

import json
import logging
import re

from pydantic import ValidationError

from backend.anatomy_mapper import map_spatial_to_3d_local, validate_and_clamp_annotation
from backend.config import Settings, TUMOR_RADIUS_MAX, TUMOR_RADIUS_MIN
from backend.schemas import (
    AnatomyAnnotation3D,
    LLMAnatomyDraft,
    LLMProvider,
    SpatialJSON,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = f"""Tu es un assistant pédagogique en neuro-imagerie et anatomie 3D pour une soutenance d'ingénierie en français.
Tu reçois UNIQUEMENT un JSON structuré issu d'un pipeline PyTorch local (aucune image brute).
Le moteur géométrique déterministe local fait autorité sur les coordonnées 3D finales : tu enrichis principalement les descriptions pédagogiques, les relations anatomiques et le résumé.

Conventions du maillage Blender `human_brain.glb` (repère droitier en mètres) :
- +X : Hémisphère gauche (`SM_Cerebrum_L.001`, X:[+0.0005, +0.0699], Y:[-0.0368, +0.0585], Z:[-0.0865, +0.0849])
- -X : Hémisphère droit (`SM_Cerebrum_R.001`, X:[-0.0680, -0.0005], Y:[-0.0370, +0.0590], Z:[-0.0834, +0.0871])
- Cervelet (`SM_Cerebellum.001`, X:[-0.0465, +0.0465], Y:[-0.0548, -0.0081], Z:[-0.0654, -0.0092])
- Tronc cérébral / base sellaire (`SM_Brainstem.001`, X:[-0.0269, +0.0269], Y:[-0.0722, -0.0069], Z:[-0.0300, +0.0618])
- +Y = Supérieur, -Y = Inférieur, +Z = Antérieur (frontal), -Z = Postérieur (occipital / cervelet).

Règles strictes :
1. Réponds UNIQUEMENT par un objet JSON valide respectant exactement les clés :
   `has_tumor` (bool), `primary_region` (str), `hemisphere` ("right"|"left"|"midline"|"indeterminate_sagittal"|"unknown"),
   `target_mesh_node` (un des 4 nœuds ci-dessus), `position_3d_meters` ([x,y,z] float en mètres),
   `radius_meters` (float strictement entre {TUMOR_RADIUS_MIN:.3f} et {TUMOR_RADIUS_MAX:.3f}), `uncertainty_note` (str en français),
   `nearby_structures` (liste de 0 à 4 objets avec `name`, `mesh_node`, `anchor_3d_meters`, `role`, `relation`),
   `pedagogical_summary_fr` (3 à 4 phrases concises en français adaptées à une soutenance académique).
2. Si `plane == "unknown"` (plan de coupe inconnu), mets `hemisphere: "unknown"`, `nearby_structures: []` et n'invente aucune latéralité ni orientation antéro-postérieure.
3. Si `localization_trigger == "none"`, mets `has_tumor: false`, `nearby_structures: []` et explique sobrement.
4. Pour `tumor_class == "pituitary"`, ancre près de la région sellaire `[0.0, -0.024, 0.015]` m (`SM_Brainstem.001`, `hemisphere: "midline"`).
5. Pour `plane == "sagittal"`, utilise `hemisphere: "indeterminate_sagittal"` et rappelle que la latéralité est indéterminable sur coupe unique.
6. Si `localization_source == "vit_gradcam_fallback"`, mentionne explicitement qu'un Grad-CAM est une approximation et NON un masque de segmentation.
7. Si `vit_confidence < 0.85`, signale la confiance softmax modérée et la nécessité d'une revue humaine.
8. Ton académique, prudent, honnête : jamais d'affirmation clinique diagnostique. La tâche principale est la classification ViT-Base (BRISC 2025) ; l'orientation et la 3D sont des ajouts pédagogiques.
"""


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _sanitize_error_reason(exc: Exception, provider_label: str, secret_key: str) -> str:
    """Produit une raison de repli française concise sans jamais exposer la clé API."""
    msg = str(exc)
    if secret_key:
        msg = msg.replace(secret_key, "***")
    low = msg.lower()
    if "401" in low or "unauthorized" in low or "invalid api key" in low or "api_key_invalid" in low:
        return f"Clé API {provider_label} invalide ou refusée — repli local activé."
    if "404" in low or "not found" in low or "model_not_found" in low:
        return f"Modèle {provider_label} introuvable (vérifiez la variable *_MODEL) — repli local activé."
    if "429" in low or "rate limit" in low or "quota" in low or "resource_exhausted" in low:
        return f"Quota ou limite de débit {provider_label} atteint — repli local activé."
    if "timeout" in low or "timed out" in low:
        return f"Délai dépassé ({provider_label}) — repli local activé."
    if "connection" in low or "network" in low or "dns" in low or "failed to establish" in low:
        return f"Réseau indisponible pour {provider_label} — repli local activé."
    if isinstance(exc, (ValidationError, json.JSONDecodeError)):
        return f"Réponse JSON {provider_label} non conforme au schéma — repli local activé."
    return f"Indisponibilité {provider_label} — repli local déterministe activé."


class LLM3DService:
    """Orchestre les appels texte-seulement Groq/Gemini avec fallback local sûr."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def providers_configured(self) -> tuple[bool, bool]:
        return bool(self.settings.groq_api_key), bool(self.settings.gemini_api_key)

    def resolve_api_key(self, provider: LLMProvider, session_api_key: str | None) -> str:
        header_key = (session_api_key or "").strip()
        if header_key:
            return header_key
        if provider == "groq":
            return self.settings.groq_api_key
        if provider == "gemini":
            return self.settings.gemini_api_key
        return ""

    def _build_user_prompt(self, spatial: SpatialJSON) -> str:
        payload = json.dumps(spatial.model_dump(mode="json"), ensure_ascii=False, indent=2)
        return (
            "Voici la télémétrie spatiale extraite localement par PyTorch (aucune image). "
            "Produis l'annotation anatomique 3D JSON :\n"
            f"{payload}"
        )

    def _call_groq(self, spatial: SpatialJSON, api_key: str) -> AnatomyAnnotation3D:
        from groq import Groq

        client = Groq(
            api_key=api_key,
            timeout=self.settings.llm_timeout_seconds,
            max_retries=1,
        )
        completion = client.chat.completions.create(
            model=self.settings.groq_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self._build_user_prompt(spatial)},
            ],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        raw_content = completion.choices[0].message.content or ""
        cleaned = _strip_code_fences(raw_content)
        draft = LLMAnatomyDraft.model_validate_json(cleaned)
        return validate_and_clamp_annotation(draft, spatial, llm_source="groq", fallback_reason=None)

    def _call_gemini(self, spatial: SpatialJSON, api_key: str) -> AnatomyAnnotation3D:
        from google import genai
        from google.genai import types

        timeout_ms = int(self.settings.llm_timeout_seconds * 1000)
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        response = client.models.generate_content(
            model=self.settings.gemini_model,
            contents=self._build_user_prompt(spatial),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=LLMAnatomyDraft,
                temperature=0.2,
            ),
        )
        raw_text = response.text or ""
        cleaned = _strip_code_fences(raw_text)
        draft = LLMAnatomyDraft.model_validate_json(cleaned)
        return validate_and_clamp_annotation(draft, spatial, llm_source="gemini", fallback_reason=None)

    def generate_annotation(
        self,
        spatial: SpatialJSON,
        provider: LLMProvider | None = None,
        session_api_key: str | None = None,
    ) -> AnatomyAnnotation3D:
        """Génère une annotation 3D validée; ne lève jamais HTTP 500 sur panne LLM."""
        chosen: LLMProvider = provider or "local"
        if chosen == "local":
            return map_spatial_to_3d_local(spatial, fallback_reason=None)

        api_key = self.resolve_api_key(chosen, session_api_key)
        label = "Groq" if chosen == "groq" else "Gemini"
        if not api_key:
            return map_spatial_to_3d_local(
                spatial,
                fallback_reason=(
                    f"Aucune clé API {label} fournie (.env ou clé de session) — "
                    "cartographie locale déterministe utilisée."
                ),
            )

        try:
            if chosen == "groq":
                return self._call_groq(spatial, api_key)
            return self._call_gemini(spatial, api_key)
        except Exception as exc:
            reason = _sanitize_error_reason(exc, label, api_key)
            logger.warning("Repli local après échec %s : %s", label, type(exc).__name__)
            return map_spatial_to_3d_local(spatial, fallback_reason=reason)
