"""Index sécurisé de la galerie de test hors-entraînement (anti path-traversal + mode aveugle)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from backend.config import DIAGNOSTIC_CLASSES, Settings
from backend.schemas import DiagnosticClass, GroundTruthResponse, SampleItem

logger = logging.getLogger(__name__)

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class ManifestEntry:
    sample_id: str
    filename: str
    category: str
    ground_truth: DiagnosticClass
    plane_code: str | None
    file_path: Path


class GalleryIndex:
    """Charge artifacts/demo_samples/manifest.json et résout uniquement des IDs validés."""

    def __init__(self, settings: Settings) -> None:
        self.base_dir = settings.demo_samples_dir.resolve()
        self.manifest_path = settings.demo_manifest_path
        self._entries: list[ManifestEntry] = []
        self._by_id: dict[str, ManifestEntry] = {}
        self._load_manifest()

    def _load_manifest(self) -> None:
        if not self.manifest_path.is_file():
            logger.info("Galerie absente (%s) — mode import direct uniquement.", self.manifest_path)
            return

        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("manifest.json illisible : %s", exc)
            return

        raw_samples = data.get("samples", []) if isinstance(data, dict) else []
        if not isinstance(raw_samples, list):
            logger.warning("manifest.json invalide (champ 'samples' non liste).")
            return

        loaded: list[ManifestEntry] = []
        by_id: dict[str, ManifestEntry] = {}
        for item in raw_samples:
            if not isinstance(item, dict):
                continue
            sample_id = str(item.get("id", "")).strip()
            filename = str(item.get("filename", "")).strip()
            category = str(item.get("category", "clean")).strip() or "clean"
            gt = str(item.get("ground_truth", "")).strip().lower()
            if gt == "no_tumor":
                gt = "notumor"
            plane_code_raw = item.get("plane_code")
            plane_code = str(plane_code_raw).strip().lower() if isinstance(plane_code_raw, str) and plane_code_raw.strip() else None

            if not SAFE_ID_RE.match(sample_id) or not filename:
                continue
            if gt not in DIAGNOSTIC_CLASSES:
                continue
            if "/" in filename or "\\" in filename or ".." in filename:
                continue

            resolved = (self.base_dir / filename).resolve()
            if not resolved.is_relative_to(self.base_dir) or not resolved.is_file():
                continue

            entry = ManifestEntry(
                sample_id=sample_id,
                filename=filename,
                category=category,
                ground_truth=gt,  # type: ignore[arg-type]
                plane_code=plane_code,
                file_path=resolved,
            )
            loaded.append(entry)
            by_id[sample_id] = entry

        self._entries = loaded
        self._by_id = by_id
        logger.info("Galerie de démonstration chargée : %d coupes test.", len(self._entries))

    def count(self) -> int:
        return len(self._entries)

    def list_samples(self, include_truth: bool = False) -> list[SampleItem]:
        """Retourne les échantillons sans exposer la vérité terrain par défaut (mode aveugle sûr)."""
        return [
            SampleItem(
                id=entry.sample_id,
                filename=entry.filename if include_truth else f"coupe_{entry.sample_id}.jpg",
                category=entry.category if include_truth else None,
                ground_truth=entry.ground_truth if include_truth else None,
                plane_code=entry.plane_code if include_truth else None,
                thumbnail_url=f"/api/samples/{entry.sample_id}/image",
            )
            for entry in self._entries
        ]

    def get_entry(self, sample_id: str) -> ManifestEntry | None:
        if not SAFE_ID_RE.match(sample_id):
            return None
        return self._by_id.get(sample_id)

    def get_ground_truth(self, sample_id: str) -> GroundTruthResponse | None:
        entry = self.get_entry(sample_id)
        if entry is None:
            return None
        return GroundTruthResponse(
            sample_id=entry.sample_id,
            category=entry.category,
            ground_truth=entry.ground_truth,
        )

    def read_image_bytes(self, sample_id: str) -> tuple[bytes, ManifestEntry] | None:
        entry = self.get_entry(sample_id)
        if entry is None:
            return None
        if not entry.file_path.is_file() or not entry.file_path.resolve().is_relative_to(self.base_dir):
            return None
        return entry.file_path.read_bytes(), entry
