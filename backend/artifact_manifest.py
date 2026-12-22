"""Gestion centralisée des artefacts : manifeste, SHA-256, taille et installation atomique."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArtifactSpec:
    name: str
    role: str
    required: bool
    source_url: str | None
    expected_size_bytes: int | None
    expected_sha256: str | None
    architecture: str | None = None
    status_note: str | None = None


def compute_sha256(path: Path) -> str:
    """Calcule le SHA-256 en streaming (faible empreinte mémoire)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def load_artifact_manifest(manifest_path: Path) -> dict[str, ArtifactSpec]:
    """Charge artifacts/artifacts_manifest.json s'il existe."""
    if not manifest_path.is_file():
        logger.warning("Manifeste d'artefacts introuvable : %s", manifest_path)
        return {}
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = raw.get("artifacts", {}) if isinstance(raw, dict) else {}
    specs: dict[str, ArtifactSpec] = {}
    for name, meta in entries.items():
        if not isinstance(meta, dict):
            continue
        size_raw = meta.get("expected_size_bytes")
        sha_raw = meta.get("expected_sha256")
        specs[str(name)] = ArtifactSpec(
            name=str(name),
            role=str(meta.get("role", "unknown")),
            required=bool(meta.get("required", False)),
            source_url=str(meta["source_url"]).strip() if meta.get("source_url") else None,
            expected_size_bytes=int(size_raw) if isinstance(size_raw, int) and size_raw > 0 else None,
            expected_sha256=str(sha_raw).strip().lower() if isinstance(sha_raw, str) and sha_raw.strip() else None,
            architecture=str(meta["architecture"]) if meta.get("architecture") else None,
            status_note=str(meta["status_note"]) if meta.get("status_note") else None,
        )
    return specs


def verify_artifact_file(
    path: Path,
    spec: ArtifactSpec | None = None,
    *,
    check_sha256: bool = True,
) -> tuple[bool, str]:
    """Vérifie présence, taille et SHA-256 (si renseigné dans le manifeste)."""
    if not path.is_file():
        return False, f"Fichier absent : {path.name}"
    actual_size = path.stat().st_size
    if actual_size == 0:
        return False, f"Fichier vide : {path.name}"
    if spec is not None:
        if spec.expected_size_bytes is not None and actual_size != spec.expected_size_bytes:
            return (
                False,
                f"Taille inattendue pour {path.name} ({actual_size} octets != {spec.expected_size_bytes}).",
            )
        if check_sha256 and spec.expected_sha256 is not None:
            actual_sha = compute_sha256(path)
            if actual_sha != spec.expected_sha256:
                return (
                    False,
                    f"Empreinte SHA-256 invalide pour {path.name} "
                    f"(reçu {actual_sha[:12]}…, attendu {spec.expected_sha256[:12]}…).",
                )
    return True, "ok"


def atomic_install_artifact(
    src_path: Path,
    dst_path: Path,
    spec: ArtifactSpec | None = None,
    validator: Any | None = None,
) -> tuple[bool, str]:
    """Copie et valide un artefact dans un fichier .tmp avant remplacement atomique."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    try:
        shutil.copy2(src_path, tmp_path)
        ok, reason = verify_artifact_file(tmp_path, spec=spec, check_sha256=True)
        if not ok:
            tmp_path.unlink(missing_ok=True)
            return False, reason
        if callable(validator) and not validator(tmp_path):
            tmp_path.unlink(missing_ok=True)
            return False, f"Validation structurelle échouée pour {dst_path.name}."
        os.replace(tmp_path, dst_path)
        return True, "ok"
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        return False, f"Erreur installation atomique {dst_path.name} : {exc}"
