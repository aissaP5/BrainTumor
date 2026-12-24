#!/usr/bin/env python3
"""Télécharge et valide de manière sécurisée les artefacts BRISC 2025 depuis Google Drive."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.artifact_manifest import (  # noqa: E402
    ArtifactSpec,
    atomic_install_artifact,
    load_artifact_manifest,
    verify_artifact_file,
)

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore[assignment]

DEFAULT_DRIVE_URL = (
    "https://drive.google.com/drive/folders/1doZMnb3Ln1p7pp0BupwabM8NDnCsjzAO?usp=drive_link"
)
CORE_CHECKPOINTS: tuple[str, ...] = (
    "tumor_vit_base_best.pt",
    "plane_resnet50_best.pt",
    "tumor_unet_best.pt",
)
CORE_JSON: tuple[str, ...] = ("brisc_unified_metrics.json",)
CORE_FILES: tuple[str, ...] = CORE_CHECKPOINTS + CORE_JSON
KNOWN_META_FILES: tuple[str, ...] = (
    "brisc_cls_split_clean.csv",
    "brisc_seg_split_clean.csv",
    "history_tumor_vit_base.csv",
    "history_plane_resnet50.csv",
    "history_unet_seg.csv",
    "01_courbes_tumor_vit_base.png",
    "02_courbes_plane_resnet50.png",
    "03_courbes_unet_seg.png",
    "04_verification_unified.png",
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MANIFEST_PATH = ARTIFACTS_DIR / "artifacts_manifest.json"
STAGING_DIR = ARTIFACTS_DIR / "_brisc_drive"
META_DIR = ARTIFACTS_DIR / "brisc_meta"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("download_artifacts")


def validate_pt_file(path: Path) -> bool:
    """Vérifie strictement qu'un checkpoint est un state_dict de tenseurs (weights_only=True)."""
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    try:
        import torch

        obj = torch.load(str(path), map_location="cpu", weights_only=True)
        if not isinstance(obj, dict) or not obj:
            logger.warning("Checkpoint rejeté (%s) : format non dict ou vide.", path.name)
            return False

        # Déballe les enveloppes courantes si présentes.
        state_dict = obj
        for key in ("model_state_dict", "state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                state_dict = obj[key]
                break

        if not state_dict or not all(isinstance(v, torch.Tensor) for v in state_dict.values()):
            logger.warning(
                "Checkpoint rejeté (%s) : le state_dict doit contenir uniquement des tenseurs.",
                path.name,
            )
            return False
        return True
    except Exception as exc:
        logger.warning("Checkpoint invalide ou non sécurisé (%s) : %s", path.name, exc)
        return False


def validate_json_file(path: Path) -> bool:
    """Vérifie qu'un fichier JSON existe, n'est pas vide et est un objet JSON valide."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(parsed, dict)
    except Exception as exc:
        logger.warning("JSON invalide (%s) : %s", path.name, exc)
        return False


def _validator_for(path: Path) -> bool:
    if path.suffix.lower() == ".pt":
        return validate_pt_file(path)
    if path.suffix.lower() == ".json":
        return validate_json_file(path)
    return path.is_file() and path.stat().st_size > 0


def is_valid_artifact(
    path: Path,
    spec: ArtifactSpec | None = None,
    *,
    check_sha256: bool = True,
) -> bool:
    """Valide présence, taille, SHA-256 (si déclaré dans le manifeste) et structure."""
    ok, reason = verify_artifact_file(path, spec=spec, check_sha256=check_sha256)
    if not ok:
        if path.exists():
            logger.warning("%s", reason)
        return False
    return _validator_for(path)


def find_staged_file(staging_root: Path, filename: str) -> Path | None:
    """Recherche récursivement un fichier dans le dossier temporaire Google Drive."""
    direct = staging_root / filename
    if direct.is_file():
        return direct
    matches = sorted(staging_root.rglob(filename))
    return matches[0] if matches else None


def copy_meta_files(staging_root: Path, meta_dir: Path, force: bool) -> int:
    """Copie les CSV/PNG de traçabilité BRISC dans artifacts/brisc_meta/."""
    meta_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[Path] = []
    seen_names: set[str] = set()

    for name in KNOWN_META_FILES:
        found = find_staged_file(staging_root, name)
        if found is not None and found.name not in seen_names:
            candidates.append(found)
            seen_names.add(found.name)

    for ext in ("*.csv", "*.png"):
        for path in sorted(staging_root.rglob(ext)):
            if path.is_file() and path.name not in seen_names:
                candidates.append(path)
                seen_names.add(path.name)

    copied = 0
    for src in candidates:
        dst = meta_dir / src.name
        if dst.is_file() and dst.stat().st_size > 0 and not force:
            continue
        shutil.copy2(src, dst)
        copied += 1
        logger.info("Métadonnée copiée : %s", dst.relative_to(PROJECT_ROOT))
    return copied


def print_manual_instructions(url: str, missing: Iterable[str]) -> None:
    """Affiche des instructions claires si Google Drive refuse ou limite l'accès."""
    missing_list = ", ".join(missing) if missing else ", ".join(CORE_FILES)
    logger.error(
        "Impossible de récupérer les artefacts BRISC (%s).\n"
        "Actions recommandées :\n"
        "  1. Ouvrez le dossier Drive : %s\n"
        "  2. Connectez-vous si requis (HTTP 401 si le partage public est désactivé).\n"
        "  3. Placez manuellement les fichiers dans : %s\n"
        "       - %s\n"
        "     (et optionnellement les CSV/PNG dans %s)\n"
        "  4. Relancez ensuite `python scripts/download_artifacts.py --verify-only`.",
        missing_list,
        url,
        ARTIFACTS_DIR,
        "\n       - ".join(CORE_FILES),
        META_DIR,
    )


def verify_local_artifacts(specs: dict[str, ArtifactSpec]) -> int:
    """Vérifie tous les artefacts déclarés dans artifacts_manifest.json sans réseau."""
    if not specs:
        logger.error("Manifeste absent ou vide : %s", MANIFEST_PATH)
        return 1

    ok_count = 0
    missing_required: list[str] = []
    missing_optional: list[str] = []
    for name, spec in specs.items():
        path = ARTIFACTS_DIR / name
        ok, reason = verify_artifact_file(path, spec=spec, check_sha256=True)
        if ok and path.suffix.lower() in (".pt", ".json"):
            if not _validator_for(path):
                ok = False
                reason = f"Validation structurelle échouée pour {name}."
        if ok:
            sha_tag = "SHA-256 vérifié" if spec.expected_sha256 else "SHA-256 non déclaré"
            logger.info("[OK] %s (%s)", name, sha_tag)
            ok_count += 1
        else:
            label = "REQUIS" if spec.required else "OPTIONNEL"
            logger.warning("[%s] %s — %s", label, name, reason)
            if spec.required:
                missing_required.append(name)
            else:
                missing_optional.append(name)

    logger.info(
        "Vérification terminée : %d/%d valides | requis manquants : %s | optionnels manquants : %s",
        ok_count,
        len(specs),
        ", ".join(missing_required) or "aucun",
        ", ".join(missing_optional) or "aucun",
    )
    return 1 if missing_required else 0


def download_brisc_artifacts(url: str, force: bool = False) -> int:
    """Orchestre le téléchargement, la vérification SHA-256 et l'installation atomique."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    specs = load_artifact_manifest(MANIFEST_PATH)

    missing_or_invalid = [
        name
        for name in CORE_FILES
        if force or not is_valid_artifact(ARTIFACTS_DIR / name, spec=specs.get(name))
    ]

    if not missing_or_invalid:
        logger.info(
            "Tous les artefacts BRISC principaux sont déjà présents et valides dans %s.",
            ARTIFACTS_DIR,
        )
        if STAGING_DIR.is_dir():
            copy_meta_files(STAGING_DIR, META_DIR, force=False)
        return 0

    logger.info("Artefacts à récupérer : %s", ", ".join(missing_or_invalid))
    logger.info("Téléchargement depuis Google Drive : %s", url)

    try:
        import gdown
    except ImportError:
        logger.error("Le paquet 'gdown' n'est pas installé (pip install -r requirements.txt).")
        print_manual_instructions(url, missing_or_invalid)
        return 1

    if force and STAGING_DIR.is_dir():
        shutil.rmtree(STAGING_DIR, ignore_errors=True)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    try:
        sig = inspect.signature(gdown.download_folder)
        kwargs: dict[str, object] = {
            "url": url,
            "output": str(STAGING_DIR),
            "quiet": False,
        }
        if "remaining_ok" in sig.parameters:
            kwargs["remaining_ok"] = True
        downloaded = gdown.download_folder(**kwargs)
        if downloaded is None:
            raise RuntimeError("gdown.download_folder n'a retourné aucun fichier.")
    except Exception as exc:
        logger.error("Échec du téléchargement Google Drive : %s", exc)
        print_manual_instructions(url, missing_or_invalid)
        return 1

    still_missing: list[str] = []
    for filename in CORE_FILES:
        dst = ARTIFACTS_DIR / filename
        spec = specs.get(filename)
        if not force and is_valid_artifact(dst, spec=spec):
            logger.info("Déjà valide (ignoré) : %s", filename)
            continue

        src = find_staged_file(STAGING_DIR, filename)
        if src is None:
            logger.error("Fichier introuvable dans le dossier Drive téléchargé : %s", filename)
            still_missing.append(filename)
            continue

        ok, reason = atomic_install_artifact(
            src_path=src,
            dst_path=dst,
            spec=spec,
            validator=_validator_for,
        )
        if not ok:
            logger.error("Installation refusée (%s) : %s", filename, reason)
            still_missing.append(filename)
            continue

        size_mb = dst.stat().st_size / (1024 * 1024)
        logger.info("Validé (weights_only=True) et installé atomiquement : %s (%.2f Mo)", filename, size_mb)

    meta_copied = copy_meta_files(STAGING_DIR, META_DIR, force=force)
    logger.info("Fichiers de métadonnées copiés dans brisc_meta/ : %d", meta_copied)

    if still_missing:
        print_manual_instructions(url, still_missing)
        return 1

    logger.info("Téléchargement et validation BRISC 2025 terminés avec succès.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    if load_dotenv is not None:
        env_path = PROJECT_ROOT / ".env"
        if env_path.is_file():
            load_dotenv(env_path, override=False)

    default_url = os.getenv("BRISC_DRIVE_FOLDER_URL", DEFAULT_DRIVE_URL).strip() or DEFAULT_DRIVE_URL
    parser = argparse.ArgumentParser(
        description="Télécharge et valide les modèles BRISC 2025 depuis Google Drive (weights_only=True)."
    )
    parser.add_argument(
        "--url",
        default=default_url,
        help="URL publique du dossier Google Drive contenant les artefacts BRISC 2025.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retélécharge et écrase les artefacts même s'ils sont déjà valides.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Vérifie uniquement les artefacts locaux présents selon artifacts_manifest.json (hors ligne).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify_only:
        return verify_local_artifacts(load_artifact_manifest(MANIFEST_PATH))
    return download_brisc_artifacts(url=args.url, force=args.force)


if __name__ == "__main__":
    sys.exit(main())
