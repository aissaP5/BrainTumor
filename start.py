#!/usr/bin/env python3
"""Lanceur local hors ligne par défaut de BrainTumor Lab 3D (FastAPI + SPA)."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
FRONTEND_DIST_INDEX = FRONTEND_DIR / "dist" / "index.html"
DOWNLOAD_SCRIPT = PROJECT_ROOT / "scripts" / "download_artifacts.py"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("braintumor_lab.start")


def _detect_device_label() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"CUDA ({torch.cuda.get_device_name(0)})"
        return "CPU (par défaut)"
    except ImportError:
        return "PyTorch absent"


def _check_python_prerequisites() -> list[str]:
    required_modules = ("fastapi", "uvicorn", "torch", "timm", "PIL", "cv2", "pydantic")
    missing: list[str] = []
    for mod in required_modules:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    return missing


def _check_brisc_missing() -> list[str]:
    required = (
        "tumor_vit_base_best.pt",
        "plane_resnet50_best.pt",
        "tumor_unet_best.pt",
        "brisc_unified_metrics.json",
    )
    return [
        name
        for name in required
        if not (ARTIFACTS_DIR / name).is_file() or (ARTIFACTS_DIR / name).stat().st_size == 0
    ]


def maybe_download_brisc(enable_download: bool, force_download: bool) -> None:
    """Ne télécharge JAMAIS implicitement : nécessite --download-brisc ou --force-download."""
    if not enable_download and not force_download:
        missing = _check_brisc_missing()
        if missing:
            logger.info(
                "Mode local hors ligne : artefacts BRISC absents (%s). "
                "Aucun téléchargement réseau effectué. Utilisez --download-brisc pour tenter la récupération.",
                ", ".join(missing),
            )
        return

    missing = _check_brisc_missing()
    if not missing and not force_download:
        logger.info("Artefacts BRISC 2025 déjà présents dans artifacts/.")
        return

    if not DOWNLOAD_SCRIPT.is_file():
        logger.warning("Script introuvable : %s", DOWNLOAD_SCRIPT)
        return

    logger.info(
        "Téléchargement BRISC explicitement demandé (%s)...",
        ", ".join(missing) if missing else "rafraîchissement forcé",
    )
    cmd = [sys.executable, str(DOWNLOAD_SCRIPT)]
    if force_download:
        cmd.append("--force")

    try:
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
        if result.returncode != 0:
            logger.warning(
                "Téléchargement BRISC incomplet (code %d). "
                "L'application démarre en mode dégradé (plan = inconnu, U-Net absent).",
                result.returncode,
            )
    except Exception as exc:
        logger.warning("Échec de lancement de download_artifacts.py : %s", exc)


def ensure_frontend_built(install_frontend: bool, rebuild: bool) -> None:
    """Ne lance npm install que si --install-frontend est explicitement fourni."""
    if FRONTEND_DIST_INDEX.is_file() and not rebuild:
        logger.info("Build frontend détecté : %s", FRONTEND_DIST_INDEX)
        return

    npm_bin = shutil.which("npm.cmd") or shutil.which("npm")
    if npm_bin is None:
        logger.warning(
            "npm introuvable dans le PATH. Build frontend ignoré "
            "(le serveur API reste accessible)."
        )
        return

    node_modules = FRONTEND_DIR / "node_modules"
    if not node_modules.is_dir():
        if not install_frontend:
            logger.warning(
                "frontend/node_modules est absent. Aucune installation réseau automatique effectuée.\n"
                "Exécutez `cd frontend && npm ci` (ou relancez avec `--install-frontend --rebuild-frontend`)."
            )
            return
        logger.info("Installation explicite des dépendances npm dans frontend/...")
        install_res = subprocess.run(
            [npm_bin, "ci", "--no-audit", "--no-fund"],
            cwd=str(FRONTEND_DIR),
            check=False,
        )
        if install_res.returncode != 0:
            logger.warning("npm ci a échoué (code %d).", install_res.returncode)
            return

    if not rebuild and FRONTEND_DIST_INDEX.is_file():
        return

    logger.info("Compilation de production frontend (npm run build)...")
    build_res = subprocess.run(
        [npm_bin, "run", "build"],
        cwd=str(FRONTEND_DIR),
        check=False,
    )
    if build_res.returncode != 0:
        logger.warning("npm run build a échoué (code %d).", build_res.returncode)


def print_startup_summary(host: str, port: int) -> None:
    items = [
        ("ViT-Base principal (4 cls)", ARTIFACTS_DIR / "tumor_vit_base_best.pt", True),
        ("Ajout plane_resnet50", ARTIFACTS_DIR / "plane_resnet50_best.pt", False),
        ("Ajout tumor_unet (seg.)", ARTIFACTS_DIR / "tumor_unet_best.pt", False),
        ("BRISC unified metrics", ARTIFACTS_DIR / "brisc_unified_metrics.json", False),
        ("Ajout maillage 3D Blender", ARTIFACTS_DIR / "human_brain.glb", False),
        ("Galerie test (optionnel)", ARTIFACTS_DIR / "demo_samples" / "manifest.json", False),
    ]
    print("\n" + "=" * 72)
    print("  BrainTumor Lab 3D — Station académique locale (hors ligne par défaut)")
    print("=" * 72)
    print(f"  Matériel détecté : {_detect_device_label()}")
    print("-" * 72)
    for label, path, required in items:
        state = "OK" if path.is_file() and path.stat().st_size > 0 else ("REQUIS" if required else "ABSENT")
        print(f"  [{state:6s}] {label:<26s} ({path.relative_to(PROJECT_ROOT)})")
    frontend_state = "OK" if FRONTEND_DIST_INDEX.is_file() else "ABSENT"
    print(f"  [{frontend_state:6s}] {'Build frontend/dist':<26s} (frontend/dist/index.html)")
    print("-" * 72)
    print(f"  URL locale : http://{host}:{port}")
    print("  Confidentialité : mode LLM 'local' par défaut (aucune requête externe).")
    print("  Note : Prototype académique — hors usage clinique.")
    print("=" * 72 + "\n")


def open_browser_when_ready(url: str, timeout_s: float = 35.0) -> None:
    health_url = f"{url.rstrip('/')}/api/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.5)
    logger.info("Navigateur non ouvert automatiquement (délai /api/health atteint) : %s", url)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Démarre BrainTumor Lab 3D localement sans téléchargement réseau implicite."
    )
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument(
        "--download-brisc",
        action="store_true",
        help="Tente explicitement de télécharger les artefacts BRISC 2025 depuis Google Drive.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="(Obsolète, comportement par défaut) Garantit qu'aucun téléchargement n'est tenté.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Retélécharge explicitement les artefacts BRISC 2025.",
    )
    parser.add_argument(
        "--install-frontend",
        action="store_true",
        help="Installe explicitement les dépendances npm via `npm ci` si node_modules manque.",
    )
    parser.add_argument(
        "--rebuild-frontend",
        action="store_true",
        help="Force `npm run build` dans frontend/.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="N'ouvre pas le navigateur automatiquement.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(PROJECT_ROOT)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    missing_py = _check_python_prerequisites()
    if missing_py:
        logger.error(
            "Dépendances Python manquantes : %s.\nExécutez : pip install -r requirements.txt",
            ", ".join(missing_py),
        )
        return 1

    if args.skip_download and (args.download_brisc or args.force_download):
        logger.info("--skip-download prioritaire : aucun téléchargement BRISC effectué.")
        enable_download = False
        force_download = False
    else:
        enable_download = args.download_brisc
        force_download = args.force_download

    maybe_download_brisc(enable_download=enable_download, force_download=force_download)
    ensure_frontend_built(install_frontend=args.install_frontend, rebuild=args.rebuild_frontend)
    print_startup_summary(args.host, args.port)

    import uvicorn

    if not args.no_browser:
        url = f"http://{args.host}:{args.port}"
        thread = threading.Thread(
            target=open_browser_when_ready,
            args=(url,),
            daemon=True,
        )
        thread.start()

    uvicorn.run(
        "backend.main:app",
        host=args.host,
        port=args.port,
        reload=False,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
