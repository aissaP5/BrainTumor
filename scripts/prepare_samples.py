#!/usr/bin/env python3
"""Construit la galerie de démonstration hors-entraînement (50 coupes test)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPLIT_CSV = PROJECT_ROOT / "artifacts" / "dataset_split_clean.csv"
DEFAULT_PREDS_CSV = PROJECT_ROOT / "artifacts" / "test_predictions.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "demo_samples"

DIAGNOSTIC_CLASSES: tuple[str, ...] = ("glioma", "meningioma", "notumor", "pituitary")
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("prepare_samples")


def normalize_key(raw: str) -> str:
    """Normalise une clé relative en format POSIX minuscule."""
    cleaned = raw.strip().replace("\\", "/").lstrip("/")
    return re.sub(r"/+", "/", cleaned).lower()


def tail_three(key: str) -> str:
    parts = [p for p in key.split("/") if p]
    return "/".join(parts[-3:]) if len(parts) >= 3 else key


def compute_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def pick_col(row: dict[str, str], candidates: tuple[str, ...]) -> str:
    lower_map = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k is not None}
    for cand in candidates:
        if cand in lower_map and lower_map[cand] != "":
            return lower_map[cand]
    return ""


def safe_float(val: str, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def normalize_label(raw: str) -> str:
    label = raw.strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "glioma": "glioma",
        "glioma_tumor": "glioma",
        "meningioma": "meningioma",
        "meningioma_tumor": "meningioma",
        "notumor": "notumor",
        "no_tumor": "notumor",
        "normal": "notumor",
        "pituitary": "pituitary",
        "pituitary_tumor": "pituitary",
    }
    return mapping.get(label, label)


def safe_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    return slug.strip("._") or "sample"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def index_dataset_files(dataset_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """Indexe toutes les images du dataset par clé relative complète et suffixe 3 segments."""
    by_full: dict[str, Path] = {}
    by_tail3: dict[str, Path] = {}
    for path in dataset_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = normalize_key(str(path.relative_to(dataset_dir)))
        by_full[rel] = path
        t3 = tail_three(rel)
        by_tail3.setdefault(t3, path)
    return by_full, by_tail3


def build_split_lookup(
    split_rows: list[dict[str, str]],
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Indexe dataset_split_clean.csv strictement sur le split test."""
    by_key: dict[str, dict[str, str]] = {}
    by_md5: dict[str, dict[str, str]] = {}

    for row in split_rows:
        split_val = pick_col(row, ("split", "subset", "assigned_split", "partition")).lower()
        if split_val and split_val != "test":
            continue

        orig_split = pick_col(row, ("orig_split", "original_split", "folder"))
        label = normalize_label(pick_col(row, ("label", "class", "true_label", "ground_truth")))
        filename = pick_col(row, ("filename", "file_name", "name"))
        rel_raw = pick_col(row, ("rel_key", "relative_path", "rel_path", "path", "filepath"))
        md5_val = pick_col(row, ("md5", "md5_hash", "file_md5", "hash")).lower()

        if orig_split and label and filename:
            key = normalize_key(f"{orig_split}/{label}/{filename}")
        elif rel_raw:
            key = tail_three(normalize_key(rel_raw))
        else:
            key = ""

        entry = {
            "key": key,
            "orig_split": orig_split,
            "label": label,
            "filename": filename or (Path(rel_raw).name if rel_raw else ""),
            "md5": md5_val,
        }
        if key:
            by_key[key] = entry
        if md5_val:
            by_md5[md5_val] = entry

    return by_key, by_md5


def save_compact_image(src: Path, dst: Path, max_side: int) -> None:
    """Réenregistre une coupe propre (EXIF corrigé, RGB, dimension bornée)."""
    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA"):
            bg = Image.new("RGB", img.size, (0, 0, 0))
            alpha = img.split()[-1]
            bg.paste(img.convert("RGB"), mask=alpha)
            rgb = bg
        else:
            rgb = img.convert("RGB")
        w, h = rgb.size
        longest = max(w, h)
        if longest > max_side:
            ratio = max_side / float(longest)
            rgb = rgb.resize((max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))), Image.Resampling.LANCZOS)
        rgb.save(dst, format="JPEG", quality=92, optimize=True)


def classify_outcome(gt: str, vit_pred: str, resnet_pred: str, raw_cat: str) -> str:
    cat = raw_cat.strip().lower()
    if cat in {"vit_wins", "resnet_wins", "both_wrong", "both_ok", "clean"}:
        return "clean" if cat == "both_ok" else cat
    vit_ok = vit_pred == gt
    resnet_ok = resnet_pred == gt
    if vit_ok and resnet_ok:
        return "clean"
    if vit_ok and not resnet_ok:
        return "vit_wins"
    if resnet_ok and not vit_ok:
        return "resnet_wins"
    return "both_wrong"


def resolve_source_file(
    rel_key: str,
    expected_md5: str,
    by_full: dict[str, Path],
    by_tail3: dict[str, Path],
    md5_cache: dict[Path, str],
    md5_index: dict[str, Path],
    dataset_files: list[Path],
) -> tuple[Path | None, str]:
    """Résout le fichier par clé relative d'abord, vérifie/replie par MD5."""
    candidate: Path | None = None
    if rel_key:
        candidate = by_full.get(rel_key) or by_tail3.get(tail_three(rel_key))

    if candidate is not None:
        actual_md5 = md5_cache.get(candidate)
        if actual_md5 is None:
            actual_md5 = compute_md5(candidate)
            md5_cache[candidate] = actual_md5
        if not expected_md5 or actual_md5 == expected_md5:
            return candidate, actual_md5
        logger.warning(
            "Divergence MD5 sur %s (attendu %s, trouvé %s) — repli par MD5.",
            rel_key,
            expected_md5[:8],
            actual_md5[:8],
        )

    if expected_md5:
        if not md5_index:
            logger.info("Construction de l'index MD5 sur %d fichiers...", len(dataset_files))
            for fpath in dataset_files:
                digest = md5_cache.get(fpath)
                if digest is None:
                    digest = compute_md5(fpath)
                    md5_cache[fpath] = digest
                md5_index.setdefault(digest, fpath)
        fallback = md5_index.get(expected_md5)
        if fallback is not None:
            return fallback, expected_md5

    return None, ""


def prepare_samples(
    dataset_dir: Path,
    split_csv: Path,
    preds_csv: Path,
    output_dir: Path,
    max_clean_per_class: int = 3,
    max_side: int = 512,
) -> int:
    if not dataset_dir.is_dir():
        logger.error("Dossier dataset introuvable : %s", dataset_dir)
        return 1
    if not split_csv.is_file() or not preds_csv.is_file():
        logger.error(
            "CSV requis manquants. Attendus : %s et %s",
            split_csv,
            preds_csv,
        )
        return 1

    split_rows = read_csv_rows(split_csv)
    pred_rows = read_csv_rows(preds_csv)
    split_by_key, split_by_md5 = build_split_lookup(split_rows)

    if not split_by_key and not split_by_md5:
        logger.error("Aucune ligne 'test' détectée dans %s.", split_csv)
        return 1

    by_full, by_tail3 = index_dataset_files(dataset_dir)
    all_dataset_files = sorted(by_full.values())
    md5_cache: dict[Path, str] = {}
    md5_index: dict[str, Path] = {}

    logger.info(
        "Indexé %d images dans %s (%d lignes test dans split CSV).",
        len(all_dataset_files),
        dataset_dir,
        len(split_by_key),
    )

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped_non_test = 0

    for row in pred_rows:
        orig_split = pick_col(row, ("orig_split", "original_split", "folder"))
        gt = normalize_label(pick_col(row, ("ground_truth", "true_label", "label", "target")))
        filename = pick_col(row, ("filename", "file_name", "name"))
        rel_raw = pick_col(row, ("rel_key", "relative_path", "rel_path", "path", "filepath"))
        md5_val = pick_col(row, ("md5", "md5_hash", "file_md5", "hash")).lower()

        if orig_split and gt and filename:
            rel_key = normalize_key(f"{orig_split}/{gt}/{filename}")
        elif rel_raw:
            rel_key = tail_three(normalize_key(rel_raw))
        else:
            rel_key = ""

        # Barrière anti-fuite : chaque ligne doit appartenir explicitement au split test.
        split_entry = split_by_key.get(tail_three(rel_key)) if rel_key else None
        if split_entry is None and md5_val:
            split_entry = split_by_md5.get(md5_val)
        if split_entry is None:
            skipped_non_test += 1
            continue

        expected_md5 = md5_val or split_entry.get("md5", "")
        if not gt:
            gt = split_entry.get("label", "")
        if gt not in DIAGNOSTIC_CLASSES:
            continue

        vit_pred = normalize_label(pick_col(row, ("vit_pred", "vit_base_pred", "vit_class", "pred_vit")))
        resnet_pred = normalize_label(pick_col(row, ("resnet_pred", "resnet50_pred", "resnet_class", "pred_resnet")))
        vit_conf = safe_float(
            pick_col(row, ("vit_conf", "vit_confidence", "vit_prob", "vit_base_p_tumor")), 0.0
        )
        resnet_conf = safe_float(
            pick_col(row, ("resnet_conf", "resnet_confidence", "resnet_prob", "resnet50_p_tumor")), 0.0
        )
        raw_cat = pick_col(row, ("category", "outcome", "bucket", "group"))

        category = classify_outcome(gt, vit_pred, resnet_pred, raw_cat)
        buckets[category].append(
            {
                "rel_key": split_entry.get("key") or rel_key,
                "orig_filename": filename or split_entry.get("filename") or Path(rel_key).name,
                "expected_md5": expected_md5,
                "category": category,
                "ground_truth": gt,
                "vit_pred": vit_pred or gt,
                "resnet_pred": resnet_pred or gt,
                "vit_conf": vit_conf,
                "resnet_conf": resnet_conf,
            }
        )

    if skipped_non_test:
        logger.warning(
            "%d lignes ignorées car non confirmées dans le split test.",
            skipped_non_test,
        )

    selected: list[dict[str, Any]] = []
    for cat in ("vit_wins", "resnet_wins", "both_wrong"):
        selected.extend(buckets.get(cat, []))

    clean_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in buckets.get("clean", []):
        clean_by_class[item["ground_truth"]].append(item)

    for cls_name in DIAGNOSTIC_CLASSES:
        ranked = sorted(
            clean_by_class.get(cls_name, []),
            key=lambda x: (min(x["vit_conf"], x["resnet_conf"]), x["vit_conf"] + x["resnet_conf"]),
            reverse=True,
        )
        selected.extend(ranked[:max_clean_per_class])

    output_dir.mkdir(parents=True, exist_ok=True)
    for old_img in output_dir.glob("*.jpg"):
        old_img.unlink(missing_ok=True)

    manifest_samples: list[dict[str, Any]] = []
    counts: dict[str, int] = {"vit_wins": 0, "resnet_wins": 0, "both_wrong": 0, "clean": 0}
    unresolved = 0

    for idx, item in enumerate(selected, start=1):
        src_path, actual_md5 = resolve_source_file(
            rel_key=item["rel_key"],
            expected_md5=item["expected_md5"],
            by_full=by_full,
            by_tail3=by_tail3,
            md5_cache=md5_cache,
            md5_index=md5_index,
            dataset_files=all_dataset_files,
        )
        if src_path is None:
            unresolved += 1
            logger.warning("Fichier test introuvable : %s", item["rel_key"])
            continue

        sample_id = f"{item['category']}_{counts[item['category']] + 1:03d}"
        stem = safe_slug(Path(item["orig_filename"]).stem)[:48]
        out_name = f"{sample_id}_{stem}.jpg"
        dst_path = output_dir / out_name
        save_compact_image(src_path, dst_path, max_side=max_side)

        counts[item["category"]] = counts.get(item["category"], 0) + 1
        manifest_samples.append(
            {
                "id": sample_id,
                "order": idx,
                "filename": out_name,
                "orig_filename": item["orig_filename"],
                "rel_key": item["rel_key"],
                "md5": actual_md5,
                "category": item["category"],
                "ground_truth": item["ground_truth"],
                "vit_pred": item["vit_pred"],
                "resnet_pred": item["resnet_pred"],
                "vit_conf": round(item["vit_conf"], 6),
                "resnet_conf": round(item["resnet_conf"], 6),
            }
        )

    manifest = {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_dataset": "masoudnickparvar/brain-tumor-mri-dataset-v2",
        "total": len(manifest_samples),
        "counts": counts,
        "unresolved": unresolved,
        "samples": manifest_samples,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Galerie créée : %d images (%s) -> %s",
        len(manifest_samples),
        counts,
        manifest_path,
    )
    return 0 if manifest_samples else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prépare 50 coupes IRM du split test verrouillé pour la galerie locale."
    )
    parser.add_argument("--dataset-dir", required=True, type=Path, help="Dossier racine du dataset MRI.")
    parser.add_argument("--split-csv", type=Path, default=DEFAULT_SPLIT_CSV)
    parser.add_argument("--preds-csv", type=Path, default=DEFAULT_PREDS_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-clean-per-class", type=int, default=3)
    parser.add_argument("--max-side", type=int, default=512)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    return prepare_samples(
        dataset_dir=args.dataset_dir.expanduser().resolve(),
        split_csv=args.split_csv.expanduser().resolve(),
        preds_csv=args.preds_csv.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        max_clean_per_class=max(1, args.max_clean_per_class),
        max_side=max(224, args.max_side),
    )


if __name__ == "__main__":
    sys.exit(main())
