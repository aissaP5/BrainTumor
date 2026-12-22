#!/usr/bin/env python3
"""Audit reproductible du split dataset (fuites group_id/MD5/pHash, orig_split et chemins)."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SPLIT_CSV = ARTIFACTS_DIR / "dataset_split_clean.csv"
TEST_PRED_CSV = ARTIFACTS_DIR / "test_predictions.csv"
OUT_JSON = ARTIFACTS_DIR / "reports" / "dataset_audit.json"


def _is_absolute_any_os(raw_path: str) -> bool:
    if not raw_path:
        return False
    return PurePosixPath(raw_path).is_absolute() or PureWindowsPath(raw_path).is_absolute()


def _parse_phash_int(raw: str) -> int | None:
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    try:
        return int(cleaned, 16)
    except ValueError:
        return None


def _count_cross_split_near_phash(
    split_hashes: dict[str, list[int]],
    max_hamming: int = 4,
) -> dict[str, int]:
    """Compte les paires inter-splits avec distance de Hamming <= max_hamming (recherche bornée)."""
    splits = sorted(split_hashes.keys())
    near_pairs: dict[str, int] = {}
    for i, s1 in enumerate(splits):
        vals1 = list(set(split_hashes[s1]))
        for s2 in splits[i + 1 :]:
            vals2 = list(set(split_hashes[s2]))
            # Utilise une recherche rapide si le volume reste raisonnable (<= 6000 x 1500).
            hits = 0
            for h1 in vals1:
                for h2 in vals2:
                    if (h1 ^ h2).bit_count() <= max_hamming:
                        hits += 1
            near_pairs[f"{s1}_vs_{s2}"] = hits
    return near_pairs


def run_audit(
    split_csv: Path = SPLIT_CSV,
    test_pred_csv: Path = TEST_PRED_CSV,
    out_json: Path = OUT_JSON,
    max_hamming: int = 4,
) -> dict[str, Any]:
    if not split_csv.is_file():
        raise FileNotFoundError(f"Split introuvable : {split_csv}")

    rows: list[dict[str, str]] = []
    with split_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        for row in reader:
            rows.append(row)

    splits_count: Counter[str] = Counter()
    class_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    orig_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    mode_counts: Counter[str] = Counter()

    group_by_split: dict[str, set[str]] = defaultdict(set)
    md5_by_split: dict[str, set[str]] = defaultdict(set)
    phash_by_split: dict[str, set[str]] = defaultdict(set)
    phash_int_by_split: dict[str, list[int]] = defaultdict(list)

    abs_paths_count = 0
    seen_orig_splits: Counter[str] = Counter()

    for row in rows:
        sp = row.get("split", "").strip()
        lbl = row.get("label", "").strip()
        orig = row.get("orig_split", "").strip()
        mode = row.get("mode", "").strip()
        gid = row.get("group_id", "").strip()
        md5 = row.get("md5", "").strip().lower()
        ph = row.get("phash", "").strip().lower()
        fp = row.get("filepath", "").strip()

        splits_count[sp] += 1
        class_by_split[sp][lbl] += 1
        orig_by_split[sp][orig] += 1
        seen_orig_splits[orig] += 1
        mode_counts[mode] += 1

        if gid:
            group_by_split[sp].add(gid)
        if md5:
            md5_by_split[sp].add(md5)
        if ph:
            phash_by_split[sp].add(ph)
            parsed = _parse_phash_int(ph)
            if parsed is not None:
                phash_int_by_split[sp].append(parsed)
        if _is_absolute_any_os(fp):
            abs_paths_count += 1

    def _pair_overlaps(bucket: dict[str, set[str]]) -> dict[str, int]:
        keys = sorted(bucket.keys())
        out: dict[str, int] = {}
        for i, k1 in enumerate(keys):
            for k2 in keys[i + 1 :]:
                out[f"{k1}_vs_{k2}"] = len(bucket[k1] & bucket[k2])
        return out

    group_overlap = _pair_overlaps(group_by_split)
    md5_overlap = _pair_overlaps(md5_by_split)
    phash_exact_overlap = _pair_overlaps(phash_by_split)
    phash_near_overlap = _count_cross_split_near_phash(phash_int_by_split, max_hamming=max_hamming)

    class_proportions: dict[str, dict[str, float]] = {}
    for sp, counter in class_by_split.items():
        total = max(1, sum(counter.values()))
        class_proportions[sp] = {
            cls: round(cnt / total, 4) for cls, cnt in sorted(counter.items())
        }

    test_orig_mixed = len(orig_by_split.get("test", {})) > 1
    test_pred_rows = 0
    test_pred_columns: list[str] = []
    if test_pred_csv.is_file():
        with test_pred_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            test_pred_columns = list(reader.fieldnames or [])
            for _ in reader:
                test_pred_rows += 1

    warnings: list[str] = []
    if test_orig_mixed:
        warnings.append(
            "Le split 'test' mélange des images issues des dossiers Training et Testing d'origine : "
            "ne pas présenter ces scores comme le jeu de test officiel Kaggle."
        )
    if abs_paths_count > 0:
        warnings.append(
            f"{abs_paths_count} chemins absolus spécifiques à une machine détectés dans filepath "
            "(à normaliser en chemins relatifs lors d'une prochaine régénération du split)."
        )
    if any(v > 0 for v in phash_near_overlap.values()):
        warnings.append(
            f"Doublons visuels proches (pHash Hamming <= {max_hamming}) détectés entre splits — "
            "vérifier manuellement le risque de fuite patient."
        )
    warnings.append(
        "Aucun identifiant patient clinique n'est fourni par le dataset source : "
        "le group_id limite le risque de fuite mais ne garantit pas l'indépendance stricte par patient."
    )

    report: dict[str, Any] = {
        "split_file": split_csv.name,
        "columns": columns,
        "total_rows": len(rows),
        "split_counts": dict(sorted(splits_count.items())),
        "class_counts_by_split": {
            sp: dict(sorted(c.items())) for sp, c in sorted(class_by_split.items())
        },
        "class_proportions_by_split": dict(sorted(class_proportions.items())),
        "orig_split_counts_by_split": {
            sp: dict(sorted(c.items())) for sp, c in sorted(orig_by_split.items())
        },
        "image_modes": dict(mode_counts.most_common()),
        "test_mixes_original_train_and_test": test_orig_mixed,
        "absolute_machine_paths_in_filepath": abs_paths_count,
        "overlap_checks": {
            "group_id": group_overlap,
            "md5": md5_overlap,
            "phash_exact": phash_exact_overlap,
            f"phash_near_hamming_le_{max_hamming}": phash_near_overlap,
        },
        "test_predictions_file": {
            "present": test_pred_csv.is_file(),
            "rows": test_pred_rows,
            "columns": test_pred_columns,
            "val_predictions_present": (ARTIFACTS_DIR / "val_predictions.csv").is_file(),
        },
        "dataset_provenance": {
            "classification_dataset": "masoudnickparvar/brain-tumor-mri-dataset (cache kagglehub v2)",
            "segmentation_plane_dataset": "briscdataset/brisc2025 (cache kagglehub v6)",
            "note": "Identifiants vérifiés localement ; ne jamais assimiler le split nettoyé au test officiel original.",
        },
        "warnings": warnings,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    try:
        report = run_audit()
    except FileNotFoundError as exc:
        print(f"[ERREUR] {exc}", file=sys.stderr)
        return 1

    print(f"[OK] Audit écrit dans {OUT_JSON.relative_to(PROJECT_ROOT)}")
    print(f"     Lignes totales : {report['total_rows']} | splits : {report['split_counts']}")
    print(f"     Overlaps group_id : {report['overlap_checks']['group_id']}")
    print(f"     Overlaps MD5      : {report['overlap_checks']['md5']}")
    print(f"     Overlaps pHash    : {report['overlap_checks']['phash_exact']}")
    print(f"     pHash proches <=4 : {report['overlap_checks']['phash_near_hamming_le_4']}")
    print(f"     Chemins absolus   : {report['absolute_machine_paths_in_filepath']}")
    print(f"     Test mixte orig.  : {report['test_mixes_original_train_and_test']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
