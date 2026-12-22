#!/usr/bin/env python3
"""Évaluation scientifique reproductible à partir de artifacts/test_predictions.csv."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import (  # noqa: E402
    CALIBRATED_RESNET_THRESHOLD,
    CALIBRATED_STANDARD_THRESHOLD,
    CALIBRATED_VIT_THRESHOLD,
    DIAGNOSTIC_CLASSES,
    THRESHOLDS_PROVENANCE_NOTE,
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
TEST_PRED_CSV = ARTIFACTS_DIR / "test_predictions.csv"
VAL_PRED_CSV = ARTIFACTS_DIR / "val_predictions.csv"
REPORTS_DIR = ARTIFACTS_DIR / "reports"


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Calcule l'Expected Calibration Error (ECE) et les bacs du reliability diagram."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    bin_rows: list[dict[str, float]] = []

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (count / n) * abs(acc - conf)
        bin_rows.append(
            {
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": float(count),
                "mean_prob": round(conf, 4),
                "empirical_freq": round(acc, 4),
            }
        )
    return float(ece), bin_rows


def binary_metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    precision = tp / max(1, tp + fp)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return {
        "threshold": round(float(threshold), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "precision": round(float(precision), 4),
        "f1": round(float(f1), 4),
    }


def evaluate_model(
    y_true_str: list[str],
    y_pred_str: list[str],
    y_prob_tumor: np.ndarray,
    ref_threshold: float,
    model_label: str,
) -> tuple[dict[str, Any], np.ndarray]:
    labels = list(DIAGNOSTIC_CLASSES)
    cm = confusion_matrix(y_true_str, y_pred_str, labels=labels)

    y_bin = np.array([0 if lbl == "notumor" else 1 for lbl in y_true_str], dtype=int)
    ece, reliability_bins = compute_ece(y_bin, y_prob_tumor, n_bins=10)

    metrics: dict[str, Any] = {
        "model": model_label,
        "multiclass_4way": {
            "accuracy": round(float(accuracy_score(y_true_str, y_pred_str)), 4),
            "precision_macro": round(float(precision_score(y_true_str, y_pred_str, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_true_str, y_pred_str, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_true_str, y_pred_str, average="macro", zero_division=0)), 4),
            "f1_weighted": round(float(f1_score(y_true_str, y_pred_str, average="weighted", zero_division=0)), 4),
            "confusion_matrix_labels": labels,
            "confusion_matrix": cm.tolist(),
        },
        "binary_tumor_vs_notumor": {
            "roc_auc": round(float(roc_auc_score(y_bin, y_prob_tumor)), 4),
            "pr_auc": round(float(average_precision_score(y_bin, y_prob_tumor)), 4),
            "brier_score": round(float(brier_score_loss(y_bin, y_prob_tumor)), 4),
            "ece_10bins": round(ece, 4),
            "at_standard_0_50": binary_metrics_at_threshold(y_bin, y_prob_tumor, CALIBRATED_STANDARD_THRESHOLD),
            "at_reference_threshold": binary_metrics_at_threshold(y_bin, y_prob_tumor, ref_threshold),
            "reliability_bins": reliability_bins,
        },
    }
    return metrics, cm


def plot_confusion_matrices(cm_vit: np.ndarray, cm_resnet: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=140)
    labels = list(DIAGNOSTIC_CLASSES)
    for ax, cm, title in (
        (axes[0], cm_vit, "ViT-Base (test nettoyé, n=" + str(int(cm_vit.sum())) + ")"),
        (axes[1], cm_resnet, "ResNet50 (test nettoyé, n=" + str(int(cm_resnet.sum())) + ")"),
    ):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Classe prédite")
        ax.set_ylabel("Classe réelle")
        ax.set_title(title, fontsize=10, fontweight="bold")
        vmax = max(1, int(cm.max()))
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val = int(cm[r, c])
                ax.text(
                    c,
                    r,
                    str(val),
                    ha="center",
                    va="center",
                    color="white" if val > vmax * 0.55 else "#0b2545",
                    fontsize=9,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Matrices de confusion — split test nettoyé (≠ test officiel Kaggle)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_reliability_diagram(vit_metrics: dict[str, Any], resnet_metrics: dict[str, Any], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=140)
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Calibration parfaite")

    for label, metrics, color in (
        ("ViT-Base", vit_metrics, "#0d7377"),
        ("ResNet50", resnet_metrics, "#d97706"),
    ):
        bins = metrics["binary_tumor_vs_notumor"]["reliability_bins"]
        xs = [b["mean_prob"] for b in bins]
        ys = [b["empirical_freq"] for b in bins]
        ece = metrics["binary_tumor_vs_notumor"]["ece_10bins"]
        brier = metrics["binary_tumor_vs_notumor"]["brier_score"]
        ax.plot(xs, ys, "o-", color=color, linewidth=2, label=f"{label} (ECE={ece:.4f}, Brier={brier:.4f})")

    ax.set_xlabel("Probabilité binaire prédite P(Tumeur)")
    ax.set_ylabel("Fréquence empirique observée")
    ax.set_title("Reliability Diagram binaire — split test nettoyé\n(probabilités softmax non calibrées cliniquement)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_evaluation(
    pred_csv: Path = TEST_PRED_CSV,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    if not pred_csv.is_file():
        raise FileNotFoundError(f"Fichier de prédictions introuvable : {pred_csv}")

    y_true: list[str] = []
    vit_pred: list[str] = []
    resnet_pred: list[str] = []
    vit_p_tumor: list[float] = []
    resnet_p_tumor: list[float] = []

    with pred_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            y_true.append(row["label"].strip().lower())
            vit_pred.append(row["vit_base_pred"].strip().lower())
            resnet_pred.append(row["resnet50_pred"].strip().lower())
            vit_p_tumor.append(float(row["vit_base_p_tumor"]))
            resnet_p_tumor.append(float(row["resnet50_p_tumor"]))

    vit_arr = np.clip(np.array(vit_p_tumor, dtype=np.float64), 0.0, 1.0)
    res_arr = np.clip(np.array(resnet_p_tumor, dtype=np.float64), 0.0, 1.0)

    vit_metrics, cm_vit = evaluate_model(y_true, vit_pred, vit_arr, CALIBRATED_VIT_THRESHOLD, "vit_base")
    resnet_metrics, cm_resnet = evaluate_model(y_true, resnet_pred, res_arr, CALIBRATED_RESNET_THRESHOLD, "resnet50")

    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrices(cm_vit, cm_resnet, reports_dir / "confusion_matrices.png")
    plot_reliability_diagram(vit_metrics, resnet_metrics, reports_dir / "reliability_diagram_binary.png")

    payload: dict[str, Any] = {
        "split_evaluated": "test_clean (mélange Training/Testing d'origine — ≠ test officiel Kaggle)",
        "source_file": pred_csv.name,
        "sample_count": len(y_true),
        "val_predictions_available": VAL_PRED_CSV.is_file(),
        "threshold_provenance_note": THRESHOLDS_PROVENANCE_NOTE,
        "limitations": [
            "test_predictions.csv ne contient pas les probabilités 4 classes (seulement les classes prédites et P(tumeur) binaire).",
            "Les métriques ROC-AUC, PR-AUC, Brier et ECE sont donc calculées uniquement en binaire (tumeur vs sain).",
            "Ne pas utiliser ce fichier de test pour ajuster ou optimiser les seuils de décision.",
        ],
        "models": {
            "vit_base": vit_metrics,
            "resnet50": resnet_metrics,
        },
    }

    (reports_dir / "test_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with (reports_dir / "test_metrics_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "accuracy_4way",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "f1_weighted",
                "binary_roc_auc",
                "binary_pr_auc",
                "binary_brier",
                "binary_ece_10bins",
                "sens_at_0_50",
                "spec_at_0_50",
                "ref_threshold",
                "sens_at_ref",
                "spec_at_ref",
            ]
        )
        for m in (vit_metrics, resnet_metrics):
            mc = m["multiclass_4way"]
            bn = m["binary_tumor_vs_notumor"]
            writer.writerow(
                [
                    m["model"],
                    mc["accuracy"],
                    mc["precision_macro"],
                    mc["recall_macro"],
                    mc["f1_macro"],
                    mc["f1_weighted"],
                    bn["roc_auc"],
                    bn["pr_auc"],
                    bn["brier_score"],
                    bn["ece_10bins"],
                    bn["at_standard_0_50"]["sensitivity"],
                    bn["at_standard_0_50"]["specificity"],
                    bn["at_reference_threshold"]["threshold"],
                    bn["at_reference_threshold"]["sensitivity"],
                    bn["at_reference_threshold"]["specificity"],
                ]
            )

    return payload


def main() -> int:
    try:
        payload = run_evaluation()
    except FileNotFoundError as exc:
        print(f"[ERREUR] {exc}", file=sys.stderr)
        return 1

    print(f"[OK] Métriques exportées dans {REPORTS_DIR.relative_to(PROJECT_ROOT)}/")
    for name in ("vit_base", "resnet50"):
        m = payload["models"][name]
        mc = m["multiclass_4way"]
        bn = m["binary_tumor_vs_notumor"]
        print(
            f"  - {name:<9s} | acc={mc['accuracy']:.4f} | macroF1={mc['f1_macro']:.4f} "
            f"| ROC-AUC(bin)={bn['roc_auc']:.4f} | PR-AUC(bin)={bn['pr_auc']:.4f} "
            f"| ECE={bn['ece_10bins']:.4f} | Brier={bn['brier_score']:.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
