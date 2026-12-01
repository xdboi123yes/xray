"""Build every figure the manuscript includes, into ``paper/``.

* ``outputs/results/ablation.json`` -> ``paper/ablation_overview.png`` (Figure 2)
* ``A13_Tiered_ArkPlus.json``, ``A14_CheXpert_ZeroShot.json``, ``A14b_CheXpert_Large_ZeroShot.json``
  -> ``paper/cross_dataset_generalization.png`` (Figure 5)
* ``outputs/figures/reliability_diagram_15bin.png`` (Figure 3, from ``revision_experiments.py``) and
  ``outputs/figures/synthetic_quality_grid.png`` (Figure 4, from ``generate_synthetics.py``) are
  copied as they are.

Runs headless and needs no GPU::

    python -m scripts.build_figures
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# The Stage 2 runner calls this file by path, which puts scripts/ (not the repo root) on sys.path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ["MPLCONFIGDIR"] = str(REPO_ROOT / ".matplotlib_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from scripts.ablation_spec import ABLATION_BY_ID

RESULTS_DIR = REPO_ROOT / "outputs" / "results"
PAPER_DIR = REPO_ROOT / "paper"
COPIED_FIGURES = ("reliability_diagram_15bin.png", "synthetic_quality_grid.png")

ACCENT = "#0d9488"  # teal
MUTED = "#94a3b8"
HIGHLIGHT = "#ea580c"  # orange for the best configuration


def save_figure(fig: Figure, name: str) -> None:
    """Save ``fig`` at 300 DPI into ``paper/``."""
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    out = PAPER_DIR / name
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"wrote {out.relative_to(REPO_ROOT)}")


def copy_pipeline_figures() -> None:
    """Copy the figures other pipeline steps render; fail if one is missing."""
    for name in COPIED_FIGURES:
        src = REPO_ROOT / "outputs" / "figures" / name
        if not src.is_file():
            raise FileNotFoundError(f"{src} is missing; run the step that renders it first")
        shutil.copy2(src, PAPER_DIR / name)
        print(f"copied {src.relative_to(REPO_ROOT)} -> paper/{name}")


def build_ablation_overview() -> None:
    """Horizontal AUC and ECE bars for every ablation with print-legible labels at 100% zoom."""
    rows = json.loads((RESULTS_DIR / "ablation.json").read_text())
    ids = [r["ablation_id"] for r in rows]
    # Display names come from the spec: result files keep the internal "Ark+" labels of the
    # `ark_plus` backbone key, which the paper reports as Swin-B (ImageNet-initialised).
    names = [ABLATION_BY_ID[i].name for i in ids]
    aucs = [r["metrics"]["auc_roc"] for r in rows]
    eces = [r["metrics"].get("ece") for r in rows]
    labels = [f"{i}: {n}" for i, n in zip(ids, names, strict=False)]
    best = max(range(len(aucs)), key=lambda k: aucs[k])

    y = range(len(rows))
    fig, (ax_auc, ax_ece) = plt.subplots(1, 2, figsize=(15.5, 9.5), sharey=True)

    auc_min = min(0.75, min(aucs) - 0.03)
    auc_colors = [HIGHLIGHT if k == best else ACCENT for k in range(len(rows))]
    ax_auc.barh(list(y), aucs, color=auc_colors, height=0.72)
    ax_auc.set_xlim(auc_min, 0.96)
    ax_auc.set_xlabel("AUC-ROC", fontsize=14, fontweight="bold")
    ax_auc.set_title("Discrimination (AUC-ROC)", fontsize=15, fontweight="bold", pad=12)
    ax_auc.set_yticks(list(y))
    ax_auc.set_yticklabels(labels, fontsize=13, fontweight="semibold")
    ax_auc.tick_params(axis="x", labelsize=12.5)
    ax_auc.grid(axis="x", linestyle="--", alpha=0.35)
    ax_auc.invert_yaxis()
    for k, v in enumerate(aucs):
        ax_auc.text(v + 0.002, k, f"{v:.3f}", va="center", fontsize=12, fontweight="bold")

    ece_vals = [(e if e is not None else 0.0) for e in eces]
    ece_max = max([e for e in eces if e is not None] + [0.10]) + 0.025
    ax_ece.barh(list(y), ece_vals, color=MUTED, height=0.72)
    ax_ece.set_xlim(0, ece_max)
    ax_ece.set_xlabel("Expected Calibration Error (15 bins)", fontsize=14, fontweight="bold")
    ax_ece.set_title("Calibration (ECE, lower is better)", fontsize=15, fontweight="bold", pad=12)
    ax_ece.tick_params(axis="x", labelsize=12.5)
    ax_ece.grid(axis="x", linestyle="--", alpha=0.35)
    for k, e in enumerate(eces):
        text = "n/a" if e is None else f"{e:.3f}"
        ax_ece.text(
            max(e, 0.001) + 0.002 if e is not None else 0.002,
            k,
            text,
            va="center",
            fontsize=12,
            fontweight="bold",
        )

    fig.suptitle("Ablation Study Overview (Discrimination & Calibration)", fontsize=16, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.01,
        "Evaluated on the NIH ChestX-Ray14 test set except A14 and A14b (zero-shot CheXpert). Highlighted bar marks highest AUC.",
        ha="center",
        fontsize=11.5,
        color="#334155",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.955))
    save_figure(fig, "ablation_overview.png")
    plt.close(fig)


def build_cross_dataset_figure() -> None:
    """Grouped bars comparing the proposed system on NIH (A13) vs both CheXpert cohorts (A14, A14b)."""
    cohorts = [
        ("A13_Tiered_ArkPlus.json", "NIH test (in-domain, A13)", ACCENT),
        ("A14_CheXpert_ZeroShot.json", "CheXpert valid (zero-shot, A14, n=202)", MUTED),
        ("A14b_CheXpert_Large_ZeroShot.json", "CheXpert expanded (zero-shot, A14b, n=4,000)", "#475569"),
    ]
    keys = ["auc_roc", "accuracy", "sensitivity", "specificity", "f1"]
    labels = ["AUC", "Accuracy", "Sensitivity", "Specificity", "F1"]

    x = range(len(keys))
    width = 0.27
    fig, ax = plt.subplots(figsize=(11, 6))
    for offset, (fname, label, color) in zip((-width, 0.0, width), cohorts, strict=True):
        metrics = json.loads((RESULTS_DIR / fname).read_text())["metrics"]
        bars = ax.bar([i + offset for i in x], [metrics[k] for k in keys], width, label=label, color=color)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylim(0, 1.20)
    ax.set_ylabel("Score", fontsize=13, fontweight="bold")
    ax.set_title("Cross-dataset generalization of the proposed tiered system",
                 fontsize=15, fontweight="bold", pad=12)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=12, fontweight="bold")
    ax.tick_params(axis="y", labelsize=11)
    ax.legend(frameon=True, fontsize=11, loc="upper right")
    fig.text(
        0.5,
        0.01,
        "Both CheXpert cohorts are evaluated zero-shot at the fixed in-domain 0.5 threshold "
        "(A14: 7 positives, 3.5% prevalence; A14b: 800 positives, 20% prevalence).\n"
        "Specificity and accuracy fall under prevalence and acquisition shift; AUC is the threshold-free metric.",
        ha="center",
        va="bottom",
        fontsize=10,
        color="#334155",
    )

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(fig, "cross_dataset_generalization.png")
    plt.close(fig)


def main() -> None:
    build_ablation_overview()
    build_cross_dataset_figure()
    copy_pipeline_figures()


if __name__ == "__main__":
    main()
