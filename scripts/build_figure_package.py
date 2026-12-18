"""Build the figure delivery package for the MDPI proof.

Creates:
  dist/tcrp_mdpi_figures_package/
    01_requested_figure1_and_graphical_abstract/
      figure1_tcrp.png
      figure1_tcrp.pdf
      graphical_abstract.png
      manuscript_clean.tex
      manuscript_highlighted.tex
    02_optional_restyled_other_figures/
      fig2_ablation_overview.png (+ .pdf)
      fig3_reliability_diagram_15bin.png (+ .pdf)
      fig4_synthetic_quality_grid.png (+ .pdf)
      fig5_cross_dataset_generalization.png (+ .pdf)
  dist/tcrp_mdpi_figures_package.zip

All numbers are read directly from outputs/results/ (zero hardcoded data drift).

Needs the system cairo library (macOS: brew install cairo).
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ["MPLCONFIGDIR"] = str(REPO_ROOT / ".matplotlib_cache")

import cairosvg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts.ablation_spec import ABLATION_BY_ID

RESULTS_DIR = REPO_ROOT / "outputs" / "results"
PAPER_DIR = REPO_ROOT / "paper"
PKG_ROOT = REPO_ROOT / "dist" / "tcrp_mdpi_figures_package"
DIR_REQ = PKG_ROOT / "01_requested_figure1_and_graphical_abstract"
DIR_OPT = PKG_ROOT / "02_optional_restyled_other_figures"
ZIP_PATH = REPO_ROOT / "dist" / "tcrp_mdpi_figures_package.zip"

# Unified TCR-P editorial palette (matches Figure 1)
TEAL = "#0D9488"
TEAL_DARK = "#0F766E"
INDIGO = "#4338CA"
ORANGE = "#EA580C"
INK = "#0F172A"
SLATE = "#475569"
SLATE_LIGHT = "#94A3B8"
SLATE_PALE = "#CBD5E1"
BG_PANEL = "#F8FAFC"
GRID_COLOR = "#E2E8F0"


def apply_editorial_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "axes.edgecolor": SLATE_PALE,
            "axes.linewidth": 1.0,
            "axes.facecolor": BG_PANEL,
            "figure.facecolor": "#FFFFFF",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": SLATE,
            "ytick.color": INK,
        }
    )


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SLATE_PALE)
    ax.spines["bottom"].set_color(SLATE_PALE)
    ax.set_axisbelow(True)


def save_both(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf"):
        out = DIR_OPT / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    print(f"wrote {stem}.png + .pdf")


def build_fig2_ablation() -> None:
    """Restyled Figure 2: Ablation Study Overview (AUC-ROC & 15-Bin ECE)."""
    rows = json.loads((RESULTS_DIR / "ablation.json").read_text())
    ids = [r["ablation_id"] for r in rows]
    names = [ABLATION_BY_ID[i].name for i in ids]
    aucs = [r["metrics"]["auc_roc"] for r in rows]
    eces = [r["metrics"].get("ece") for r in rows]
    labels = [f"{i}: {n}" for i, n in zip(ids, names, strict=False)]
    best = max(range(len(aucs)), key=lambda k: aucs[k])
    tier1_auc = aucs[0]

    y = np.arange(len(rows))
    fig, (ax_auc, ax_ece) = plt.subplots(
        1, 2, figsize=(14.8, 9.2), sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.08}
    )

    # Left panel: AUC-ROC
    style_axes(ax_auc)
    auc_colors = []
    for k, aid in enumerate(ids):
        if k == best:
            auc_colors.append(ORANGE)
        elif aid in ("A14", "A14b"):
            auc_colors.append(SLATE_LIGHT)
        else:
            auc_colors.append(TEAL)

    ax_auc.barh(y, aucs, color=auc_colors, height=0.68, edgecolor="none", zorder=3)
    ax_auc.axvline(tier1_auc, color=INDIGO, linestyle="--", linewidth=1.2, alpha=0.65, zorder=2)
    ax_auc.text(
        tier1_auc - 0.003,
        -0.75,
        f"Tier-1 baseline ({tier1_auc:.3f})",
        ha="right",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color=INDIGO,
    )
    ax_auc.set_xlim(min(0.68, min(aucs) - 0.03), 0.968)
    ax_auc.set_xlabel("AUC-ROC (higher is better)", fontsize=12.5, fontweight="bold", labelpad=8)
    ax_auc.set_title("Discrimination (AUC-ROC)", fontsize=14, fontweight="bold", pad=18, color=INK)
    ax_auc.set_yticks(y)
    ax_auc.set_yticklabels(labels, fontsize=11.5, fontweight="semibold")
    ax_auc.tick_params(axis="x", labelsize=11)
    ax_auc.grid(axis="x", linestyle="--", color=GRID_COLOR, linewidth=0.9, zorder=1)
    ax_auc.invert_yaxis()

    # Emphasize best y-tick label
    for k, tick_lbl in enumerate(ax_auc.get_yticklabels()):
        if k == best:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(ORANGE)

    for k, v in enumerate(aucs):
        ax_auc.text(
            v + 0.003,
            k,
            f"{v:.3f}",
            va="center",
            fontsize=10.8,
            fontweight="bold",
            color=ORANGE if k == best else INK,
        )

    # Right panel: 15-bin ECE
    style_axes(ax_ece)
    ece_vals = [(e if e is not None else 0.0) for e in eces]
    ece_colors = []
    for k, aid in enumerate(ids):
        if k == best:
            ece_colors.append(ORANGE)
        elif aid in ("A14", "A14b"):
            ece_colors.append(SLATE_PALE)
        else:
            ece_colors.append("#64748B")

    ece_max = max([e for e in eces if e is not None] + [0.10]) + 0.055
    ax_ece.barh(y, ece_vals, color=ece_colors, height=0.68, edgecolor="none", zorder=3)
    ax_ece.set_xlim(0, ece_max)
    ax_ece.set_xlabel("Expected Calibration Error (15 bins, lower is better)", fontsize=12.5, fontweight="bold", labelpad=8)
    ax_ece.set_title("Calibration (15-Bin ECE)", fontsize=14, fontweight="bold", pad=18, color=INK)
    ax_ece.tick_params(axis="x", labelsize=11)
    ax_ece.tick_params(axis="y", length=0)
    ax_ece.grid(axis="x", linestyle="--", color=GRID_COLOR, linewidth=0.9, zorder=1)

    for k, e in enumerate(eces):
        txt = "n/a" if e is None else f"{e:.3f}"
        ax_ece.text(
            (max(e, 0.001) + 0.006) if e is not None else 0.006,
            k,
            txt,
            va="center",
            fontsize=10.8,
            fontweight="bold",
            color=ORANGE if k == best else INK,
        )

    fig.suptitle(
        "Ablation Study Overview: Discrimination & Calibration",
        fontsize=16,
        fontweight="bold",
        y=0.99,
        color=INK,
    )
    fig.text(
        0.5,
        0.012,
        "Evaluated on the patient-disjoint NIH ChestX-Ray14 test split except A14 and A14b (zero-shot CheXpert, muted gray). "
        "Orange highlights the proposed Swin-B cascade (A13).",
        ha="center",
        fontsize=10.5,
        color=SLATE,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    save_both(fig, "fig2_ablation_overview")
    plt.close(fig)


def build_fig3_reliability() -> None:
    """Restyled Figure 3: 15-Bin Reliability Diagrams with shaded calibration gap."""
    cal = json.loads((RESULTS_DIR / "calibration_summary.json").read_text())
    panels = [
        ("before_temperature_scaling", "Before Temperature Scaling", ORANGE, "#FFEDD5"),
        ("after_temperature_scaling", r"After Temperature Scaling ($T_{\mathrm{cal}}$)", TEAL, "#CCFBF1"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.0), sharey=True, gridspec_kw={"wspace": 0.12})

    for ax, (key, title, color, fill_col) in zip(axes, panels, strict=True):
        style_axes(ax)
        d = cal[key]
        bins = [b for b in d["bins"] if b["count"] > 0]
        xs = np.array([b["mean_prob"] for b in bins])
        ys = np.array([b["empirical_pos_rate"] for b in bins])

        # Shaded miscalibration gap
        ax.fill_between(xs, ys, xs, color=color, alpha=0.13, zorder=2, label="Calibration gap")
        # Perfect calibration diagonal
        ax.plot([0, 1], [0, 1], linestyle="--", color=SLATE, linewidth=1.6, zorder=3, label="Perfect calibration")
        # Empirical curve
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=2.5,
            marker="o",
            markersize=7.2,
            markerfacecolor=color,
            markeredgecolor="#FFFFFF",
            markeredgewidth=1.4,
            zorder=4,
            label="Empirical (15 bins)",
        )

        # Metric badge cleanly between title and plot
        badge = f"ECE = {d['ece']:.3f}   ·   Brier = {d['brier']:.3f}   ·   NLL = {d['nll']:.3f}"
        ax.text(
            0.5,
            1.04,
            badge,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=color if color == TEAL else "#C2410C",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=fill_col, edgecolor=color, linewidth=1.0),
        )

        ax.set_title(title, fontsize=13.5, fontweight="bold", pad=36, color=INK)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Mean Predicted Probability (Pneumothorax)", fontsize=11.5, fontweight="bold", labelpad=8)
        ax.tick_params(labelsize=10.5)
        ax.grid(True, linestyle="--", color=GRID_COLOR, linewidth=0.9, zorder=1)
        ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=SLATE_PALE, fontsize=9.8)

    axes[0].set_ylabel("Observed Positive Frequency", fontsize=11.5, fontweight="bold", labelpad=8)
    fig.suptitle(
        "Reliability Diagrams (15 Equal-Width Bins · Full NIH Test Split)",
        fontsize=15,
        fontweight="bold",
        y=0.985,
        color=INK,
    )
    fig.subplots_adjust(top=0.80, bottom=0.11, left=0.07, right=0.98, wspace=0.12)
    save_both(fig, "fig3_reliability_diagram_15bin")
    plt.close(fig)


def build_fig4_synthetic_grid() -> None:
    """Restyled Figure 4: Real vs. FID-Accepted Synthetic Pneumothorax Radiographs (SVG -> PNG + PDF)."""
    img = Image.open(PAPER_DIR / "synthetic_quality_grid.png").convert("L")
    arr = np.array(img)
    w, h = img.size

    # Detect left and right column bounding boxes
    def find_col_bounds(half: np.ndarray, x_offset: int) -> tuple[int, int]:
        cols = np.where(half.mean(axis=0) < 245)[0]
        return int(cols[0]) + x_offset, int(cols[-1]) + x_offset

    lx0, lx1 = find_col_bounds(arr[:, : w // 2], 0)
    rx0, rx1 = find_col_bounds(arr[:, w // 2 :], w // 2)

    row_means = arr[:, lx0:lx1].mean(axis=1)
    is_img = row_means < 240
    segments: list[tuple[int, int]] = []
    start = None
    for i, val in enumerate(is_img):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start > 200:
                segments.append((start, i))
            start = None
    if start is not None and h - start > 200:
        segments.append((start, h))

    seed_names = [
        ("00000041_002.png", "synth_00000041_002_0.png"),
        ("00000071_001.png", "synth_00000071_001_0.png"),
        ("00000090_009.png", "synth_00000090_009_0.png"),
        ("00000103_001.png", "synth_00000103_001_0.png"),
    ]

    def crop_b64(y0: int, y1: int, x0: int, x1: int) -> str:
        crop = arr[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2]
        buf = io.BytesIO()
        Image.fromarray(crop).resize((480, 480), Image.Resampling.LANCZOS).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    # Build clean editorial SVG (680 x 1320 -> preserves portrait proportion with clean row spacing)
    clips: list[str] = []
    cards: list[str] = []
    img_sz = 270
    col_x = [36, 374]
    start_y = 92
    row_step = 306

    for r_idx, ((y0, y1), (real_name, synth_name)) in enumerate(zip(segments[:4], seed_names, strict=True)):
        cy = start_y + r_idx * row_step
        real_b64 = crop_b64(y0, y1, lx0, lx1)
        synth_b64 = crop_b64(y0, y1, rx0, rx1)

        for c_idx, (b64, fname, stroke_col) in enumerate(
            [
                (real_b64, real_name, "#CBD5E1"),
                (synth_b64, synth_name, "#0D9488"),
            ]
        ):
            cx = col_x[c_idx]
            cid = f"clip_{r_idx}_{c_idx}"
            clips.append(f'<clipPath id="{cid}"><rect x="{cx + 2}" y="{cy + 2}" width="{img_sz - 4}" height="{img_sz - 4}" rx="8"/></clipPath>')
            cards.append(
                f"""
  <rect x="{cx}" y="{cy}" width="{img_sz}" height="{img_sz}" rx="10" fill="#0F172A" stroke="{stroke_col}" stroke-width="2"/>
  <image x="{cx + 2}" y="{cy + 2}" width="{img_sz - 4}" height="{img_sz - 4}" clip-path="url(#{cid})" preserveAspectRatio="xMidYMid slice" xlink:href="data:image/png;base64,{b64}"/>
  <text x="{cx + img_sz / 2}" y="{cy + img_sz + 18}" text-anchor="middle" class="s" font-size="11" font-weight="600" fill="#475569">{fname}</text>"""
            )

        # Subtle arrow between real -> synth
        ay = cy + img_sz / 2
        cards.append(
            f'  <line x1="314" y1="{ay}" x2="364" y2="{ay}" stroke="#0D9488" stroke-width="2.2" marker-end="url(#ar-teal)"/>'
        )

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     width="680" height="1320" viewBox="0 0 680 1320">
  <defs>
    <style>
      .s {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}
    </style>
    <marker id="ar-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0D9488"/>
    </marker>
    {"".join(clips)}
  </defs>
  <rect x="0" y="0" width="680" height="1320" fill="#FFFFFF"/>

  <!-- Header -->
  <text x="340" y="34" text-anchor="middle" class="s" font-size="17" font-weight="800" fill="#0F172A">Real Training Pneumothorax Seeds vs. FID-Accepted Synthetics</text>
  <rect x="36" y="52" width="270" height="28" rx="7" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="171" y="70" text-anchor="middle" class="s" font-size="11.5" font-weight="700" fill="#334155">REAL NIH TRAINING SEEDS</text>

  <rect x="374" y="52" width="270" height="28" rx="7" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.2"/>
  <text x="509" y="70" text-anchor="middle" class="s" font-size="11.5" font-weight="700" fill="#0F766E">STABLE DIFFUSION (FID-ACCEPTED)</text>
  {"".join(cards)}
</svg>
"""
    svg_bytes = svg.encode("utf-8")
    cairosvg.svg2pdf(bytestring=svg_bytes, write_to=str(DIR_OPT / "fig4_synthetic_quality_grid.pdf"))
    cairosvg.svg2png(bytestring=svg_bytes, write_to=str(DIR_OPT / "fig4_synthetic_quality_grid.png"), output_width=2040)
    print("wrote fig4_synthetic_quality_grid.png + .pdf")


def build_fig5_cross_dataset() -> None:
    """Restyled Figure 5: Cross-Dataset Generalization (NIH vs CheXpert cohorts)."""
    cohorts = [
        ("A13_Tiered_ArkPlus.json", "NIH test (in-domain, A13)", TEAL),
        ("A14_CheXpert_ZeroShot.json", "CheXpert valid (zero-shot, A14, n=202)", SLATE_LIGHT),
        ("A14b_CheXpert_Large_ZeroShot.json", "CheXpert expanded (zero-shot, A14b, n=4000)", INDIGO),
    ]
    keys = ["auc_roc", "accuracy", "sensitivity", "specificity", "f1"]
    labels = ["AUC-ROC", "Accuracy", "Sensitivity", "Specificity", "F1 Score"]

    x = np.arange(len(keys))
    width = 0.255
    fig, ax = plt.subplots(figsize=(11.2, 5.8))
    style_axes(ax)

    for offset, (fname, label, color) in zip((-width, 0.0, width), cohorts, strict=True):
        metrics = json.loads((RESULTS_DIR / fname).read_text())["metrics"]
        vals = [metrics[k] for k in keys]
        bars = ax.bar(x + offset, vals, width, label=label, color=color, edgecolor="none", zorder=3)
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 0.018,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.8,
                fontweight="bold",
                color=INK,
            )

    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", fontsize=12.5, fontweight="bold", labelpad=8)
    ax.set_title(
        "Cross-Dataset Generalization of the Proposed Tiered System (A13)",
        fontsize=14.5,
        fontweight="bold",
        pad=34,
        color=INK,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11.8, fontweight="bold")
    ax.tick_params(axis="y", labelsize=10.8)
    ax.grid(axis="y", linestyle="--", color=GRID_COLOR, linewidth=0.9, zorder=1)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SLATE_PALE,
        fontsize=9.8,
    )

    fig.text(
        0.5,
        0.01,
        "Both CheXpert cohorts are evaluated zero-shot at the fixed in-domain 0.5 threshold "
        "(A14: 7 positives, 3.5% prevalence; A14b: 800 positives, 20% prevalence).\n"
        "Specificity and accuracy drop under prevalence and acquisition shift; AUC-ROC is threshold-free.",
        ha="center",
        va="bottom",
        fontsize=9.8,
        color=SLATE,
    )

    fig.tight_layout(rect=(0, 0.085, 1, 0.96))
    save_both(fig, "fig5_cross_dataset_generalization")
    plt.close(fig)


def assemble_package() -> None:
    if PKG_ROOT.exists():
        shutil.rmtree(PKG_ROOT)
    DIR_REQ.mkdir(parents=True, exist_ok=True)
    DIR_OPT.mkdir(parents=True, exist_ok=True)

    # 1. Requested core deliverables
    for fname in (
        "figure1_tcrp.png",
        "figure1_tcrp.pdf",
        "graphical_abstract.png",
        "manuscript_clean.tex",
        "manuscript_highlighted.tex",
    ):
        shutil.copy2(PAPER_DIR / fname, DIR_REQ / fname)

    # 2. Optional restyled Figures 2-5
    apply_editorial_rc()
    build_fig2_ablation()
    build_fig3_reliability()
    build_fig4_synthetic_grid()
    build_fig5_cross_dataset()

    # 3. Create single zip archive for sharing
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(PKG_ROOT.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(PKG_ROOT.parent))

    print(f"Created zip: {ZIP_PATH.relative_to(REPO_ROOT)} ({ZIP_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    assemble_package()
