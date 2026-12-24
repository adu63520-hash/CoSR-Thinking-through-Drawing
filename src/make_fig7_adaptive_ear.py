"""Generate flagship Figure 7: Adaptive Evidence Acquisition & Interpretation Dissociation.

4-panel publication-grade figure matching the low-saturation Morandi architectural
print style (Liberation Serif / Times New Roman metrics, crisp hairlines, zero overlap):
  (a) Real Plan -> Adaptive Cut -> Section success trace (qwen2.5vl:32b, L3_fzk_open_yes)
  (b) EAR(both) across Random, Fixed Center, Adaptive CoSR, and Oracle (n = 24 L2+L3)
  (c) Acquisition vs. Interpretation dissociation (EAR vs. BalAcc, both families)
  (d) Real exact-cut / wrong-answer case (gemma3:12b, L2_fzk_yes, error = 0.00 m)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import OUTPUT_DIR, configure_matplotlib

FIG_DIR = (
    Path(__file__).resolve().parent.parent
    / "submission_patterns"
    / "cell-press-latex-template"
    / "figures"
)
EAR_DIR = OUTPUT_DIR / "adaptive_ear"

K_BLACK = "#22262B"
K_DARK = "#454D56"
K_MID = "#7A838C"
K_PALE = "#D6DCE1"
M_SLATE = "#6E7F91"
M_SAGE = "#6D8B83"
M_CLAY = "#B07A67"
M_SAND = "#B8A58D"
M_INDIGO = "#546A82"


def _clean(ax, g="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(K_DARK); ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_color(K_DARK); ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(colors=K_DARK, width=0.65, length=3.2, labelsize=8.0)
    ax.grid(axis=g, linestyle="-", linewidth=0.45, color="#E6E6E6", zorder=0)
    ax.set_axisbelow(True)


def main():
    configure_matplotlib()
    d_q = json.loads((EAR_DIR / "adaptive_ear_qwen2.5vl_32b.json").read_text())["summary"]["strategies"]
    d_g = json.loads((EAR_DIR / "adaptive_ear_gemma3_12b.json").read_text())["summary"]["strategies"]

    fig = plt.figure(figsize=(13.2, 8.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.02, 1.05], width_ratios=[1.12, 1.0],
                           hspace=0.38, wspace=0.26)

    # --- Panel (a): Real Plan -> Adaptive Cut -> Section Success (qwen2.5vl:32b) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], wspace=0.06)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])
    p_plan_q = Image.open(EAR_DIR / "renders/qwen2.5vl_32b/L3_fzk_open_yes/step_1_void_plan.png")
    p_sec_q = Image.open(EAR_DIR / "renders/qwen2.5vl_32b/L3_fzk_open_yes/step_13_void_section.png")
    for ax, im, sub in [(ax_a1, p_plan_q, "R₁ Plan (Input)"), (ax_a2, p_sec_q, "R₂ Adaptive: x = 2.00 m (err 0.00 m)")]:
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(K_DARK); sp.set_linewidth(0.75)
        ax.set_title(sub, fontsize=8.1, color=K_DARK, pad=4)
    ax_a1.text(0.5, -0.10, "Step 1: {axis: x, coord: 2.00 m}", transform=ax_a1.transAxes,
               fontsize=7.6, ha="center", color=K_DARK)
    ax_a2.text(0.5, -0.10, "Pred: YES (Gold: YES, Correct)", transform=ax_a2.transAxes,
               fontsize=7.6, ha="center", fontweight="bold", color=M_SAGE)
    fig.text(0.065, 0.89, "(a) Successful Adaptive Cut & Interpretation (qwen2.5vl:32b, L3_fzk_open_yes)",
             fontsize=9.6, fontweight="bold", color=K_BLACK)

    # --- Panel (d) top-right: Real Exact-Cut / Wrong-Answer Case (gemma3:12b) ---
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.06)
    ax_d1 = fig.add_subplot(gs_d[0])
    ax_d2 = fig.add_subplot(gs_d[1])
    p_plan_g = Image.open(EAR_DIR / "renders/gemma3_12b/L2_fzk_yes/step_1_void_plan.png")
    p_sec_g = Image.open(EAR_DIR / "renders/gemma3_12b/L2_fzk_yes/step_13_void_section.png")
    for ax, im, sub in [(ax_d1, p_plan_g, "R₁ Plan (Input)"), (ax_d2, p_sec_g, "R₂ Adaptive: x = 2.00 m (err 0.00 m)")]:
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(K_DARK); sp.set_linewidth(0.75)
        ax.set_title(sub, fontsize=8.1, color=K_DARK, pad=4)
    ax_d1.text(0.5, -0.10, "Step 1: {axis: x, coord: 2.00 m}", transform=ax_d1.transAxes,
               fontsize=7.6, ha="center", color=K_DARK)
    ax_d2.text(0.5, -0.10, "Pred: NO (Gold: YES, Wrong)", transform=ax_d2.transAxes,
               fontsize=7.6, ha="center", fontweight="bold", color=M_CLAY)
    fig.text(0.535, 0.89, "(b) Exact Cut but Wrong Reading (gemma3:12b, L2_fzk_yes)",
             fontsize=9.6, fontweight="bold", color=K_BLACK)

    # --- Panel (c) bottom-left: EAR(both) across 4 strategies (lollipop / dot plot) ---
    ax_b = fig.add_subplot(gs[1, 0])
    strats = ["random", "fixed", "adaptive", "oracle"]
    s_lbls = ["Random\nCut", "Fixed\nCenter", "Adaptive\nCoSR", "Oracle\n(Target)*"]
    x = np.arange(len(strats))
    w = 0.16
    vals_g = [d_g[s]["ear_both"] for s in strats]
    vals_q = [d_q[s]["ear_both"] for s in strats]

    # Crisp thin stems + Morandi dots (no chunky bars!)
    for i in range(len(strats)):
        ax_b.plot([x[i] - w, x[i] - w], [0, vals_g[i]], color=M_SAND, lw=2.2, zorder=2)
        ax_b.plot([x[i] + w, x[i] + w], [0, vals_q[i]], color=M_INDIGO, lw=2.2, zorder=2)
    ax_b.scatter(x - w, vals_g, s=95, color=M_SAND, edgecolors=K_BLACK, lw=0.9, zorder=4, label="gemma3:12b (med. err 0.18 m)")
    ax_b.scatter(x + w, vals_q, s=95, color=M_INDIGO, edgecolors=K_BLACK, lw=0.9, zorder=4, label="qwen2.5vl:32b (med. err 0.76 m)")

    for i in range(len(strats)):
        ax_b.text(x[i] - w, vals_g[i] + 3.2, f"{vals_g[i]:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=K_DARK)
        ax_b.text(x[i] + w, vals_q[i] + 3.2, f"{vals_q[i]:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=M_INDIGO)

    # Significance callouts for Adaptive vs Random / Fixed
    ax_b.text(2 - w, 77.5, "p=0.0005 vs Rnd\np=0.0018 vs Fix", ha="center", va="bottom", fontsize=6.8, color=K_DARK)
    ax_b.text(2 + w, 53.0, "p=0.0386\nvs Rnd", ha="center", va="bottom", fontsize=6.8, color=M_INDIGO)

    ax_b.set_xticks(x); ax_b.set_xticklabels(s_lbls, fontsize=8.1)
    ax_b.set_ylim(0, 108)
    ax_b.set_ylabel("Evidence Acquisition Rate — EAR(both) (%)")
    ax_b.set_title("(c) Evidence Acquisition Rate by Strategy (n = 24 L2+L3, tol = 1.5 m)", fontweight="bold", fontsize=9.5, pad=8)
    _clean(ax_b, "y")
    ax_b.legend(frameon=False, loc="upper left", fontsize=7.6)

    # --- Panel (d) bottom-right: Acquisition vs. Interpretation Dissociation ---
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.plot([0, 100], [0, 100], ls=":", lw=0.85, color=K_MID, zorder=1)
    ax_c.axhline(50, ls="--", lw=0.8, color=K_PALE, zorder=1)

    for s, mk in [("random", "o"), ("fixed", "s"), ("adaptive", "D"), ("oracle", "^")]:
        sz = 125 if s == "adaptive" else 70
        lbl_g = f"gemma3:12b ({s})" if s == "adaptive" else None
        lbl_q = f"qwen2.5vl:32b ({s})" if s == "adaptive" else None
        ax_c.scatter([d_g[s]["ear_both"]], [d_g[s]["bal_acc"]], s=sz, marker=mk,
                     color=M_SAND, edgecolors=K_BLACK, lw=0.95, zorder=4, label=lbl_g)
        ax_c.scatter([d_q[s]["ear_both"]], [d_q[s]["bal_acc"]], s=sz, marker=mk,
                     color=M_INDIGO, edgecolors=K_BLACK, lw=0.95, zorder=4, label=lbl_q)

    # Connect progression lines lightly
    ax_c.plot([d_g[s]["ear_both"] for s in strats], [d_g[s]["bal_acc"] for s in strats],
              color=M_SAND, lw=1.2, ls="-", alpha=0.65, zorder=2)
    ax_c.plot([d_q[s]["ear_both"] for s in strats], [d_q[s]["bal_acc"] for s in strats],
              color=M_INDIGO, lw=1.2, ls="-", alpha=0.65, zorder=2)

    # Direct clean labels (no overlap!)
    ax_c.text(d_g["adaptive"]["ear_both"], 53.5, "Adaptive\n(66.7%, 58.3%)", ha="center", va="top", fontsize=7.0, color=K_DARK)
    ax_c.text(d_g["oracle"]["ear_both"] - 2, 53.5, "Oracle\n(87.5%)", ha="right", va="top", fontsize=6.9, color=K_DARK)
    ax_c.text(d_q["adaptive"]["ear_both"] + 2, 85.8, "Adaptive\n(41.7%, 83.3%)", ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=M_INDIGO)
    ax_c.text(d_q["oracle"]["ear_both"] - 2, 73.2, "Oracle\n(70.8%)", ha="right", va="bottom", fontsize=6.9, color=M_INDIGO)
    ax_c.text(d_q["random"]["ear_both"] + 2, 77.2, "Rnd", ha="left", va="bottom", fontsize=6.7, color=K_MID)
    ax_c.text(d_q["fixed"]["ear_both"] + 2, 68.0, "Fix", ha="left", va="top", fontsize=6.7, color=K_MID)

    ax_c.set_xlim(0, 98); ax_c.set_ylim(44, 96)
    ax_c.set_xlabel("Evidence Acquisition Rate — EAR(both) (%)")
    ax_c.set_ylabel("Downstream Balanced Accuracy (%)")
    ax_c.set_title("(d) Acquisition vs. Interpretation Dissociation", fontweight="bold", fontsize=9.5, pad=8)
    _clean(ax_c, "both")
    ax_c.legend(frameon=False, loc="lower left", fontsize=7.5)

    out = FIG_DIR / "fig7_adaptive_ear.png"
    fig.savefig(out, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
