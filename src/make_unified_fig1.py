"""Unified Figure 1: merges (A) Textual-to-Spatial CoT Concept Analogy and
(B) Three-Paradigm Comparison into one cohesive *Patterns* editorial figure.

Strict low-saturation Morandi architectural print palette, Liberation Serif /
Times New Roman metrics, crisp sharp drafting geometry, zero clutter.
"""

from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import FancyArrowPatch, Rectangle
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import configure_matplotlib

FIG_DIR = (
    Path(__file__).resolve().parent.parent
    / "submission_patterns"
    / "cell-press-latex-template"
    / "figures"
)

K_BLACK = "#22262B"
K_DARK = "#454D56"
K_MID = "#7A838C"
K_SOFT = "#AEB6BE"
K_PALE = "#D8DEE3"
K_BG = "#F6F6F4"
K_WHITE = "#FFFFFF"

M_SLATE = "#6E7F91"
M_SAGE = "#6D8B83"
M_CLAY = "#B07A67"
M_INDIGO = "#546A82"


def _box(ax, x, y, w, h, fc=K_WHITE, ec=K_MID, lw=0.8, ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2))


def _arr(ax, x1, y1, x2, y2, col=K_MID, lw=0.85):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.2,head_width=2.4",
                                 color=col, linewidth=lw, zorder=3))


def main():
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(11.6, 6.7))
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.0); ax.axis("off")

    # Top title hairline
    ax.plot([0.025, 0.975], [0.945, 0.945], color=K_BLACK, lw=1.0)
    ax.text(0.025, 0.972, "From Textual Chain of Thought to Architectural Chain of Spatial Representations (CoSR)",
            ha="left", va="center", fontsize=11.0, fontweight="bold", color=K_BLACK)

    # =========================================================================
    # PANEL A — Pure Concept Analogy (Textual CoT  ==>  Spatial CoT / CoSR)
    # =========================================================================
    ax.text(0.025, 0.912, "A.  Core Concept: Extending Step-by-Step Reasoning from Words to Architectural Drawings",
            ha="left", va="center", fontsize=9.0, fontweight="bold", color=K_DARK)

    # Left container: Textual CoT
    lx, lw, py, ph = 0.025, 0.425, 0.560, 0.325
    _box(ax, lx, py, lw, ph, fc="#FAFAFA", ec=K_SOFT, lw=0.85)
    ax.text(lx + lw / 2, py + ph - 0.032, "Textual CoT  (Language Space)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=K_DARK)
    ax.plot([lx + 0.022, lx + lw - 0.022], [py + ph - 0.056, py + ph - 0.056], color=K_PALE, lw=0.65)

    # Compact horizontal 4-box step chain inside Panel A-Left
    bw, bh, by = 0.088, 0.140, py + 0.095
    xs_l = [lx + 0.018 + i * 0.100 for i in range(4)]
    items_l = [
        ("Q", "3 rooms ×\n2 doors +\n1 stair?", K_BG, K_SOFT),
        ("t₁", "Doors:\n3 × 2 = 6", K_WHITE, K_MID),
        ("t₂", "Add stair:\n6 + 1 = 7", K_WHITE, K_MID),
        ("y", "Answer:\n7 exits", K_BG, K_DARK),
    ]
    for i, (hdr, txt, fc, ec) in enumerate(items_l):
        _box(ax, xs_l[i], by, bw, bh, fc=fc, ec=ec, lw=0.75)
        ax.text(xs_l[i] + bw / 2, by + bh - 0.026, hdr, ha="center", va="center", fontsize=7.6, fontweight="bold", color=K_DARK)
        ax.text(xs_l[i] + bw / 2, by + 0.052, txt, ha="center", va="center", fontsize=6.7, color=K_DARK, linespacing=1.22)
        if i < 3:
            _arr(ax, xs_l[i] + bw, by + bh / 2, xs_l[i + 1], by + bh / 2, col=K_SOFT, lw=0.8)
    ax.text(lx + lw / 2, py + 0.036, r"$Q \;\longrightarrow\; t_1 \;\longrightarrow\; t_2 \;\longrightarrow\; y$     (intermediate steps = words)",
            ha="center", va="center", fontsize=7.6, color=K_MID, style="italic")

    # Center bridge
    _arr(ax, lx + lw + 0.010, py + ph / 2, 0.550 - 0.010, py + ph / 2, col=M_INDIGO, lw=1.5)
    ax.text(0.50, py + ph / 2 + 0.032, "Same Idea,\nNew Modality", ha="center", va="bottom",
            fontsize=7.1, fontweight="bold", color=M_INDIGO, linespacing=1.18)
    ax.text(0.50, py + ph / 2 - 0.030, "Words\n↓\nDrawings", ha="center", va="top",
            fontsize=6.7, color=K_MID, linespacing=1.15)

    # Right container: Spatial CoT (CoSR)
    rx, rw = 0.550, 0.425
    _box(ax, rx, py, rw, ph, fc="#F3F5F7", ec=M_INDIGO, lw=1.0)
    ax.text(rx + rw / 2, py + ph - 0.032, "Spatial CoT / CoSR  (Architectural Space)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=M_INDIGO)
    ax.plot([rx + 0.022, rx + rw - 0.022], [py + ph - 0.056, py + ph - 0.056], color="#C8D0D8", lw=0.65)

    xs_r = [rx + 0.018 + i * 0.100 for i in range(4)]
    # Box 0: Q + B
    _box(ax, xs_r[0], by, bw, bh, fc=K_WHITE, ec=M_INDIGO, lw=0.8)
    ax.text(xs_r[0] + bw / 2, by + bh - 0.026, "Q, B", ha="center", va="center", fontsize=7.6, fontweight="bold", color=M_INDIGO)
    ax.text(xs_r[0] + bw / 2, by + 0.052, "Can A reach\nB without\na slab?", ha="center", va="center", fontsize=6.6, color=K_DARK, linespacing=1.22)
    _arr(ax, xs_r[0] + bw, by + bh / 2, xs_r[1], by + bh / 2, col=M_INDIGO, lw=0.85)

    # Box 1: Plan sketch
    _box(ax, xs_r[1], by, bw, bh, fc="#EDF2F0", ec=M_SAGE, lw=0.85)
    ax.text(xs_r[1] + bw / 2, by + bh - 0.024, "Plan (z)", ha="center", va="center", fontsize=7.1, fontweight="bold", color=K_BLACK)
    ix, iy, iw, ih = xs_r[1] + 0.018, by + 0.022, 0.052, 0.050
    ax.add_patch(Rectangle((ix, iy), iw, ih, fc=K_WHITE, ec=K_BLACK, lw=0.8, zorder=3))
    ax.plot([ix + 0.021, ix + 0.021], [iy, iy + ih], color=K_BLACK, lw=0.7, zorder=3)
    ax.plot([ix, ix + iw], [iy + 0.024, iy + 0.024], color=K_BLACK, lw=0.7, zorder=3)
    ax.plot([ix + 0.021, ix + 0.021], [iy + 0.008, iy + 0.018], color=M_CLAY, lw=1.3, zorder=4)
    _arr(ax, xs_r[1] + bw, by + bh / 2, xs_r[2], by + bh / 2, col=M_INDIGO, lw=0.85)

    # Box 2: Void Section sketch
    _box(ax, xs_r[2], by, bw, bh, fc="#F5EFEC", ec=M_CLAY, lw=0.85)
    ax.text(xs_r[2] + bw / 2, by + bh - 0.024, "Sec. / Void", ha="center", va="center", fontsize=7.0, fontweight="bold", color=K_BLACK)
    vx, vy = xs_r[2] + 0.018, by + 0.022
    ax.add_patch(Rectangle((vx, vy), iw, ih, fc="#9DB0B8", ec=K_BLACK, lw=0.8, zorder=3))
    ax.add_patch(Rectangle((vx + 0.026, vy), 0.026, 0.025, fc="#B89A8E", ec=K_BLACK, lw=0.7, zorder=3.5))
    ax.plot([vx, vx + iw], [vy + 0.025, vy + 0.025], color=K_BLACK, lw=0.95, zorder=4)
    _arr(ax, xs_r[2] + bw, by + bh / 2, xs_r[3], by + bh / 2, col=M_INDIGO, lw=0.85)

    # Box 3: Answer
    _box(ax, xs_r[3], by, bw, bh, fc="#E8EEF3", ec=M_INDIGO, lw=1.05)
    ax.text(xs_r[3] + bw / 2, by + bh - 0.026, "y", ha="center", va="center", fontsize=7.6, fontweight="bold", color=M_INDIGO)
    ax.text(xs_r[3] + bw / 2, by + 0.052, "NO +\nDrawing\nEvidence", ha="center", va="center", fontsize=6.7, fontweight="bold", color=M_INDIGO, linespacing=1.22)

    ax.text(rx + rw / 2, py + 0.036, r"$Q,B \;\longrightarrow\; \mathcal{R}_1(B) \;\longrightarrow\; \mathcal{R}_2(B) \;\longrightarrow\; y$     (steps = drawings)",
            ha="center", va="center", fontsize=7.5, color=M_INDIGO, style="italic")

    # =========================================================================
    # PANEL B — Three-Paradigm Empirical Comparison
    # =========================================================================
    ax.plot([0.025, 0.975], [0.515, 0.515], color=K_PALE, lw=0.8)
    ax.text(0.025, 0.478, "B.  Comparison of Spatial Reasoning Paradigms on Frozen VLMs (5 Real IFC Buildings, n = 24)",
            ha="left", va="center", fontsize=9.0, fontweight="bold", color=K_DARK)

    # Helper for Panel B rows
    def _brow(y0, tag, sub, steps, outcome, highlight=False):
        bg = "#F3F5F7" if highlight else K_WHITE
        ec_row = M_INDIGO if highlight else K_PALE
        if highlight:
            _box(ax, 0.025, y0 - 0.010, 0.950, 0.106, fc=bg, ec=ec_row, lw=0.9, ls=":")
        else:
            ax.plot([0.025, 0.975], [y0 - 0.010, y0 - 0.010], color="#ECEEEF", lw=0.6)
        ax.text(0.038, y0 + 0.056, tag, ha="left", va="center", fontsize=8.1, fontweight="bold",
                color=M_INDIGO if highlight else K_DARK)
        ax.text(0.038, y0 + 0.022, sub, ha="left", va="center", fontsize=6.8, color=K_MID)

        bx_list = [0.225, 0.390, 0.555, 0.720]
        for i, (stxt, sfc, sec) in enumerate(steps):
            _box(ax, bx_list[i], y0 + 0.011, 0.135, 0.064, fc=sfc, ec=sec, lw=0.8)
            ax.text(bx_list[i] + 0.0675, y0 + 0.043, stxt, ha="center", va="center",
                    fontsize=7.0, color=K_BLACK, fontweight="bold" if highlight else "normal")
            if i < len(steps) - 1:
                _arr(ax, bx_list[i] + 0.135, y0 + 0.043, bx_list[i + 1], y0 + 0.043,
                     col=M_INDIGO if highlight else K_SOFT, lw=0.8)
        _arr(ax, 0.855, y0 + 0.043, 0.875, y0 + 0.043, col=M_INDIGO if highlight else K_SOFT, lw=0.8)
        _box(ax, 0.875, y0 + 0.011, 0.092, 0.064,
             fc="#E8EEF3" if highlight else K_BG, ec=M_INDIGO if highlight else K_MID, lw=1.0 if highlight else 0.75)
        ax.text(0.921, y0 + 0.043, outcome, ha="center", va="center", fontsize=6.9,
                fontweight="bold", color=M_INDIGO if highlight else K_DARK, linespacing=1.18)

    _brow(0.350, "1. Direct VLM", "Single view, 1 turn",
          [("Exterior View", K_BG, K_SOFT), ("Frozen VLM", K_WHITE, K_SOFT),
           ("No Cut / Slice", K_BG, K_SOFT), ("Occluded Guess", K_WHITE, K_SOFT)],
          "Near Chance\nHigh Bias")

    _brow(0.225, "2. View-Only CoT", "CoV / Think3D style",
          [("Exterior View", K_BG, K_SOFT), ("Rotate Axon", K_WHITE, M_SLATE),
           ("Tilt / Top View", K_WHITE, M_SLATE), ("Walls Still Block", K_BG, M_SLATE)],
          "45.8% BalAcc\n54.8 s / task")

    _brow(0.095, "3. CoSR (Ours)", "Architectural CoT",
          [("Raw IFC Mesh", K_WHITE, M_INDIGO), ("Plan (z)", "#EDF2F0", M_SAGE),
           ("Section (x / y)", "#EDF2F0", M_SAGE), ("Void Inversion", "#F5EFEC", M_CLAY)],
          "70.8% BalAcc\n46.3 s / task", highlight=True)

    # Bottom hairline footer
    ax.plot([0.025, 0.975], [0.052, 0.052], color=K_PALE, lw=0.7)
    ax.text(0.025, 0.024, "All model weights remain frozen. CoSR tools return PNG drawings only (zero symbolic answer leakage).",
            ha="left", va="center", fontsize=7.4, color=K_MID, style="italic")

    plt.tight_layout(pad=0.22)
    out = FIG_DIR / "fig1_unified.png"
    fig.savefig(out, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
