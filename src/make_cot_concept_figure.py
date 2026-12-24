"""Pure conceptual analogy figure: Textual CoT -> Spatial CoT (CoSR).

Matches the exact low-saturation Morandi architectural print style of Figure 1
(sharp hairline boxes, Liberation Serif / Times New Roman, zero rounded AI pills).
Leaves fig1_framework.png completely untouched.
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
K_PALE = "#D6DCE1"
K_BG = "#F7F7F5"
K_WHITE = "#FFFFFF"

M_SLATE = "#6E7F91"
M_SAGE = "#6D8B83"
M_CLAY = "#B07A67"
M_INDIGO = "#546A82"


def _card(ax, x, y, w, h, fc=K_WHITE, ec=K_MID, lw=0.85, ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2))


def _v_arr(ax, x, y1, y2, col=K_MID, lw=0.9):
    ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="-|>,head_length=4.5,head_width=2.6",
                                 color=col, linewidth=lw, zorder=3))


def main():
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(11.4, 6.2))
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.0); ax.axis("off")

    # Header rule & title
    ax.plot([0.025, 0.975], [0.925, 0.925], color=K_BLACK, lw=1.0)
    ax.text(0.025, 0.958, "Conceptual Analogy: From Textual Chain of Thought to Spatial Representation Reasoning",
            ha="left", va="center", fontsize=11.0, fontweight="bold", color=K_BLACK)

    # Outer containers: LEFT (Textual CoT) and RIGHT (Spatial CoT / CoSR)
    lx, lw = 0.035, 0.40
    rx, rw = 0.565, 0.40
    _card(ax, lx, 0.10, lw, 0.77, fc="#F9F9F8", ec=K_SOFT, lw=0.9)
    _card(ax, rx, 0.10, rw, 0.77, fc="#F3F5F6", ec=M_INDIGO, lw=1.05)

    # Column Headers
    ax.text(lx + lw / 2, 0.835, "TEXTUAL CHAIN OF THOUGHT", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color=K_DARK)
    ax.text(lx + lw / 2, 0.800, "Reasoning in Language Space", ha="center", va="center",
            fontsize=7.6, color=K_MID, style="italic")

    ax.text(rx + rw / 2, 0.835, "SPATIAL CHAIN OF THOUGHT (CoSR)", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color=M_INDIGO)
    ax.text(rx + rw / 2, 0.800, "Reasoning in Architectural Representation Space", ha="center", va="center",
            fontsize=7.6, color=K_DARK, style="italic")

    # Subtle divider lines under headers
    ax.plot([lx + 0.03, lx + lw - 0.03], [0.775, 0.775], color=K_PALE, lw=0.75)
    ax.plot([rx + 0.03, rx + rw - 0.03], [0.775, 0.775], color="#C8D0D8", lw=0.75)

    # === LEFT: Concrete Textual CoT Flow ===
    cx_l = lx + lw / 2
    # Input
    _card(ax, lx + 0.04, 0.655, lw - 0.08, 0.09, fc=K_WHITE, ec=K_SOFT)
    ax.text(cx_l, 0.717, "Input Question (Q)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=K_DARK)
    ax.text(cx_l, 0.680, "\"3 rooms × 2 doors + 1 stair = how many exits?\"", ha="center", va="center", fontsize=7.2, color=K_MID)
    _v_arr(ax, cx_l, 0.655, 0.618, col=K_SOFT)

    # Step 1
    _card(ax, lx + 0.04, 0.518, lw - 0.08, 0.098, fc=K_WHITE, ec=K_MID)
    ax.text(lx + 0.058, 0.588, "Step 1 · Decompose", ha="left", va="center", fontsize=7.2, fontweight="bold", color=K_MID)
    ax.text(cx_l, 0.548, "t₁: \"Count the doors first: 3 × 2 = 6.\"", ha="center", va="center", fontsize=7.6, color=K_BLACK)
    _v_arr(ax, cx_l, 0.518, 0.481, col=K_SOFT)

    # Step 2
    _card(ax, lx + 0.04, 0.381, lw - 0.08, 0.098, fc=K_WHITE, ec=K_MID)
    ax.text(lx + 0.058, 0.451, "Step 2 · Combine", ha="left", va="center", fontsize=7.2, fontweight="bold", color=K_MID)
    ax.text(cx_l, 0.411, "t₂: \"Add the stair exit: 6 + 1 = 7.\"", ha="center", va="center", fontsize=7.6, color=K_BLACK)
    _v_arr(ax, cx_l, 0.381, 0.344, col=K_SOFT)

    # Output
    _card(ax, lx + 0.09, 0.258, lw - 0.18, 0.082, fc=K_BG, ec=K_DARK)
    ax.text(cx_l, 0.299, "Final Answer: 7", ha="center", va="center", fontsize=8.4, fontweight="bold", color=K_BLACK)

    # Formula strip
    ax.plot([lx + 0.03, lx + lw - 0.03], [0.215, 0.215], color=K_PALE, lw=0.65)
    ax.text(cx_l, 0.175, r"$Q \;\longrightarrow\; t_1 \;\longrightarrow\; t_2 \;\longrightarrow\; \cdots \;\longrightarrow\; y$",
            ha="center", va="center", fontsize=9.2, color=K_DARK)
    ax.text(cx_l, 0.130, "Intermediate steps are words.", ha="center", va="center", fontsize=7.6, color=K_MID, style="italic")

    # === CENTER BRIDGE ===
    ax.add_patch(FancyArrowPatch((lx + lw + 0.015, 0.50), (rx - 0.015, 0.50),
                                 arrowstyle="-|>,head_length=7,head_width=4.2",
                                 color=M_INDIGO, linewidth=1.6, zorder=4))
    ax.text(0.50, 0.545, "Extend to 3D\nSpatial Space", ha="center", va="bottom",
            fontsize=7.7, fontweight="bold", color=M_INDIGO, linespacing=1.25)
    ax.text(0.50, 0.455, "Words\n↓\nDrawings", ha="center", va="top",
            fontsize=7.2, color=K_MID, linespacing=1.2)

    # === RIGHT: Concrete Spatial CoT (CoSR) Flow ===
    cx_r = rx + rw / 2
    # Input
    _card(ax, rx + 0.04, 0.655, rw - 0.08, 0.09, fc=K_WHITE, ec=M_INDIGO)
    ax.text(cx_r, 0.717, "Input Question + 3D Building (Q, B)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=M_INDIGO)
    ax.text(cx_r, 0.680, "\"Is there a direct vertical opening from A to B?\"", ha="center", va="center", fontsize=7.2, color=K_DARK)
    _v_arr(ax, cx_r, 0.655, 0.618, col=M_INDIGO)

    # Step 1: Plan / Locate
    _card(ax, rx + 0.04, 0.518, rw - 0.08, 0.098, fc="#EDF2F0", ec=M_SAGE)
    ax.text(rx + 0.058, 0.588, "Step 1 · Locate", ha="left", va="center", fontsize=7.2, fontweight="bold", color=M_SAGE)
    # Mini Plan sketch on left of card
    px, py, pw, ph = rx + 0.062, 0.530, 0.058, 0.046
    ax.add_patch(Rectangle((px, py), pw, ph, fc=K_WHITE, ec=K_BLACK, lw=0.85, zorder=3))
    ax.plot([px + 0.024, px + 0.024], [py, py + ph], color=K_BLACK, lw=0.75, zorder=3)
    ax.plot([px, px + pw], [py + 0.022, py + 0.022], color=K_BLACK, lw=0.75, zorder=3)
    ax.plot([px + 0.024, px + 0.024], [py + 0.008, py + 0.017], color=M_CLAY, lw=1.4, zorder=4)
    ax.text(rx + 0.258, 0.553, "I₁ = Plan(z): horizontal layout\n& wall coordinates", ha="center", va="center", fontsize=7.3, color=K_BLACK, linespacing=1.25)
    _v_arr(ax, cx_r, 0.518, 0.481, col=M_INDIGO)

    # Step 2: Section / Void Inversion
    _card(ax, rx + 0.04, 0.381, rw - 0.08, 0.098, fc="#F5EFEC", ec=M_CLAY)
    ax.text(rx + 0.058, 0.451, "Step 2 · Cut & Invert", ha="left", va="center", fontsize=7.2, fontweight="bold", color=M_CLAY)
    # Mini Void Section sketch
    vx, vy, vw, vh = rx + 0.062, 0.393, 0.058, 0.046
    ax.add_patch(Rectangle((vx, vy), vw, vh, fc="#9DB0B8", ec=K_BLACK, lw=0.85, zorder=3))
    ax.add_patch(Rectangle((vx + 0.029, vy), 0.029, 0.023, fc="#B89A8E", ec=K_BLACK, lw=0.75, zorder=3.5))
    ax.plot([vx, vx + vw], [vy + 0.023, vy + 0.023], color=K_BLACK, lw=0.95, zorder=4)
    ax.text(rx + 0.258, 0.416, "I₂ = Section / Void:\nslab separation & free space", ha="center", va="center", fontsize=7.3, color=K_BLACK, linespacing=1.25)
    _v_arr(ax, cx_r, 0.381, 0.344, col=M_INDIGO)

    # Output
    _card(ax, rx + 0.065, 0.258, rw - 0.13, 0.082, fc="#EBF0F4", ec=M_INDIGO, lw=1.15)
    ax.text(cx_r, 0.299, "Final Answer: NO + Drawing Evidence", ha="center", va="center", fontsize=8.0, fontweight="bold", color=M_INDIGO)

    # Formula strip
    ax.plot([rx + 0.03, rx + rw - 0.03], [0.215, 0.215], color="#C8D0D8", lw=0.65)
    ax.text(cx_r, 0.175, r"$Q, B \;\longrightarrow\; \mathcal{R}_1(B) \;\longrightarrow\; \mathcal{R}_2(B) \;\longrightarrow\; \cdots \;\longrightarrow\; y$",
            ha="center", va="center", fontsize=9.2, color=M_INDIGO)
    ax.text(cx_r, 0.130, "Intermediate steps are architectural representations.", ha="center", va="center", fontsize=7.6, color=K_DARK, style="italic")

    # Bottom caption line
    ax.plot([0.025, 0.975], [0.06, 0.06], color=K_PALE, lw=0.7)
    ax.text(0.025, 0.030, "Core idea: Just as language models decompose hard questions into intermediate text steps, frozen VLMs can decompose 3D spatial questions into intermediate architectural drawings.",
            ha="left", va="center", fontsize=7.6, color=K_MID, style="italic")

    plt.tight_layout(pad=0.25)
    out = FIG_DIR / "fig0_cot_analogy.png"
    fig.savefig(out, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
