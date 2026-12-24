"""Generate Figure 7: Thinking through Drawing (Exp 2 L1-L4 & Exp 3 Interventions).

Matches the exact low-saturation Morandi architectural print style (Liberation Serif /
Times New Roman metrics, crisp hairlines, zero chunky bars, zero overlap).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import OUTPUT_DIR, configure_matplotlib

FIG_DIR = (
    Path(__file__).resolve().parent.parent
    / "submission_patterns"
    / "cell-press-latex-template"
    / "figures"
)

K_BLACK = "#22262B"
K_DARK = "#454D56"
K_MID = "#7A838C"
K_PALE = "#D6DCE1"
M_SLATE = "#6E7F91"
M_SAGE = "#6D8B83"
M_CLAY = "#B07A67"
M_SAND = "#B8A58D"
M_INDIGO = "#546A82"


def _bal(recs):
    ys = [r for r in recs if r["gold"] == "YES"]
    ns = [r for r in recs if r["gold"] == "NO"]
    tpr = sum(1 for r in ys if r["pred"] == "YES") / len(ys) * 100.0 if ys else 0.0
    tnr = sum(1 for r in ns if r["pred"] == "NO") / len(ns) * 100.0 if ns else 0.0
    return 0.5 * (tpr + tnr)


def _clean(ax, g="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(K_DARK); ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_color(K_DARK); ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(colors=K_DARK, width=0.65, length=3.2, labelsize=8.1)
    ax.grid(axis=g, linestyle="-", linewidth=0.45, color="#E6E6E6", zorder=0)
    ax.set_axisbelow(True)


def main():
    configure_matplotlib()
    d32 = json.loads((OUTPUT_DIR / "ttd_experiments/ttd_exp23_n48_qwen2.5vl_32b.json").read_text())
    d12 = json.loads((OUTPUT_DIR / "ttd_experiments/ttd_exp23_n48_gemma3_12b.json").read_text())
    n_tot = d32["n_tasks"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.55), gridspec_kw={"width_ratios": [1.06, 1.15]})

    # Panel A: Compositional Complexity L1 -> L4 (qwen2.5vl:32b, n = 48)
    lvls = [1, 2, 3, 4]
    lvl_labels = ["L1\nSingle Floor", "L2\nVertical Slab", "L3\nMulti-Floor Stair", "L4\nCross-Wing"]
    for cond, lbl, col, mk, ls in [
        ("static_exterior", "Static Exterior (R₀)", M_SLATE, "o", ":"),
        ("static_plan", "Static Plan (R₁)", M_SAGE, "s", "--"),
        ("intact_chain", "Intact Chain (R₀→R₁→R₂)", M_INDIGO, "D", "-"),
    ]:
        vals = [_bal([r for r in d32["exp2"] if r["condition"] == cond and r["level"] == lv]) for lv in lvls]
        ax1.plot(lvls, vals, color=col, ls=ls, lw=1.7, marker=mk, markersize=7.5,
                 markeredgecolor=K_BLACK, markeredgewidth=0.85, label=lbl, zorder=4)
        if cond == "intact_chain":
            for x, y in zip(lvls, vals):
                if x in (1, 4):
                    ax1.text(x, y - 4.4, f"{y:.0f}%", ha="center", va="top", fontsize=7.6, fontweight="bold", color=M_INDIGO)
                else:
                    ax1.text(x, y + 4.2, f"{y:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=M_INDIGO)

    ax1.axhline(50, color=K_MID, ls="--", lw=0.85, zorder=1)
    ax1.set_xticks(lvls); ax1.set_xticklabels(lvl_labels, fontsize=8.0)
    ax1.set_ylim(30, 102); ax1.set_xlim(0.75, 4.25)
    ax1.set_ylabel("Balanced Accuracy (%)")
    ax1.set_title(f"(a) Compositional Hierarchy (qwen2.5vl:32b, n = {n_tot})", fontweight="bold", fontsize=9.5, pad=8)
    _clean(ax1, "y")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.6)

    # Panel B: Cross-Family Causal Step Interventions (Delta vs Intact!)
    ivs = ["truncated", "step_deletion", "param_shift", "permuted", "intact"]
    iv_lbls = [
        "Truncated\n(drop Section)",
        "Step Deletion\n(drop Plan)",
        "Param. Shift\n(wrong coord)",
        "Permuted\n(Sec → Plan)",
        "Intact Chain\n(baseline)",
    ]
    base32 = _bal([r for r in d32["exp3"] if r["intervention"] == "intact"])
    base12 = _bal([r for r in d12["exp3"] if r["intervention"] == "intact"])
    y = np.arange(len(ivs))
    ax2.axvline(0, color=K_DARK, lw=0.9, zorder=2)

    for yi, iv in enumerate(ivs):
        del32 = _bal([r for r in d32["exp3"] if r["intervention"] == iv]) - base32
        del12 = _bal([r for r in d12["exp3"] if r["intervention"] == iv]) - base12
        ax2.plot([del12, del32], [yi, yi], color=K_PALE, lw=2.0, zorder=1)
        ax2.scatter([del12], [yi], s=86, color=M_SAND, edgecolors=K_BLACK, lw=0.9, zorder=4, label=f"gemma3:12b (base {base12:.1f}%)" if yi == 0 else "")
        ax2.scatter([del32], [yi], s=86, color=M_INDIGO, edgecolors=K_BLACK, lw=0.9, zorder=4, label=f"qwen2.5vl:32b (base {base32:.1f}%)" if yi == 0 else "")
        if iv != "intact":
            ax2.text(del32 + (-1.0 if del32 < 0 else 1.0), yi + 0.19, f"{del32:+.1f} pp",
                     ha="right" if del32 < 0 else "left", va="bottom", fontsize=7.0, fontweight="bold", color=M_INDIGO)

    ax2.set_yticks(y); ax2.set_yticklabels(iv_lbls, fontsize=8.0)
    ax2.set_xlim(-22, 16)
    ax2.set_xlabel("Δ Balanced Accuracy vs. Intact Chain (pp)")
    ax2.set_title(f"(b) Cross-Family Causal Interventions (n = {n_tot})", fontweight="bold", fontsize=9.5, pad=8)
    _clean(ax2, "x")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.5)

    plt.tight_layout(w_pad=2.4)
    out = FIG_DIR / "fig7_ttd_exp23.png"
    fig.savefig(out, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
