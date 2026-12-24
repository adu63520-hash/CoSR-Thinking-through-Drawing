"""Re-render camera-ready 5-building figure with zero label overlap."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import OUTPUT_DIR, configure_matplotlib
from src.run_5bldg_extension import MODES, MODE_LABELS, _metrics


def main():
    configure_matplotlib()
    records = json.loads((OUTPUT_DIR / "patterns_5bldg_32b_merged.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), gridspec_kw={"width_ratios": [1.18, 1.0]})

    x = np.arange(len(MODES))
    stats = [_metrics([r for r in records if r["mode"] == m]) for m in MODES]
    bals = [s["bal_acc"] for s in stats]
    yerr_lo = [max(0.0, s["bal_acc"] - s["ci_lo"]) for s in stats]
    yerr_hi = [max(0.0, s["ci_hi"] - s["bal_acc"]) for s in stats]
    colors = ["#94A3B8", "#2A9D8F", "#E76F51", "#457B9D"]

    bars = ax1.bar(
        x, bals, width=0.58, color=colors, edgecolor="#1F2937", lw=0.85,
        yerr=[yerr_lo, yerr_hi], capsize=4, error_kw={"elinewidth": 1.0, "ecolor": "#374151"},
    )
    for bar, s in zip(bars, stats):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            min(109.0, s["ci_hi"] + 2.2),
            f"{s['bal_acc']:.1f}%\n({s['avg_steps']:.2f} steps)",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        )
    ax1.axhline(50.0, color="#DC2626", ls="--", lw=1.0, label="Chance (50%)")
    ax1.axvline(2.5, color="#6B7280", ls=":", lw=1.1)
    ax1.text(2.55, 108.5, "Symbolic\nAug. →", fontsize=7.6, color="#4B5563", va="top", ha="left")
    ax1.set_ylim(0, 121)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODE_LABELS[m] for m in MODES], fontsize=8.5)
    ax1.set_ylabel("Balanced Accuracy (%)")
    ax1.set_title(f"(a) 5-Building Multi-Turn CoSR (qwen2.5vl:32b, n = {stats[0]['n']})", fontweight="bold", pad=8)
    ax1.grid(axis="y", ls="--", lw=0.5, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, edgecolor="#CBD5E1", loc="lower left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Carefully offset annotations so zero overlap occurs in Panel (b)
    offsets = {
        "view_only": (0, -24, "center"),
        "cosr_solid": (0, 11, "center"),
        "cosr_full": (0, -24, "center"),
        "cosr_labeled": (0, 11, "center"),
    }
    short_lbl = {
        "view_only": "View-Only CoT\n(Axon Only)",
        "cosr_solid": "CoSR Solid\n(Plan + Sec)",
        "cosr_full": "CoSR + Pure Void\n(Uniform Color)",
        "cosr_labeled": "CoSR + Labeled Void\n(Symbolic-Assisted)",
    }
    for m, s, c in zip(MODES, stats, colors):
        dx, dy, ha = offsets[m]
        ax2.scatter([s["avg_s"]], [s["bal_acc"]], s=145, color=c, edgecolor="#1F2937", lw=0.9, zorder=5)
        ax2.annotate(
            short_lbl[m],
            (s["avg_s"], s["bal_acc"]),
            xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.9, color="#1F2937",
        )
    ax2.axhline(50.0, color="#DC2626", ls="--", lw=0.9, alpha=0.8)
    ax2.set_xlabel("Mean Reasoning Time per Task (s)")
    ax2.set_ylabel("Balanced Accuracy (%)")
    ax2.set_xlim(36.5, 57.5)
    ax2.set_ylim(30, 86)
    ax2.set_title("(b) Accuracy–Latency Trade-off (5 Buildings)", fontweight="bold", pad=8)
    ax2.grid(True, ls="--", lw=0.5, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "patterns_5bldg_32b_final.png"
    fig.savefig(out_path, dpi=260)
    plt.close(fig)
    print(f"Re-rendered polished figure -> {out_path}")


if __name__ == "__main__":
    main()
