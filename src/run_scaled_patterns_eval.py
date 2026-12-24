"""Scaled 3-Building Architectural CoT (CoSR) & Gestalt Color-Interference Study.

Tests 4 autonomous multi-turn agent modes on 12 strictly balanced (6 YES / 6 NO)
programmatically verified tasks spanning 3 real IFC building typologies:
  - AC20-FZK-Haus       (2-storey residential house)
  - Duplex_A_20110907   (4-storey two-unit duplex)
  - AC20-Institute-Var-2 (5-storey institutional building)

Modes:
  1. view_only    : camera rotation/elevation only (`axon`) [CoV/Think3D-style]
  2. cosr_solid   : `axon` + `plan` + `section` (pure orthographic CoSR)
  3. cosr_full    : + `void_plan`/`void_section` (UNIFORM single-color Pure Void)
  4. cosr_labeled : + `void_plan`/`void_section` (component-colored symbolic-assisted Void)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CURATED_IFCS, OUTPUT_DIR, configure_matplotlib
from src.cosr_agent import run_agent_episode
from src.ifc_loader import load_ifc_scene
from src.void_engine import compute_spatial_inversion

MODES = ["view_only", "cosr_solid", "cosr_full", "cosr_labeled"]
MODE_LABELS = {
    "view_only": "View-Only CoT\n(Axon Only)",
    "cosr_solid": "CoSR Solid\n(Plan + Sec)",
    "cosr_full": "CoSR + Pure Void\n(Uniform Color)",
    "cosr_labeled": "CoSR + Labeled Void\n(Symbolic-Assisted)",
}


def _bootstrap_balacc_ci(recs: List[Dict], n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(recs)
    if n == 0:
        return 0.0, 0.0, 0.0

    def _bal(sample: List[Dict]) -> float:
        ys = [r for r in sample if r["gold"] == "YES"]
        ns = [r for r in sample if r["gold"] == "NO"]
        tpr = sum(1 for r in ys if r["pred"] == "YES") / len(ys) * 100.0 if ys else 0.0
        tnr = sum(1 for r in ns if r["pred"] == "NO") / len(ns) * 100.0 if ns else 0.0
        return 0.5 * (tpr + tnr)

    point = _bal(recs)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(_bal([recs[i] for i in idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def _metrics(recs: List[Dict]) -> Dict:
    bal, lo, hi = _bootstrap_balacc_ci(recs)
    raw = sum(1 for r in recs if r["correct"]) / len(recs) * 100.0 if recs else 0.0
    py = sum(1 for r in recs if r["pred"] == "YES")
    pn = sum(1 for r in recs if r["pred"] == "NO")
    pu = sum(1 for r in recs if r["pred"] not in ("YES", "NO"))
    return {
        "bal_acc": bal,
        "ci_lo": lo,
        "ci_hi": hi,
        "raw_acc": raw,
        "avg_steps": float(np.mean([r["num_tool_steps"] for r in recs])) if recs else 0.0,
        "avg_s": float(np.mean([r["total_elapsed_s"] for r in recs])) if recs else 0.0,
        "pred": f"{py}Y/{pn}N/{pu}?",
    }


def _build_tasks(scenes: Dict) -> List[Dict]:
    fzk_s = compute_spatial_inversion(scenes["fzk_haus"], pitch=0.22, sealed_portals=True)
    fzk_o = compute_spatial_inversion(scenes["fzk_haus"], pitch=0.22, sealed_portals=False)
    dup_o = compute_spatial_inversion(scenes["duplex"], pitch=0.24, sealed_portals=False)
    inst_s = compute_spatial_inversion(scenes["institute"], pitch=0.32, sealed_portals=True, min_region_m3=5.0)
    inst_o = compute_spatial_inversion(scenes["institute"], pitch=0.32, sealed_portals=False, min_region_m3=5.0)

    def _lbl(v, pt):
        return int(v.void_labels[v.slice_index("x", pt[0]), v.slice_index("y", pt[1]), v.slice_index("z", pt[2])])

    specs = [
        # --- AC20-FZK-Haus (6 tasks: 3 YES, 3 NO) ---
        ("fzk_vert_no", "fzk_haus", fzk_s, (9.8, 5.2, 1.45), (9.8, 5.2, 4.20),
         "Point A is at (x=9.8, y=5.2, z=1.45 m) and Point B is directly above it at (x=9.8, y=5.2, z=4.20 m). Under sealed doors, is there a direct vertical opening connecting A and B without crossing a solid floor slab?"),
        ("fzk_vert_yes", "fzk_haus", fzk_s, (2.0, 5.2, 1.45), (2.0, 5.2, 4.20),
         "Point A is at (x=2.0, y=5.2, z=1.45 m) and Point B is at (x=2.0, y=5.2, z=4.20 m). Under sealed doors, do A and B belong to the same continuous interior region (connected via an open stair/vertical opening)?"),
        ("fzk_h_sealed_no", "fzk_haus", fzk_s, (2.0, 8.0, 1.45), (9.8, 8.0, 1.45),
         "Point A is at (x=2.0, y=8.0, z=1.45 m) and Point B is at (x=9.8, y=8.0, z=1.45 m). With doors sealed closed, can you walk between A and B strictly inside interior free space without crossing a wall or closed door?"),
        ("fzk_h_sealed_yes", "fzk_haus", fzk_s, (2.0, 2.2, 1.45), (9.8, 2.2, 1.45),
         "Point A is at (x=2.0, y=2.2, z=1.45 m) and Point B is at (x=9.8, y=2.2, z=1.45 m). With doors sealed closed, can you walk between A and B strictly inside interior free space without crossing a wall or closed door?"),
        ("fzk_h_open_yes", "fzk_haus", fzk_o, (2.0, 8.0, 1.45), (9.8, 8.0, 1.45),
         "Point A is at (x=2.0, y=8.0, z=1.45 m) and Point B is at (x=9.8, y=8.0, z=1.45 m). With interior doors OPEN, are A and B connected inside the building without crossing any solid wall?"),
        ("fzk_h_sealed_no2", "fzk_haus", fzk_s, (2.0, 8.0, 1.45), (5.8, 8.0, 1.45),
         "Point A is at (x=2.0, y=8.0, z=1.45 m) and Point B is at (x=5.8, y=8.0, z=1.45 m). With doors sealed closed, can you walk between A and B strictly inside interior free space without crossing a wall or closed door?"),
        # --- Duplex_A_20110907 (2 tasks: 1 YES, 1 NO) ---
        ("dup_cross_no", "duplex", dup_o, (2.2, -8.9, 1.60), (6.6, -8.9, 1.60),
         "Point A is at (x=2.2, y=-8.9, z=1.60 m) and Point B is at (x=6.6, y=-8.9, z=1.60 m). With interior doors OPEN, are A and B in the same connected dwelling interior without crossing a solid wall?"),
        ("dup_same_yes", "duplex", dup_o, (1.5, -8.9, 1.60), (3.0, -8.9, 1.60),
         "Point A is at (x=1.5, y=-8.9, z=1.60 m) and Point B is at (x=3.0, y=-8.9, z=1.60 m). With interior doors OPEN, are A and B in the same connected interior without crossing a solid wall?"),
        # --- AC20-Institute-Var-2 (4 tasks: 2 YES, 2 NO) ---
        ("inst_sealed_no1", "institute", inst_s, (12.1, 4.4, 1.50), (10.5, 11.4, 1.50),
         "Point A is at (x=12.1, y=4.4, z=1.50 m) and Point B is at (x=10.5, y=11.4, z=1.50 m) on the ground floor. With doors sealed closed, can you walk between A and B without crossing a solid wall or closed door?"),
        ("inst_sealed_no2", "institute", inst_s, (12.1, 4.4, 1.50), (37.4, 4.4, 1.82),
         "Point A is at (x=12.1, y=4.4, z=1.50 m) and Point B is at (x=37.4, y=4.4, z=1.82 m) on the ground floor. With doors sealed closed, can you walk between A and B without crossing a solid wall or closed door?"),
        ("inst_open_yes1", "institute", inst_o, (12.1, 4.4, 1.50), (10.5, 11.4, 1.50),
         "Point A is at (x=12.1, y=4.4, z=1.50 m) and Point B is at (x=10.5, y=11.4, z=1.50 m) on the ground floor. With interior doors OPEN, are A and B in the same connected interior without crossing a solid wall?"),
        ("inst_open_yes2", "institute", inst_o, (12.1, 4.4, 1.50), (37.4, 4.4, 1.82),
         "Point A is at (x=12.1, y=4.4, z=1.50 m) and Point B is at (x=37.4, y=4.4, z=1.82 m) on the ground floor. With interior doors OPEN, are A and B in the same connected interior without crossing a solid wall?"),
    ]

    tasks = []
    yes_n = no_n = 0
    for tid, bkey, vres, pA, pB, qtxt in specs:
        la, lb = _lbl(vres, pA), _lbl(vres, pB)
        assert la > 0 and lb > 0, f"{tid}: outside void! la={la}, lb={lb}"
        gold = "YES" if la == lb else "NO"
        yes_n += int(gold == "YES")
        no_n += int(gold == "NO")
        print(f"  [{gold:3s}] {tid:16s} ({bkey:9s}) la={la}, lb={lb}")
        tasks.append({
            "id": tid,
            "building": bkey,
            "question": f"{qtxt} Answer YES or NO.",
            "gold": gold,
            "markers": [(pA[0], pA[1], pA[2], "A"), (pB[0], pB[1], pB[2], "B")],
        })
    print(f"Verified {len(tasks)} tasks across 3 buildings: {yes_n} YES / {no_n} NO")
    return tasks


def plot_scaled(records: List[Dict], model: str, out_path: Path):
    configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.18, 1.0]})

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
            min(109.0, s["ci_hi"] + 2.0),
            f"{s['bal_acc']:.1f}%\n({s['avg_steps']:.2f} steps)",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold",
        )
    ax1.axhline(50.0, color="#DC2626", ls="--", lw=1.0, label="Chance (50%)")
    ax1.axvline(2.5, color="#6B7280", ls=":", lw=1.1)
    ax1.text(2.55, 108.0, "Symbolic\nAug. →", fontsize=7.6, color="#4B5563", va="top", ha="left")
    ax1.set_ylim(0, 120)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODE_LABELS[m] for m in MODES], fontsize=8.5)
    ax1.set_ylabel("Balanced Accuracy (%)")
    ax1.set_title(f"(a) 3-Building Multi-Turn CoSR ({model}, n = 12)", fontweight="bold", pad=8)
    ax1.grid(axis="y", ls="--", lw=0.5, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, edgecolor="#CBD5E1", loc="lower left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Mean latency vs. Balanced Accuracy (efficiency frontier)
    for m, s, c in zip(MODES, stats, colors):
        ax2.scatter([s["avg_s"]], [s["bal_acc"]], s=140, color=c, edgecolor="#1F2937", lw=0.9, zorder=5)
        ax2.annotate(
            MODE_LABELS[m].replace("\n", " "),
            (s["avg_s"], s["bal_acc"]),
            xytext=(6, 4), textcoords="offset points", fontsize=7.8, color="#1F2937",
        )
    ax2.axhline(50.0, color="#DC2626", ls="--", lw=0.9, alpha=0.8)
    ax2.set_xlabel("Mean Reasoning Time per Task (s)")
    ax2.set_ylabel("Balanced Accuracy (%)")
    ax2.set_ylim(25, 110)
    ax2.set_title("(b) Accuracy–Latency Trade-off", fontweight="bold", pad=8)
    ax2.grid(True, ls="--", lw=0.5, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved scaled Patterns figure -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5vl:7b")
    parser.add_argument("--max-steps", type=int, default=3)
    args = parser.parse_args()

    scenes = {
        "fzk_haus": load_ifc_scene(CURATED_IFCS["fzk_haus"]),
        "duplex": load_ifc_scene(CURATED_IFCS["duplex"]),
        "institute": load_ifc_scene(CURATED_IFCS["institute"]),
    }
    print("Verifying 12 balanced tasks across 3 real IFC buildings...")
    tasks = _build_tasks(scenes)

    out_json = OUTPUT_DIR / f"scaled_cosr_{args.model.replace(':', '_')}.json"
    all_records: List[Dict] = []
    for mode in MODES:
        print(f"\n=== Mode: {mode} | Model: {args.model} ===")
        for t in tasks:
            tr = run_agent_episode(
                model=args.model,
                scene=scenes[t["building"]],
                question=t["question"],
                gold=t["gold"],
                mode=mode,
                max_steps=args.max_steps,
                markers=t["markers"],
                run_name=f"sc_{t['id']}",
            )
            tr["task_id"] = t["id"]
            tr["building"] = t["building"]
            all_records.append(tr)
        m = _metrics([r for r in all_records if r["mode"] == mode])
        print(
            f"  >> {mode:12s}: BalAcc={m['bal_acc']:5.1f}% [{m['ci_lo']:.1f},{m['ci_hi']:.1f}] "
            f"| Raw={m['raw_acc']:5.1f}% | Pred={m['pred']} | steps={m['avg_steps']:.2f} | t={m['avg_s']:.1f}s",
            flush=True,
        )
        out_json.write_text(json.dumps(all_records, indent=2, ensure_ascii=False))

    plot_scaled(all_records, args.model, OUTPUT_DIR / f"patterns_scaled_cosr_{args.model.replace(':', '_')}.png")


if __name__ == "__main__":
    main()
