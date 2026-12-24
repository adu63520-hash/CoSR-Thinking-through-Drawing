"""Multi-turn Architectural CoT (CoSR) Benchmark Suite.

Compares 3 autonomous multi-turn agent modes on the SAME frozen VLM:
  1. view_only  : camera rotation/elevation only (`axon`) [CoV/Think3D-style]
  2. cosr_solid : `axon` + `plan` + `section` (traditional linework)
  3. cosr_full  : `axon` + `plan` + `section` + `void_plan` + `void_section` (Pure Void)

All tasks are strictly balanced (4 YES / 4 NO) and programmatically verified
against real IFC voxel topology (AC20-FZK-Haus & Duplex_A_20110907), with ZERO
connected-component pre-coloring leaked to the VLM.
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


MODES = ["view_only", "cosr_solid", "cosr_full"]
MODE_LABELS = {
    "view_only": "View-Only CoT\n(Axon Only)",
    "cosr_solid": "CoSR Solid\n(Plan + Sec)",
    "cosr_full": "CoSR + Pure Void\n(Full Arch CoT)",
}


def _metrics(recs: List[Dict]) -> Dict:
    y_tot = sum(1 for r in recs if r["gold"] == "YES")
    n_tot = sum(1 for r in recs if r["gold"] == "NO")
    tp = sum(1 for r in recs if r["gold"] == "YES" and r["pred"] == "YES")
    tn = sum(1 for r in recs if r["gold"] == "NO" and r["pred"] == "NO")
    tpr = tp / y_tot * 100.0 if y_tot else 0.0
    tnr = tn / n_tot * 100.0 if n_tot else 0.0
    raw = (tp + tn) / len(recs) * 100.0 if recs else 0.0
    bal = 0.5 * (tpr + tnr)
    avg_steps = float(np.mean([r["num_tool_steps"] for r in recs])) if recs else 0.0
    avg_s = float(np.mean([r["total_elapsed_s"] for r in recs])) if recs else 0.0
    py = sum(1 for r in recs if r["pred"] == "YES")
    pn = sum(1 for r in recs if r["pred"] == "NO")
    pu = sum(1 for r in recs if r["pred"] not in ("YES", "NO"))
    return {
        "raw_acc": raw,
        "bal_acc": bal,
        "tpr": tpr,
        "tnr": tnr,
        "avg_steps": avg_steps,
        "avg_s": avg_s,
        "pred_counts": f"{py}Y/{pn}N/{pu}?",
    }


def _build_tasks(scenes: Dict) -> List[Dict]:
    # Verify every single task programmatically against the voxel void engine!
    fzk_s = compute_spatial_inversion(scenes["fzk_haus"], pitch=0.22, sealed_portals=True)
    fzk_o = compute_spatial_inversion(scenes["fzk_haus"], pitch=0.22, sealed_portals=False)
    dup_o = compute_spatial_inversion(scenes["duplex"], pitch=0.24, sealed_portals=False)

    def _lbl(v, pt):
        return int(v.void_labels[v.slice_index("x", pt[0]), v.slice_index("y", pt[1]), v.slice_index("z", pt[2])])

    raw_specs = [
        # (id, bkey, void_res, sealed_str, pA, pB, q_template)
        ("fzk_vert_no", "fzk_haus", fzk_s, "sealed doors", (9.8, 5.2, 1.45), (9.8, 5.2, 4.20),
         "Point A is at (x=9.8, y=5.2, z=1.45 m) on the ground floor and Point B is directly above it at (x=9.8, y=5.2, z=4.20 m) on the upper floor. Under sealed doors, is there a direct vertical opening connecting A and B without crossing a solid floor slab?"),
        ("fzk_vert_yes", "fzk_haus", fzk_s, "sealed doors", (2.0, 5.2, 1.45), (2.0, 5.2, 4.20),
         "Point A is at (x=2.0, y=5.2, z=1.45 m) on the ground floor and Point B is at (x=2.0, y=5.2, z=4.20 m) on the upper floor. Under sealed doors, do A and B belong to the same continuous interior region (e.g., connected via an open stair/vertical opening)?"),
        ("fzk_h_sealed_no", "fzk_haus", fzk_s, "sealed doors", (2.0, 8.0, 1.45), (9.8, 8.0, 1.45),
         "Point A is at (x=2.0, y=8.0, z=1.45 m) and Point B is at (x=9.8, y=8.0, z=1.45 m) on the ground floor. With doors sealed closed, can you walk between A and B strictly inside interior free space without crossing a wall or closed door?"),
        ("fzk_h_sealed_yes", "fzk_haus", fzk_s, "sealed doors", (2.0, 2.2, 1.45), (9.8, 2.2, 1.45),
         "Point A is at (x=2.0, y=2.2, z=1.45 m) and Point B is at (x=9.8, y=2.2, z=1.45 m) on the ground floor. With doors sealed closed, can you walk between A and B strictly inside interior free space without crossing a wall or closed door?"),
        ("fzk_h_open_yes", "fzk_haus", fzk_o, "open doors", (2.0, 8.0, 1.45), (9.8, 8.0, 1.45),
         "Point A is at (x=2.0, y=8.0, z=1.45 m) and Point B is at (x=9.8, y=8.0, z=1.45 m) on the ground floor. With interior doors OPEN, are A and B connected inside the building without crossing any solid wall?"),
        ("dup_cross_no", "duplex", dup_o, "open doors", (2.2, -8.9, 1.60), (6.6, -8.9, 1.60),
         "Point A is at (x=2.2, y=-8.9, z=1.60 m) and Point B is at (x=6.6, y=-8.9, z=1.60 m) in this building. With interior doors OPEN, are A and B in the same connected dwelling interior without crossing a solid wall?"),
        ("dup_same_yes", "duplex", dup_o, "open doors", (1.5, -8.9, 1.60), (3.0, -8.9, 1.60),
         "Point A is at (x=1.5, y=-8.9, z=1.60 m) and Point B is at (x=3.0, y=-8.9, z=1.60 m) in this building. With interior doors OPEN, are A and B in the same connected interior without crossing a solid wall?"),
        ("fzk_h_sealed_no2", "fzk_haus", fzk_s, "sealed doors", (2.0, 8.0, 1.45), (5.8, 8.0, 1.45),
         "Point A is at (x=2.0, y=8.0, z=1.45 m) and Point B is at (x=5.8, y=8.0, z=1.45 m) on the ground floor. With doors sealed closed, can you walk between A and B strictly inside interior free space without crossing a wall or closed door?"),
    ]

    tasks = []
    for tid, bkey, vres, sdesc, pA, pB, qtxt in raw_specs:
        la, lb = _lbl(vres, pA), _lbl(vres, pB)
        assert la > 0 and lb > 0, f"{tid} outside void! la={la}, lb={lb}"
        gold = "YES" if la == lb else "NO"
        print(f"  [{gold:3s}] {tid:16s} ({bkey}, {sdesc}) la={la}, lb={lb}")
        tasks.append({
            "id": tid,
            "building": bkey,
            "question": f"{qtxt} Answer YES or NO.",
            "gold": gold,
            "markers": [(pA[0], pA[1], pA[2], "A"), (pB[0], pB[1], pB[2], "B")],
        })
    return tasks


def plot_suite(records: List[Dict], model: str, out_path: Path):
    configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel (a): Balanced Accuracy vs Raw Accuracy across the 3 CoT modes
    x = np.arange(len(MODES))
    w = 0.34
    bal_vals = [_metrics([r for r in records if r["mode"] == m])["bal_acc"] for m in MODES]
    raw_vals = [_metrics([r for r in records if r["mode"] == m])["raw_acc"] for m in MODES]

    b1 = ax1.bar(x - w / 2, bal_vals, width=w, color="#2A9D8F", edgecolor="#1F2937", lw=0.8, label="Balanced Accuracy")
    b2 = ax1.bar(x + w / 2, raw_vals, width=w, color="#CBD5E1", edgecolor="#1F2937", lw=0.8, label="Raw Accuracy")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.axhline(50.0, color="#DC2626", ls="--", lw=1.0, label="Chance (50%)")
    ax1.set_ylim(0, 114)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODE_LABELS[m] for m in MODES])
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title(f"(a) Multi-Turn CoT Performance ({model})", fontweight="bold", pad=8)
    ax1.grid(axis="y", ls="--", lw=0.5, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, edgecolor="#CBD5E1", loc="upper left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Autonomous operator usage in `cosr_full`
    op_names = ["axon", "plan", "section", "void_plan", "void_section"]
    op_counts = Counter()
    for r in records:
        if r["mode"] == "cosr_full":
            for st in r["steps"][1:]:
                lbl = st["label"].split("(")[0].strip()
                op_counts[lbl] += 1
    vals = [op_counts.get(k, 0) for k in op_names]
    colors = ["#94A3B8", "#457B9D", "#264653", "#2A9D8F", "#E76F51"]
    bars = ax2.barh(op_names, vals, color=colors, edgecolor="#1F2937", lw=0.8)
    for bar, v in zip(bars, vals):
        ax2.text(v + 0.2, bar.get_y() + bar.get_height() / 2, str(v), va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("Autonomous Invocations (count)")
    ax2.set_title("(b) Operator Selection in CoSR + Pure Void", fontweight="bold", pad=8)
    ax2.set_xlim(0, max(vals + [3]) + 2.2)
    ax2.grid(axis="x", ls="--", lw=0.5, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved CoSR suite summary chart -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5vl:7b")
    parser.add_argument("--max-steps", type=int, default=3)
    args = parser.parse_args()

    scenes = {
        "fzk_haus": load_ifc_scene(CURATED_IFCS["fzk_haus"]),
        "duplex": load_ifc_scene(CURATED_IFCS["duplex"]),
    }
    print("Verifying 8 balanced multi-turn CoSR tasks...")
    tasks = _build_tasks(scenes)

    out_json = OUTPUT_DIR / f"cosr_suite_{args.model.replace(':', '_')}.json"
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
                run_name=f"suite_{t['id']}",
            )
            tr["task_id"] = t["id"]
            all_records.append(tr)
        m = _metrics([r for r in all_records if r["mode"] == mode])
        print(
            f"  >> {mode:12s}: RawAcc={m['raw_acc']:5.1f}% | BalAcc={m['bal_acc']:5.1f}% "
            f"| Pred={m['pred_counts']} | avg_steps={m['avg_steps']:.2f} | avg_t={m['avg_s']:.1f}s",
            flush=True,
        )
        out_json.write_text(json.dumps(all_records, indent=2, ensure_ascii=False))

    plot_suite(all_records, args.model, OUTPUT_DIR / f"cosr_suite_summary_{args.model.replace(':', '_')}.png")


if __name__ == "__main__":
    main()
