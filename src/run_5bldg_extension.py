"""Extend 3-building CoSR evaluation to 5 real IFC buildings (n = 24 balanced tasks).

Adds 12 new programmatically verified tasks (6 YES / 6 NO) on:
  - Office Building Architectural.ifc (5-storey office, 251 walls, 15 stairs)
  - AC-20-Smiley-West-10-Bldg.ifc     (5-storey 10-unit apartment, 281 walls, 30 stairs)

Merges cleanly with the saved 12-task 3-building run (`scaled_cosr_qwen2.5vl_32b.json`)
to report:
  - Balanced Accuracy + 2000-resample Bootstrap 95% CI
  - Exact paired McNemar's test p-values across modes
  - Accuracy–Latency trade-off figure (Times New Roman / Liberation Serif)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import OUTPUT_DIR, configure_matplotlib
from src.cosr_agent import run_agent_episode
from src.ifc_loader import load_ifc_scene
from src.void_engine import compute_spatial_inversion

OFFICE_IFC = Path("/home/liudeli/Documents/Paper/BIMpatterns/data/ifc/corpus/IBPSA_WP22/Use Cases/LiNear building - Ifc2x3/Office Building Architectural.ifc")
SMILEY_IFC = Path("/home/liudeli/Documents/Paper/BIMpatterns/data/ifc/corpus/IBPSA_WP22/IFC_Files/MISC/AC-20-Smiley-West-10-Bldg.ifc")

MODES = ["view_only", "cosr_solid", "cosr_full", "cosr_labeled"]
MODE_LABELS = {
    "view_only": "View-Only CoT\n(Axon Only)",
    "cosr_solid": "CoSR Solid\n(Plan + Sec)",
    "cosr_full": "CoSR + Pure Void\n(Uniform Color)",
    "cosr_labeled": "CoSR + Labeled Void\n(Symbolic-Assisted)",
}


def _bootstrap_balacc_ci(recs: List[Dict], n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(recs)

    def _bal(sample):
        ys = [r for r in sample if r["gold"] == "YES"]
        ns = [r for r in sample if r["gold"] == "NO"]
        tpr = sum(1 for r in ys if r["pred"] == "YES") / len(ys) * 100.0 if ys else 0.0
        tnr = sum(1 for r in ns if r["pred"] == "NO") / len(ns) * 100.0 if ns else 0.0
        return 0.5 * (tpr + tnr)

    pt = _bal(recs)
    boots = [_bal([recs[i] for i in rng.integers(0, n, size=n)]) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def _exact_mcnemar(recs_a: List[Dict], recs_b: List[Dict]) -> tuple[int, int, float]:
    """Compare two modes on paired task_ids: returns (b=A_only, c=B_only, p_value)."""
    ma = {r["task_id"]: bool(r["correct"]) for r in recs_a}
    mb = {r["task_id"]: bool(r["correct"]) for r in recs_b}
    common = sorted(set(ma) & set(mb))
    a_only = sum(1 for k in common if ma[k] and not mb[k])
    b_only = sum(1 for k in common if not ma[k] and mb[k])
    n_disc = a_only + b_only
    p = float(binomtest(min(a_only, b_only), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return a_only, b_only, p


def _metrics(recs: List[Dict]) -> Dict:
    bal, lo, hi = _bootstrap_balacc_ci(recs)
    py = sum(1 for r in recs if r["pred"] == "YES")
    pn = sum(1 for r in recs if r["pred"] == "NO")
    pu = sum(1 for r in recs if r["pred"] not in ("YES", "NO"))
    return {
        "n": len(recs),
        "bal_acc": bal,
        "ci_lo": lo,
        "ci_hi": hi,
        "avg_steps": float(np.mean([r["num_tool_steps"] for r in recs])),
        "avg_s": float(np.mean([r["total_elapsed_s"] for r in recs])),
        "pred": f"{py}Y/{pn}N/{pu}?",
    }


def _build_new_tasks(scenes: Dict) -> List[Dict]:
    off_s = compute_spatial_inversion(scenes["office"], pitch=0.36, sealed_portals=True, min_region_m3=6.0)
    off_o = compute_spatial_inversion(scenes["office"], pitch=0.36, sealed_portals=False, min_region_m3=6.0)
    smi_s = compute_spatial_inversion(scenes["smiley"], pitch=0.38, sealed_portals=True, min_region_m3=6.0)
    smi_o = compute_spatial_inversion(scenes["smiley"], pitch=0.38, sealed_portals=False, min_region_m3=6.0)

    def _lbl(v, pt):
        return int(v.void_labels[v.slice_index("x", pt[0]), v.slice_index("y", pt[1]), v.slice_index("z", pt[2])])

    specs = [
        # Office Building Architectural (4 tasks: 2 NO, 2 YES)
        ("off_open_no", "office", off_o, (4.6, 9.3, 1.76), (-10.5, -3.0, 1.76),
         "Point A is at (x=4.6, y=9.3, z=1.76 m) and Point B is at (x=-10.5, y=-3.0, z=1.76 m) on the ground floor. With interior doors OPEN, are A and B in the same connected interior without crossing a solid wall?"),
        ("off_sealed_no", "office", off_s, (4.6, 9.3, 1.76), (-10.5, -3.0, 1.76),
         "Point A is at (x=4.6, y=9.3, z=1.76 m) and Point B is at (x=-10.5, y=-3.0, z=1.76 m) on the ground floor. With doors sealed closed, can you walk between A and B without crossing a solid wall or closed door?"),
        ("off_same_yes1", "office", off_s, (4.6, 9.3, 1.76), (5.5, 9.3, 1.76),
         "Point A is at (x=4.6, y=9.3, z=1.76 m) and Point B is at (x=5.5, y=9.3, z=1.76 m) on the ground floor. With doors sealed closed, can you walk between A and B strictly inside the same interior room without crossing a wall or closed door?"),
        ("off_same_yes2", "office", off_o, (-10.5, -3.0, 1.76), (-9.6, -3.0, 1.76),
         "Point A is at (x=-10.5, y=-3.0, z=1.76 m) and Point B is at (x=-9.6, y=-3.0, z=1.76 m) on the ground floor. With interior doors OPEN, are A and B in the same connected interior without crossing a solid wall?"),
        # AC-20-Smiley-West-10-Bldg (8 tasks: 4 NO cross-unit, 4 YES same-unit)
        ("smi_cross_no1", "smiley", smi_o, (56.6, 3.9, 1.50), (26.6, 3.9, 1.50),
         "Point A is at (x=56.6, y=3.9, z=1.50 m) and Point B is at (x=26.6, y=3.9, z=1.50 m) on the ground floor. With interior doors OPEN, are A and B in the same connected apartment unit without crossing a solid party wall?"),
        ("smi_cross_no2", "smiley", smi_o, (18.9, 3.9, 1.50), (49.0, 3.9, 1.50),
         "Point A is at (x=18.9, y=3.9, z=1.50 m) and Point B is at (x=49.0, y=3.9, z=1.50 m) on the ground floor. With interior doors OPEN, are A and B in the same connected apartment unit without crossing a solid party wall?"),
        ("smi_cross_no3", "smiley", smi_o, (11.3, 3.9, 1.50), (41.4, 3.9, 1.50),
         "Point A is at (x=11.3, y=3.9, z=1.50 m) and Point B is at (x=41.4, y=3.9, z=1.50 m) on the ground floor. With interior doors OPEN, are A and B in the same connected apartment unit without crossing a solid party wall?"),
        ("smi_cross_no4", "smiley", smi_s, (71.4, 3.9, 1.50), (4.1, 3.9, 1.50),
         "Point A is at (x=71.4, y=3.9, z=1.50 m) and Point B is at (x=4.1, y=3.9, z=1.50 m) on the ground floor. With doors sealed closed, can you walk between A and B inside the building without crossing a wall or closed door?"),
        ("smi_same_yes1", "smiley", smi_o, (56.6, 3.9, 1.50), (57.6, 3.9, 1.50),
         "Point A is at (x=56.6, y=3.9, z=1.50 m) and Point B is at (x=57.6, y=3.9, z=1.50 m) on the ground floor. With interior doors OPEN, are A and B in the same connected interior without crossing a solid wall?"),
        ("smi_same_yes2", "smiley", smi_o, (26.6, 3.9, 1.50), (27.6, 3.9, 1.50),
         "Point A is at (x=26.6, y=3.9, z=1.50 m) and Point B is at (x=27.6, y=3.9, z=1.50 m) on the ground floor. With interior doors OPEN, are A and B in the same connected interior without crossing a solid wall?"),
        ("smi_same_yes3", "smiley", smi_s, (18.9, 3.9, 1.50), (19.9, 3.9, 1.50),
         "Point A is at (x=18.9, y=3.9, z=1.50 m) and Point B is at (x=19.9, y=3.9, z=1.50 m) on the ground floor. With doors sealed closed, can you walk between A and B strictly inside the same interior room without crossing a wall or closed door?"),
        ("smi_same_yes4", "smiley", smi_s, (49.0, 3.9, 1.50), (50.0, 3.9, 1.50),
         "Point A is at (x=49.0, y=3.9, z=1.50 m) and Point B is at (x=50.0, y=3.9, z=1.50 m) on the ground floor. With doors sealed closed, can you walk between A and B strictly inside the same interior room without crossing a wall or closed door?"),
    ]

    tasks = []
    yes_n = no_n = 0
    for tid, bkey, vres, pA, pB, qtxt in specs:
        la, lb = _lbl(vres, pA), _lbl(vres, pB)
        assert la > 0 and lb > 0, f"{tid} outside void! la={la}, lb={lb}"
        gold = "YES" if la == lb else "NO"
        yes_n += int(gold == "YES")
        no_n += int(gold == "NO")
        print(f"  [{gold:3s}] {tid:15s} ({bkey:6s}) la={la}, lb={lb}")
        tasks.append({
            "id": tid,
            "building": bkey,
            "question": f"{qtxt} Answer YES or NO.",
            "gold": gold,
            "markers": [(pA[0], pA[1], pA[2], "A"), (pB[0], pB[1], pB[2], "B")],
        })
    print(f"Verified {len(tasks)} new tasks: {yes_n} YES / {no_n} NO")
    return tasks


def plot_final(records: List[Dict], out_path: Path):
    configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0), gridspec_kw={"width_ratios": [1.18, 1.0]})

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
            ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        )
    ax1.axhline(50.0, color="#DC2626", ls="--", lw=1.0, label="Chance (50%)")
    ax1.axvline(2.5, color="#6B7280", ls=":", lw=1.1)
    ax1.text(2.55, 108.0, "Symbolic\nAug. →", fontsize=7.6, color="#4B5563", va="top", ha="left")
    ax1.set_ylim(0, 120)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODE_LABELS[m] for m in MODES], fontsize=8.5)
    ax1.set_ylabel("Balanced Accuracy (%)")
    ax1.set_title(f"(a) 5-Building Multi-Turn CoSR (qwen2.5vl:32b, n = {stats[0]['n']})", fontweight="bold", pad=8)
    ax1.grid(axis="y", ls="--", lw=0.5, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, edgecolor="#CBD5E1", loc="lower left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for m, s, c in zip(MODES, stats, colors):
        ax2.scatter([s["avg_s"]], [s["bal_acc"]], s=145, color=c, edgecolor="#1F2937", lw=0.9, zorder=5)
        ax2.annotate(
            MODE_LABELS[m].replace("\n", " "),
            (s["avg_s"], s["bal_acc"]),
            xytext=(6, 4), textcoords="offset points", fontsize=7.9, color="#1F2937",
        )
    ax2.axhline(50.0, color="#DC2626", ls="--", lw=0.9, alpha=0.8)
    ax2.set_xlabel("Mean Reasoning Time per Task (s)")
    ax2.set_ylabel("Balanced Accuracy (%)")
    ax2.set_ylim(25, 108)
    ax2.set_title("(b) Accuracy–Latency Trade-off (5 Buildings)", fontweight="bold", pad=8)
    ax2.grid(True, ls="--", lw=0.5, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved final 5-building Patterns figure -> {out_path}")


def main():
    model = "qwen2.5vl:32b"
    base_json = OUTPUT_DIR / "scaled_cosr_qwen2.5vl_32b.json"
    base_records = json.loads(base_json.read_text()) if base_json.exists() else []
    print(f"Loaded {len(base_records)} existing verified 32B traces from 3 buildings.")

    scenes = {
        "office": load_ifc_scene(OFFICE_IFC, include_oracle_spaces=False),
        "smiley": load_ifc_scene(SMILEY_IFC, include_oracle_spaces=False),
    }
    print("Verifying 12 new tasks on Office & Smiley-West...")
    tasks = _build_new_tasks(scenes)

    ext_json = OUTPUT_DIR / "ext2bldg_cosr_qwen2.5vl_32b.json"
    new_records: List[Dict] = []
    for mode in MODES:
        print(f"\n=== Mode: {mode} | New 2 Buildings (Office + Smiley-West) ===")
        for t in tasks:
            tr = run_agent_episode(
                model=model,
                scene=scenes[t["building"]],
                question=t["question"],
                gold=t["gold"],
                mode=mode,
                max_steps=3,
                markers=t["markers"],
                run_name=f"ext_{t['id']}",
            )
            tr["task_id"] = t["id"]
            tr["building"] = t["building"]
            new_records.append(tr)
        ext_json.write_text(json.dumps(new_records, indent=2, ensure_ascii=False))
        m_new = _metrics([r for r in new_records if r["mode"] == mode])
        print(f"  >> New-2bldg {mode:12s}: BalAcc={m_new['bal_acc']:5.1f}% | Pred={m_new['pred']} | steps={m_new['avg_steps']:.2f} | t={m_new['avg_s']:.1f}s", flush=True)

    merged = base_records + new_records
    merged_json = OUTPUT_DIR / "patterns_5bldg_32b_merged.json"
    merged_json.write_text(json.dumps(merged, indent=2, ensure_ascii=False))

    print("\n=== FINAL MERGED 5-BUILDING RESULTS (qwen2.5vl:32b, n=24) ===")
    by_mode = {m: [r for r in merged if r["mode"] == m] for m in MODES}
    for m in MODES:
        s = _metrics(by_mode[m])
        print(f"  FINAL {m:12s}: BalAcc={s['bal_acc']:5.1f}% [{s['ci_lo']:.1f},{s['ci_hi']:.1f}] | n={s['n']} | Pred={s['pred']} | steps={s['avg_steps']:.2f} | t={s['avg_s']:.1f}s")

    print("\n=== EXACT PAIRED McNEMAR TESTS ===")
    for a, b in [("view_only", "cosr_solid"), ("view_only", "cosr_labeled"), ("cosr_solid", "cosr_full"), ("cosr_full", "cosr_labeled")]:
        ao, bo, p = _exact_mcnemar(by_mode[a], by_mode[b])
        print(f"  {a:12s} vs {b:12s}: A_only={ao}, B_only={bo}, exact p = {p:.4f}")

    plot_final(merged, OUTPUT_DIR / "patterns_5bldg_32b_final.png")


if __name__ == "__main__":
    main()
