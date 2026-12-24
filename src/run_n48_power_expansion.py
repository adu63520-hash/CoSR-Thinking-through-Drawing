"""Statistical-power expansion: n = 24 -> n = 48 balanced tasks (24 YES / 24 NO).

Adds 24 brand-new, unseen second-floor (F2) programmatically verified tasks across
4 multi-storey real IFC buildings (Duplex_A, Institute, Office, Smiley-West),
evaluating the key head-to-head comparison:
  - view_only    (CoV/Think3D-style exterior rotation only)
  - cosr_labeled (CoSR + component-colored Void, symbolic-assisted)

Merges cleanly with the saved n = 24 records (`patterns_5bldg_32b_merged.json`)
and reports exact paired McNemar's p-value & 2000-resample bootstrap 95% CI.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CURATED_IFCS, OUTPUT_DIR
from src.cosr_agent import run_agent_episode
from src.ifc_loader import load_ifc_scene
from src.void_engine import compute_spatial_inversion

OFFICE_IFC = Path("/home/liudeli/Documents/Paper/BIMpatterns/data/ifc/corpus/IBPSA_WP22/Use Cases/LiNear building - Ifc2x3/Office Building Architectural.ifc")
SMILEY_IFC = Path("/home/liudeli/Documents/Paper/BIMpatterns/data/ifc/corpus/IBPSA_WP22/IFC_Files/MISC/AC-20-Smiley-West-10-Bldg.ifc")
MODES = ["view_only", "cosr_labeled"]


def _bootstrap_balacc_ci(recs: List[Dict], n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(recs)

    def _bal(smp):
        ys = [r for r in smp if r["gold"] == "YES"]
        ns = [r for r in smp if r["gold"] == "NO"]
        tpr = sum(1 for r in ys if r["pred"] == "YES") / len(ys) * 100.0 if ys else 0.0
        tnr = sum(1 for r in ns if r["pred"] == "NO") / len(ns) * 100.0 if ns else 0.0
        return 0.5 * (tpr + tnr)

    pt = _bal(recs)
    boots = [_bal([recs[i] for i in rng.integers(0, n, size=n)]) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def _exact_mcnemar(recs_a: List[Dict], recs_b: List[Dict]):
    ma = {r["task_id"]: bool(r["correct"]) for r in recs_a}
    mb = {r["task_id"]: bool(r["correct"]) for r in recs_b}
    common = sorted(set(ma) & set(mb))
    ao = sum(1 for k in common if ma[k] and not mb[k])
    bo = sum(1 for k in common if not ma[k] and mb[k])
    nd = ao + bo
    p = float(binomtest(min(ao, bo), nd, 0.5).pvalue) if nd > 0 else 1.0
    return len(common), ao, bo, p


def _build_f2_tasks(scenes: Dict) -> List[Dict]:
    voids = {
        ("duplex", True): compute_spatial_inversion(scenes["duplex"], pitch=0.24, sealed_portals=True, min_region_m3=6.0),
        ("duplex", False): compute_spatial_inversion(scenes["duplex"], pitch=0.24, sealed_portals=False, min_region_m3=6.0),
        ("institute", True): compute_spatial_inversion(scenes["institute"], pitch=0.32, sealed_portals=True, min_region_m3=6.0),
        ("institute", False): compute_spatial_inversion(scenes["institute"], pitch=0.32, sealed_portals=False, min_region_m3=6.0),
        ("office", True): compute_spatial_inversion(scenes["office"], pitch=0.36, sealed_portals=True, min_region_m3=6.0),
        ("office", False): compute_spatial_inversion(scenes["office"], pitch=0.36, sealed_portals=False, min_region_m3=6.0),
        ("smiley", True): compute_spatial_inversion(scenes["smiley"], pitch=0.38, sealed_portals=True, min_region_m3=6.0),
        ("smiley", False): compute_spatial_inversion(scenes["smiley"], pitch=0.38, sealed_portals=False, min_region_m3=6.0),
    }

    def _lbl(v, pt):
        return int(v.void_labels[v.slice_index("x", pt[0]), v.slice_index("y", pt[1]), v.slice_index("z", pt[2])])

    # 24 brand-new balanced F2 tasks (12 YES / 12 NO)
    specs = [
        # Duplex_A F2 (3 NO, 3 YES)
        ("dup2_s_no1", "duplex", True, (7.44, -8.98, 4.51), (1.44, -8.98, 4.51), "doors sealed closed"),
        ("dup2_s_no2", "duplex", True, (6.48, -14.50, 4.51), (6.48, -3.22, 4.51), "doors sealed closed"),
        ("dup2_o_no3", "duplex", False, (7.44, -8.98, 4.51), (1.44, -8.98, 4.51), "interior doors OPEN"),
        ("dup2_s_yes1", "duplex", True, (7.44, -8.98, 4.51), (6.72, -6.34, 4.03), "doors sealed closed"),
        ("dup2_s_yes2", "duplex", True, (1.44, -8.98, 4.51), (2.16, -6.34, 4.03), "doors sealed closed"),
        ("dup2_o_yes3", "duplex", False, (6.48, -14.50, 4.51), (6.48, -3.22, 4.51), "interior doors OPEN"),
        # Institute F2 (3 NO, 3 YES)
        ("inst2_s_no1", "institute", True, (15.00, 4.40, 4.38), (37.40, 4.40, 4.38), "doors sealed closed"),
        ("inst2_s_no2", "institute", True, (9.24, 6.32, 4.38), (32.92, 7.92, 4.38), "doors sealed closed"),
        ("inst2_s_no3", "institute", True, (3.16, 4.40, 4.38), (21.08, 4.40, 4.38), "doors sealed closed"),
        ("inst2_o_yes1", "institute", False, (15.00, 4.40, 4.38), (37.40, 4.40, 4.38), "interior doors OPEN"),
        ("inst2_o_yes2", "institute", False, (9.24, 6.32, 4.38), (32.92, 7.92, 4.38), "interior doors OPEN"),
        ("inst2_s_yes3", "institute", True, (30.04, 4.40, 4.38), (32.92, 2.48, 4.70), "doors sealed closed"),
        # Office F2 (3 NO, 3 YES)
        ("off2_s_no1", "office", True, (-7.62, -1.54, 5.00), (-8.34, 8.18, 5.00), "doors sealed closed"),
        ("off2_o_no2", "office", False, (8.94, -9.82, 5.00), (-11.22, -9.82, 5.00), "interior doors OPEN"),
        ("off2_s_no3", "office", True, (-6.90, -10.90, 5.00), (-2.94, 3.50, 5.00), "doors sealed closed"),
        ("off2_s_yes1", "office", True, (-7.62, -1.54, 5.00), (-4.38, -13.06, 4.28), "doors sealed closed"),
        ("off2_s_yes2", "office", True, (-8.34, 8.18, 5.00), (-13.38, 2.06, 4.28), "doors sealed closed"),
        ("off2_o_yes3", "office", False, (-6.90, -10.90, 5.00), (-2.94, 3.50, 5.00), "interior doors OPEN"),
        # Smiley-West F2 (3 NO, 3 YES)
        ("smi2_o_no1", "smiley", False, (40.23, 1.28, 3.78), (10.21, 1.28, 3.78), "interior doors OPEN"),
        ("smi2_o_no2", "smiley", False, (70.25, 1.28, 3.78), (17.43, 1.28, 3.78), "interior doors OPEN"),
        ("smi2_o_no3", "smiley", False, (47.45, 1.28, 3.78), (2.61, 1.28, 3.78), "interior doors OPEN"),
        ("smi2_s_yes1", "smiley", True, (40.23, 1.28, 3.78), (37.95, 0.52, 3.40), "doors sealed closed"),
        ("smi2_s_yes2", "smiley", True, (10.21, 1.28, 3.78), (7.93, 0.52, 3.40), "doors sealed closed"),
        ("smi2_s_yes3", "smiley", True, (70.25, 1.28, 3.78), (67.97, 0.52, 3.40), "doors sealed closed"),
    ]

    tasks = []
    yn = nn = 0
    for tid, bkey, sealed, pA, pB, mtxt in specs:
        v = voids[(bkey, sealed)]
        la, lb = _lbl(v, pA), _lbl(v, pB)
        assert la > 0 and lb > 0, f"{tid}: outside void la={la} lb={lb}"
        gold = "YES" if la == lb else "NO"
        yn += int(gold == "YES")
        nn += int(gold == "NO")
        q = (
            f"Point A is at (x={pA[0]:.2f}, y={pA[1]:.2f}, z={pA[2]:.2f} m) and "
            f"Point B is at (x={pB[0]:.2f}, y={pB[1]:.2f}, z={pB[2]:.2f} m) on an upper floor. "
            f"With {mtxt}, are A and B in the same connected interior free-space region "
            f"without crossing a solid wall{' or closed door' if sealed else ''}? Answer YES or NO."
        )
        print(f"  [{gold:3s}] {tid:12s} ({bkey:9s}) la={la}, lb={lb}")
        tasks.append({
            "id": tid,
            "building": bkey,
            "question": q,
            "gold": gold,
            "markers": [(pA[0], pA[1], pA[2], "A"), (pB[0], pB[1], pB[2], "B")],
        })
    print(f"Verified {len(tasks)} new F2 tasks: {yn} YES / {nn} NO")
    return tasks


def main():
    model = "qwen2.5vl:32b"
    base = json.loads((OUTPUT_DIR / "patterns_5bldg_32b_merged.json").read_text())
    base_sub = [r for r in base if r["mode"] in MODES]
    print(f"Loaded {len(base_sub)} existing view_only/cosr_labeled traces (n=24 tasks).")

    scenes = {
        "duplex": load_ifc_scene(CURATED_IFCS["duplex"], include_oracle_spaces=False),
        "institute": load_ifc_scene(CURATED_IFCS["institute"], include_oracle_spaces=False),
        "office": load_ifc_scene(OFFICE_IFC, include_oracle_spaces=False),
        "smiley": load_ifc_scene(SMILEY_IFC, include_oracle_spaces=False),
    }
    tasks = _build_f2_tasks(scenes)

    ext_json = OUTPUT_DIR / "n48_new_f2_traces_32b.json"
    new_recs: List[Dict] = []
    for mode in MODES:
        print(f"\n=== Mode: {mode} | 24 NEW F2 Tasks ({model}) ===", flush=True)
        for i, t in enumerate(tasks, 1):
            tr = run_agent_episode(
                model=model,
                scene=scenes[t["building"]],
                question=t["question"],
                gold=t["gold"],
                mode=mode,
                max_steps=3,
                markers=t["markers"],
                run_name=f"n48_{t['id']}",
            )
            tr["task_id"] = t["id"]
            tr["building"] = t["building"]
            new_recs.append(tr)
            if i % 6 == 0:
                ext_json.write_text(json.dumps(new_recs, indent=2, ensure_ascii=False))
                print(f"  [Checkpoint] saved {len(new_recs)} new traces.", flush=True)
        ext_json.write_text(json.dumps(new_recs, indent=2, ensure_ascii=False))

    merged = base_sub + new_recs
    merged_json = OUTPUT_DIR / "patterns_n48_view_vs_labeled_32b.json"
    merged_json.write_text(json.dumps(merged, indent=2, ensure_ascii=False))

    vo = [r for r in merged if r["mode"] == "view_only"]
    lb = [r for r in merged if r["mode"] == "cosr_labeled"]
    sv = _bootstrap_balacc_ci(vo)
    sl = _bootstrap_balacc_ci(lb)
    n_com, ao, bo, p = _exact_mcnemar(vo, lb)
    print(f"\n=== FINAL n = {n_com} HEAD-TO-HEAD RESULTS ({model}) ===")
    print(f"  view_only   : BalAcc = {sv[0]:.1f}% [{sv[1]:.1f}, {sv[2]:.1f}] | avg_t={np.mean([r['total_elapsed_s'] for r in vo]):.1f}s")
    print(f"  cosr_labeled: BalAcc = {sl[0]:.1f}% [{sl[1]:.1f}, {sl[2]:.1f}] | avg_t={np.mean([r['total_elapsed_s'] for r in lb]):.1f}s")
    print(f"  Exact McNemar: view_only_only={ao}, cosr_labeled_only={bo}, exact p = {p:.6f}")


if __name__ == "__main__":
    main()
