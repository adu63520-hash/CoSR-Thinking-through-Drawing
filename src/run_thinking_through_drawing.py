"""Thinking through Drawing: Experiment 2 (L1-L4 Compositional Hierarchy)
& Experiment 3 (Causal Step & Parameter Interventions).

All tasks are programmatically verified against real IFC voxel topology
(AC20-FZK-Haus, Duplex_A_20110907, AC20-Institute-Var-2) with ZERO IfcSpace usage.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CURATED_IFCS, OUTPUT_DIR, configure_matplotlib
from src.cosr_agent import _b64, _execute_tool, run_agent_episode
from src.ifc_loader import load_ifc_scene
from src.ollama_client import query_ollama_vlm
from src.void_engine import compute_spatial_inversion

OUT_DIR = OUTPUT_DIR / "ttd_experiments"
FIG_DIR = (
    Path(__file__).resolve().parent.parent
    / "submission_patterns"
    / "cell-press-latex-template"
    / "figures"
)

SYS_EVAL = (
    "You are an expert architectural spatial reasoner. "
    "Answer ONLY from the provided architectural drawing(s). "
    "Output ONLY 'YES' or 'NO' on the first line, followed by one concise sentence."
)


def _extract_yesno(text: str) -> str:
    t = text.strip().upper()
    m = re.match(r"^\**(YES|NO)\b", t)
    if m:
        return m.group(1)
    if "YES" in t[:25] and "NO" not in t[:25]:
        return "YES"
    if "NO" in t[:25] and "YES" not in t[:25]:
        return "NO"
    return "?"


def _bal(recs: List[Dict]) -> float:
    ys = [r for r in recs if r["gold"] == "YES"]
    ns = [r for r in recs if r["gold"] == "NO"]
    tpr = sum(1 for r in ys if r["pred"] == "YES") / len(ys) * 100.0 if ys else 0.0
    tnr = sum(1 for r in ns if r["pred"] == "NO") / len(ns) * 100.0 if ns else 0.0
    return 0.5 * (tpr + tnr)


def _lbl(v, pt) -> int:
    return int(v.void_labels[v.slice_index("x", pt[0]), v.slice_index("y", pt[1]), v.slice_index("z", pt[2])])


def run_exp2_and_exp3(model: str):
    configure_matplotlib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m_tag = model.replace(":", "_")

    scenes = {
        "fzk_haus": load_ifc_scene(CURATED_IFCS["fzk_haus"], include_oracle_spaces=False),
        "duplex": load_ifc_scene(CURATED_IFCS["duplex"], include_oracle_spaces=False),
        "institute": load_ifc_scene(CURATED_IFCS["institute"], include_oracle_spaces=False),
    }
    voids = {
        ("fzk_haus", True): compute_spatial_inversion(scenes["fzk_haus"], pitch=0.22, sealed_portals=True),
        ("fzk_haus", False): compute_spatial_inversion(scenes["fzk_haus"], pitch=0.22, sealed_portals=False),
        ("duplex", True): compute_spatial_inversion(scenes["duplex"], pitch=0.24, sealed_portals=True),
        ("duplex", False): compute_spatial_inversion(scenes["duplex"], pitch=0.24, sealed_portals=False),
        ("institute", True): compute_spatial_inversion(scenes["institute"], pitch=0.32, sealed_portals=True, min_region_m3=5.0),
        ("institute", False): compute_spatial_inversion(scenes["institute"], pitch=0.32, sealed_portals=False, min_region_m3=5.0),
    }

    # --- 16 Compositional Tasks across Levels 1–4 (4 per level: 2 YES / 2 NO) ---
    # Each task includes (opt_plan_z, opt_sec_axis, opt_sec_coord, shift_coord)
    tasks = [
        # Level 1: Single-floor wall/door separation
        ("L1_fzk_no", 1, "fzk_haus", True, (2.0, 8.0, 1.45), (9.8, 8.0, 1.45), 1.45, "y", 8.0, 2.0, "NO"),
        ("L1_fzk_yes", 1, "fzk_haus", True, (2.0, 2.2, 1.45), (9.8, 2.2, 1.45), 1.45, "y", 2.2, 8.0, "YES"),
        ("L1_dup_no", 1, "duplex", False, (2.2, -8.9, 1.60), (6.6, -8.9, 1.60), 1.60, "y", -8.9, -15.0, "NO"),
        ("L1_dup_yes", 1, "duplex", False, (1.5, -8.9, 1.60), (3.0, -8.9, 1.60), 1.60, "y", -8.9, -2.5, "YES"),
        # Level 2: Vertical slab / opening continuity
        ("L2_fzk_no", 2, "fzk_haus", True, (9.8, 5.2, 1.45), (9.8, 5.2, 4.20), 1.45, "x", 9.8, 2.0, "NO"),
        ("L2_fzk_yes", 2, "fzk_haus", True, (2.0, 5.2, 1.45), (2.0, 5.2, 4.20), 1.45, "x", 2.0, 9.8, "YES"),
        ("L2_dup_no", 2, "duplex", True, (7.44, -8.98, 4.51), (1.44, -8.98, 4.51), 4.51, "y", -8.98, -14.5, "NO"),
        ("L2_dup_yes", 2, "duplex", True, (7.44, -8.98, 4.51), (6.72, -6.34, 4.03), 4.51, "x", 7.0, 2.0, "YES"),
        # Level 3: Multi-storey stair reachability (F1 -> F2/F3!)
        ("L3_dup_cross_no", 3, "duplex", False, (2.2, -8.9, 1.60), (7.44, -8.98, 4.51), 1.60, "y", -8.9, -15.0, "NO"),
        ("L3_dup_same_yes", 3, "duplex", False, (1.5, -8.9, 1.60), (1.44, -8.98, 4.51), 1.60, "x", 1.5, 6.8, "YES"),
        ("L3_inst_open_yes", 3, "institute", False, (12.1, 4.4, 1.50), (15.0, 4.4, 4.38), 1.50, "y", 4.4, 12.0, "YES"),
        ("L3_inst_seal_no", 3, "institute", True, (12.1, 4.4, 1.50), (37.4, 4.4, 4.38), 1.50, "y", 4.4, 12.0, "NO"),
        # Level 4: Complex long-span cross-wing connectivity
        ("L4_inst_seal_no", 4, "institute", True, (12.1, 4.4, 1.50), (10.5, 11.4, 1.50), 1.50, "x", 11.3, 30.0, "NO"),
        ("L4_inst_open_yes", 4, "institute", False, (12.1, 4.4, 1.50), (37.4, 4.4, 4.38), 1.50, "y", 4.4, 13.0, "YES"),
        ("L4_dup_cross2_no", 4, "duplex", False, (6.6, -8.9, 1.60), (1.44, -8.98, 4.51), 1.60, "y", -8.9, -3.0, "NO"),
        ("L4_fzk_open_yes", 4, "fzk_haus", False, (9.8, 8.0, 1.45), (2.0, 5.2, 4.20), 1.45, "y", 6.0, 1.0, "YES"),
    ]

    # Verify EVERY task programmatically
    verified = []
    for tid, lvl, bkey, sealed, pA, pB, pz, sax, scoord, sshift, exp in tasks:
        vr = voids[(bkey, sealed)]
        la, lb = _lbl(vr, pA), _lbl(vr, pB)
        gold = "YES" if (la > 0 and la == lb) else "NO"
        assert la > 0 and lb > 0 and gold == exp, f"{tid}: la={la} lb={lb} gold={gold} exp={exp}"
        mtxt = "doors sealed closed" if sealed else "interior doors OPEN"
        q = (
            f"Point A is at (x={pA[0]:.2f}, y={pA[1]:.2f}, z={pA[2]:.2f} m) and "
            f"Point B is at (x={pB[0]:.2f}, y={pB[1]:.2f}, z={pB[2]:.2f} m). "
            f"With {mtxt}, can you move continuously from A to B inside the building "
            f"without crossing a solid wall, floor slab{' or closed door' if sealed else ''}? Answer YES or NO."
        )
        verified.append({
            "id": tid, "level": lvl, "building": bkey, "sealed": sealed,
            "pA": pA, "pB": pB, "pz": pz, "sax": sax, "scoord": scoord, "sshift": sshift,
            "gold": gold, "question": q, "markers": [(pA[0], pA[1], pA[2], "A"), (pB[0], pB[1], pB[2], "B")],
        })
    print(f"Verified {len(verified)} compositional L1-L4 tasks (8 YES / 8 NO).")

    # Pre-render exact intermediate images for controlled Exp 2 & Exp 3
    img_dir = OUT_DIR / "renders"
    img_dir.mkdir(parents=True, exist_ok=True)
    for t in verified:
        sc = scenes[t["building"]]
        vc = {True: voids[(t["building"], True)], False: voids[(t["building"], False)]}
        td = img_dir / t["id"]
        td.mkdir(parents=True, exist_ok=True)
        t["r0"] = str(_execute_tool({"action": "axon", "azim": -52, "elev": 28}, sc, vc, td, 0, markers=None)[0])
        t["r_plan"] = str(_execute_tool({"action": "void_plan", "z": t["pz"], "sealed": t["sealed"]}, sc, vc, td, 1, markers=t["markers"], uniform_void=False)[0])
        t["r_sec_opt"] = str(_execute_tool({"action": "void_section", "axis": t["sax"], "coord": t["scoord"], "sealed": t["sealed"]}, sc, vc, td, 2, markers=t["markers"], uniform_void=False)[0])
        t["r_sec_shift"] = str(_execute_tool({"action": "void_section", "axis": t["sax"], "coord": t["sshift"], "sealed": t["sealed"]}, sc, vc, td, 9, markers=t["markers"], uniform_void=False)[0])

    # === EXPERIMENT 2: Static Single vs Fixed-Mid vs Full Chain (R0->Plan->Section) ===
    print(f"\n=== EXP 2: Compositional Hierarchy L1-L4 ({model}) ===", flush=True)
    exp2_recs: List[Dict] = []
    for cond in ["static_exterior", "static_plan", "intact_chain"]:
        for t in verified:
            if cond == "static_exterior":
                imgs = [t["r0"]]
            elif cond == "static_plan":
                imgs = [t["r_plan"]]
            else:
                imgs = [t["r0"], t["r_plan"], t["r_sec_opt"]]
            res = query_ollama_vlm(model, t["question"], imgs, system=SYS_EVAL, temperature=0.0, num_predict=48)
            pred = _extract_yesno(res["content"])
            exp2_recs.append({
                "model": model, "condition": cond, "task_id": t["id"],
                "level": t["level"], "gold": t["gold"], "pred": pred,
                "correct": pred == t["gold"], "elapsed_s": res["elapsed_s"],
            })
        by_lvl = {lvl: _bal([r for r in exp2_recs if r["condition"] == cond and r["level"] == lvl]) for lvl in [1, 2, 3, 4]}
        overall = _bal([r for r in exp2_recs if r["condition"] == cond])
        print(f"  {cond:16s}: Overall={overall:5.1f}% | L1={by_lvl[1]:4.0f}% L2={by_lvl[2]:4.0f}% L3={by_lvl[3]:4.0f}% L4={by_lvl[4]:4.0f}%", flush=True)

    # === EXPERIMENT 3: Causal Step & Parameter Interventions ===
    print(f"\n=== EXP 3: Causal Step & Parameter Interventions ({model}) ===", flush=True)
    exp3_recs: List[Dict] = []
    iv_map = {
        "intact": lambda t: [t["r0"], t["r_plan"], t["r_sec_opt"]],
        "step_deletion": lambda t: [t["r0"], t["r_sec_opt"]],       # delete R1 (Plan)
        "param_shift": lambda t: [t["r0"], t["r_plan"], t["r_sec_shift"]],  # shift cut coord away!
        "truncated": lambda t: [t["r0"], t["r_plan"]],              # stop before R2 (Section)
        "permuted": lambda t: [t["r_sec_opt"], t["r_plan"], t["r0"]],  # reversed order
    }
    for iv_name, img_fn in iv_map.items():
        for t in verified:
            if iv_name == "intact":
                # Reuse intact_chain from exp2 to avoid duplicate work!
                prev = [r for r in exp2_recs if r["condition"] == "intact_chain" and r["task_id"] == t["id"]][0]
                exp3_recs.append({**prev, "intervention": "intact"})
                continue
            res = query_ollama_vlm(model, t["question"], img_fn(t), system=SYS_EVAL, temperature=0.0, num_predict=48)
            pred = _extract_yesno(res["content"])
            exp3_recs.append({
                "model": model, "intervention": iv_name, "task_id": t["id"],
                "level": t["level"], "gold": t["gold"], "pred": pred,
                "correct": pred == t["gold"], "elapsed_s": res["elapsed_s"],
            })
        bval = _bal([r for r in exp3_recs if r["intervention"] == iv_name])
        intact_map = {r["task_id"]: r["pred"] for r in exp3_recs if r["intervention"] == "intact"}
        flips = sum(1 for r in exp3_recs if r["intervention"] == iv_name and r["pred"] != intact_map[r["task_id"]])
        print(f"  {iv_name:14s}: BalAcc={bval:5.1f}% | flips vs intact={flips}/{len(verified)}", flush=True)

    out_json = OUT_DIR / f"ttd_exp23_{m_tag}.json"
    out_json.write_text(json.dumps({"model": model, "exp2": exp2_recs, "exp3": exp3_recs}, indent=2, ensure_ascii=False))
    print(f"\nSaved Exp 2 & Exp 3 results -> {out_json}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["qwen2.5vl:32b"])
    args = p.parse_args()
    for m in args.models:
        run_exp2_and_exp3(m)


if __name__ == "__main__":
    main()
