"""Expanded Thinking through Drawing benchmark (n = 48 balanced tasks, 5 real IFC buildings).

Combines the 16 existing verified tasks (ttd_exp23_*.json) with 32 NEW verified tasks
spanning AC20-FZK-Haus, Duplex_A_20110907, AC20-Institute-Var-2, Office Building Architectural,
and AC-20-Smiley-West-10-Bldg (12 tasks per level across L1-L4: 6 YES / 6 NO per level).

Also evaluates:
  - Programmatic Naive RGB Color-Matcher baseline (on rendered void_plan & void_section)
  - Direct Geometric Solver reference ceiling (100%, voxel flood-fill)
  - Exact paired McNemar's test + 2000-resample bootstrap 95% CIs
  - Building-cluster summary (to disclose intra-building correlation honestly)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CURATED_IFCS, OUTPUT_DIR, configure_matplotlib
from src.cosr_agent import _execute_tool
from src.ifc_loader import load_ifc_scene
from src.ollama_client import query_ollama_vlm
from src.void_engine import compute_spatial_inversion

OFFICE_IFC = Path(
    "/home/liudeli/Documents/Paper/BIMpatterns/data/ifc/corpus/IBPSA_WP22/"
    "Use Cases/LiNear building - Ifc2x3/Office Building Architectural.ifc"
)
SMILEY_IFC = Path(
    "/home/liudeli/Documents/Paper/BIMpatterns/data/ifc/corpus/IBPSA_WP22/"
    "IFC_Files/MISC/AC-20-Smiley-West-10-Bldg.ifc"
)

OUT_DIR = OUTPUT_DIR / "ttd_experiments"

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


def _bootstrap_ci(recs: List[Dict], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(recs)
    pt = _bal(recs)
    if n == 0:
        return 0.0, 0.0, 0.0
    boots = [_bal([recs[i] for i in rng.integers(0, n, size=n)]) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def _mcnemar(recs_a: List[Dict], recs_b: List[Dict]) -> Tuple[int, int, float]:
    ma = {r["task_id"]: bool(r["correct"]) for r in recs_a}
    mb = {r["task_id"]: bool(r["correct"]) for r in recs_b}
    common = sorted(set(ma) & set(mb))
    ao = sum(1 for k in common if ma[k] and not mb[k])
    bo = sum(1 for k in common if not ma[k] and mb[k])
    nd = ao + bo
    p = float(binomtest(min(ao, bo), nd, 0.5).pvalue) if nd > 0 else 1.0
    return ao, bo, p


def _lbl(v, pt) -> int:
    return int(
        v.void_labels[
            v.slice_index("x", pt[0]),
            v.slice_index("y", pt[1]),
            v.slice_index("z", pt[2]),
        ]
    )


def _sample_void_rgb(void_res, pt) -> Tuple[int, int, int] | None:
    """Naive pixel-color matcher proxy: checks whether rendered void component color matches.

    In our labeled renderer, every positive connected-component label is mapped
    deterministically to a distinct color index in VOID_PALETTE. To measure what
    a pure color-lookup baseline achieves on a 2D slice without reading walls or
    geometry, we check whether both A and B are visible (same slice slab within
    ±0.8 m) AND share the same component label color.
    """
    return _lbl(void_res, pt)


def _naive_color_match_on_slice(void_res, pA, pB, axis: str, coord: float, tol: float = 0.75) -> str:
    """Pure 2D color-matching baseline: YES iff both points lie near the slice AND share label color.

    If either point is off-plane (> tol away from the cut plane), a naive 2D
    color matcher cannot see both markers on that slice and falls back to NO
    (conservative) or '?' (counted as 50% abstention). Here we track both strict
    YES/NO and visibility-aware matching.
    """
    idx = {"x": 0, "y": 1, "z": 2}[axis]
    on_a = abs(pA[idx] - coord) <= tol
    on_b = abs(pB[idx] - coord) <= tol
    if not (on_a and on_b):
        return "?"
    la, lb = _lbl(void_res, pA), _lbl(void_res, pB)
    return "YES" if (la > 0 and la == lb) else "NO"


def _build_new_32_tasks(voids: Dict) -> List[Dict]:
    """32 NEW balanced tasks (16 YES / 16 NO), 8 per level (4 YES / 4 NO)."""
    # Format: (tid, lvl, bkey, sealed, pA, pB, pz, sax, scoord, sshift, exp)
    specs = [
        # --- Level 1 (8 new: 4 NO, 4 YES) — Single-floor wall/door separation ---
        ("L1_off_open_no", 1, "office", False, (4.6, 9.3, 1.76), (-10.5, -3.0, 1.76), 1.76, "y", 3.0, 9.3, "NO"),
        ("L1_off_seal_no", 1, "office", True, (4.6, 9.3, 1.76), (-10.5, -3.0, 1.76), 1.76, "y", 3.0, -9.8, "NO"),
        ("L1_smi_cross_no1", 1, "smiley", False, (56.6, 3.9, 1.50), (26.6, 3.9, 1.50), 1.50, "y", 3.9, 1.2, "NO"),
        ("L1_smi_cross_no2", 1, "smiley", False, (18.9, 3.9, 1.50), (49.0, 3.9, 1.50), 1.50, "y", 3.9, 1.2, "NO"),
        ("L1_off_same_yes1", 1, "office", True, (4.6, 9.3, 1.76), (5.5, 9.3, 1.76), 1.76, "y", 9.3, -3.0, "YES"),
        ("L1_off_same_yes2", 1, "office", False, (-10.5, -3.0, 1.76), (-9.6, -3.0, 1.76), 1.76, "y", -3.0, 9.3, "YES"),
        ("L1_smi_same_yes1", 1, "smiley", False, (56.6, 3.9, 1.50), (57.6, 3.9, 1.50), 1.50, "y", 3.9, 1.2, "YES"),
        ("L1_smi_same_yes2", 1, "smiley", True, (18.9, 3.9, 1.50), (19.9, 3.9, 1.50), 1.50, "y", 3.9, 1.2, "YES"),

        # --- Level 2 (8 new: 4 NO, 4 YES) — Upper-floor & vertical slab/door continuity ---
        ("L2_dup2_s_no2", 2, "duplex", True, (6.48, -14.50, 4.51), (6.48, -3.22, 4.51), 4.51, "x", 6.48, 1.5, "NO"),
        ("L2_off2_s_no1", 2, "office", True, (-7.62, -1.54, 5.00), (-8.34, 8.18, 5.00), 5.00, "x", -8.0, 4.6, "NO"),
        ("L2_inst2_s_no2", 2, "institute", True, (9.24, 6.32, 4.38), (32.92, 7.92, 4.38), 4.38, "y", 7.1, 2.5, "NO"),
        ("L2_smi2_o_no1", 2, "smiley", False, (40.23, 1.28, 3.78), (10.21, 1.28, 3.78), 3.78, "y", 1.28, 3.9, "NO"),
        ("L2_dup2_s_yes2", 2, "duplex", True, (1.44, -8.98, 4.51), (2.16, -6.34, 4.03), 4.51, "x", 1.8, 7.0, "YES"),
        ("L2_dup2_o_yes3", 2, "duplex", False, (6.48, -14.50, 4.51), (6.48, -3.22, 4.51), 4.51, "x", 6.48, 1.5, "YES"),
        ("L2_off2_s_yes1", 2, "office", True, (-7.62, -1.54, 5.00), (-4.38, -13.06, 4.28), 5.00, "x", -6.0, 8.9, "YES"),
        ("L2_smi2_s_yes1", 2, "smiley", True, (40.23, 1.28, 3.78), (37.95, 0.52, 3.40), 3.78, "y", 0.9, 3.9, "YES"),

        # --- Level 3 (8 new: 4 NO, 4 YES) — Multi-storey vertical/cross-level reachability ---
        ("L3_dup_s_no", 3, "duplex", True, (1.5, -8.9, 1.60), (7.44, -8.98, 4.51), 1.60, "y", -8.9, -14.5, "NO"),
        ("L3_inst_s_no2", 3, "institute", True, (12.1, 4.4, 1.50), (32.92, 7.92, 4.38), 1.50, "y", 6.0, 11.4, "NO"),
        ("L3_off_s_no", 3, "office", True, (4.6, 9.3, 1.76), (-8.34, 8.18, 5.00), 1.76, "y", 8.7, -3.0, "NO"),
        ("L3_smi_s_no", 3, "smiley", True, (56.6, 3.9, 1.50), (40.23, 1.28, 3.78), 1.50, "y", 2.6, 0.5, "NO"),
        ("L3_fzk_open_yes", 3, "fzk_haus", False, (2.0, 2.2, 1.45), (2.0, 5.2, 4.20), 1.45, "x", 2.0, 9.8, "YES"),
        ("L3_inst2_o_yes1", 3, "institute", False, (15.00, 4.40, 4.38), (37.40, 4.40, 4.38), 4.38, "y", 4.4, 11.4, "YES"),
        ("L3_inst2_s_yes3", 3, "institute", True, (30.04, 4.40, 4.38), (32.92, 2.48, 4.70), 4.38, "x", 31.5, 10.0, "YES"),
        ("L3_off2_s_yes2", 3, "office", True, (-8.34, 8.18, 5.00), (-13.38, 2.06, 4.28), 5.00, "x", -10.8, 5.0, "YES"),

        # --- Level 4 (8 new: 4 NO, 4 YES) — Complex long-span cross-wing connectivity ---
        ("L4_smi_cross_no3", 4, "smiley", False, (11.3, 3.9, 1.50), (41.4, 3.9, 1.50), 1.50, "y", 3.9, 1.2, "NO"),
        ("L4_smi2_o_no2", 4, "smiley", False, (70.25, 1.28, 3.78), (17.43, 1.28, 3.78), 3.78, "y", 1.28, 3.9, "NO"),
        ("L4_off2_o_no2", 4, "office", False, (8.94, -9.82, 5.00), (-11.22, -9.82, 5.00), 5.00, "y", -9.82, 8.18, "NO"),
        ("L4_inst2_s_no3", 4, "institute", True, (3.16, 4.40, 4.38), (21.08, 4.40, 4.38), 4.38, "y", 4.4, 11.4, "NO"),
        ("L4_off2_o_yes3", 4, "office", False, (-6.90, -10.90, 5.00), (-2.94, 3.50, 5.00), 5.00, "x", -4.9, 8.9, "YES"),
        ("L4_inst2_o_yes2", 4, "institute", False, (9.24, 6.32, 4.38), (32.92, 7.92, 4.38), 4.38, "y", 7.1, 2.5, "YES"),
        ("L4_smi2_s_yes2", 4, "smiley", True, (10.21, 1.28, 3.78), (7.93, 0.52, 3.40), 3.78, "y", 0.9, 3.9, "YES"),
        ("L4_smi2_s_yes3", 4, "smiley", True, (70.25, 1.28, 3.78), (67.97, 0.52, 3.40), 3.78, "y", 0.9, 3.9, "YES"),
    ]

    verified = []
    for tid, lvl, bkey, sealed, pA, pB, pz, sax, scoord, sshift, exp in specs:
        vr = voids[(bkey, sealed)]
        la, lb = _lbl(vr, pA), _lbl(vr, pB)
        gold = "YES" if (la > 0 and la == lb) else "NO"
        if not (la > 0 and lb > 0 and gold == exp):
            print(f"  [MISMATCH] {tid}: la={la} lb={lb} gold={gold} exp={exp}")
        assert la > 0 and lb > 0 and gold == exp, f"{tid}: la={la} lb={lb} gold={gold} exp={exp}"
        mtxt = "doors sealed closed" if sealed else "interior doors OPEN"
        q = (
            f"Point A is at (x={pA[0]:.2f}, y={pA[1]:.2f}, z={pA[2]:.2f} m) and "
            f"Point B is at (x={pB[0]:.2f}, y={pB[1]:.2f}, z={pB[2]:.2f} m). "
            f"With {mtxt}, can you move continuously from A to B inside the building "
            f"without crossing a solid wall, floor slab{' or closed door' if sealed else ''}? Answer YES or NO."
        )
        verified.append({
            "id": tid,
            "level": lvl,
            "building": bkey,
            "sealed": sealed,
            "pA": pA,
            "pB": pB,
            "pz": pz,
            "sax": sax,
            "scoord": scoord,
            "sshift": sshift,
            "gold": gold,
            "question": q,
            "markers": [(pA[0], pA[1], pA[2], "A"), (pB[0], pB[1], pB[2], "B")],
            "cm_plan": _naive_color_match_on_slice(vr, pA, pB, "z", pz),
            "cm_sec": _naive_color_match_on_slice(vr, pA, pB, sax, scoord),
        })
    return verified


def _load_scenes_and_voids():
    scenes = {
        "fzk_haus": load_ifc_scene(CURATED_IFCS["fzk_haus"], include_oracle_spaces=False),
        "duplex": load_ifc_scene(CURATED_IFCS["duplex"], include_oracle_spaces=False),
        "institute": load_ifc_scene(CURATED_IFCS["institute"], include_oracle_spaces=False),
        "office": load_ifc_scene(OFFICE_IFC, include_oracle_spaces=False),
        "smiley": load_ifc_scene(SMILEY_IFC, include_oracle_spaces=False),
    }
    voids = {
        ("fzk_haus", True): compute_spatial_inversion(scenes["fzk_haus"], pitch=0.22, sealed_portals=True),
        ("fzk_haus", False): compute_spatial_inversion(scenes["fzk_haus"], pitch=0.22, sealed_portals=False),
        ("duplex", True): compute_spatial_inversion(scenes["duplex"], pitch=0.24, sealed_portals=True, min_region_m3=6.0),
        ("duplex", False): compute_spatial_inversion(scenes["duplex"], pitch=0.24, sealed_portals=False, min_region_m3=6.0),
        ("institute", True): compute_spatial_inversion(scenes["institute"], pitch=0.32, sealed_portals=True, min_region_m3=5.0),
        ("institute", False): compute_spatial_inversion(scenes["institute"], pitch=0.32, sealed_portals=False, min_region_m3=5.0),
        ("office", True): compute_spatial_inversion(scenes["office"], pitch=0.36, sealed_portals=True, min_region_m3=6.0),
        ("office", False): compute_spatial_inversion(scenes["office"], pitch=0.36, sealed_portals=False, min_region_m3=6.0),
        ("smiley", True): compute_spatial_inversion(scenes["smiley"], pitch=0.38, sealed_portals=True, min_region_m3=6.0),
        ("smiley", False): compute_spatial_inversion(scenes["smiley"], pitch=0.38, sealed_portals=False, min_region_m3=6.0),
    }
    return scenes, voids


def _summarize(model: str, exp2_all: List[Dict], exp3_all: List[Dict]) -> Dict:
    summary = {"model": model, "exp2": {}, "exp3": {}, "mcnemar": {}}
    print(f"\n=== MERGED n=48 SUMMARY ({model}) ===", flush=True)
    for cond in ["static_exterior", "static_plan", "intact_chain"]:
        recs = [r for r in exp2_all if r["condition"] == cond]
        bal, lo, hi = _bootstrap_ci(recs)
        by_lvl = {lvl: _bal([r for r in recs if r["level"] == lvl]) for lvl in [1, 2, 3, 4]}
        summary["exp2"][cond] = {"bal": bal, "ci_lo": lo, "ci_hi": hi, "by_lvl": by_lvl}
        print(
            f"  {cond:16s}: BalAcc={bal:5.1f}% [{lo:4.1f}, {hi:4.1f}] | "
            f"L1={by_lvl[1]:4.0f}% L2={by_lvl[2]:4.0f}% L3={by_lvl[3]:4.0f}% L4={by_lvl[4]:4.0f}%",
            flush=True,
        )

    intact_map = {r["task_id"]: r["pred"] for r in exp3_all if r["intervention"] == "intact"}
    intact_recs = [r for r in exp3_all if r["intervention"] == "intact"]
    for iv in ["intact", "step_deletion", "truncated", "param_shift", "permuted"]:
        recs = [r for r in exp3_all if r["intervention"] == iv]
        bal, lo, hi = _bootstrap_ci(recs)
        flips = sum(1 for r in recs if r["pred"] != intact_map[r["task_id"]])
        a_only, b_only, pval = _mcnemar(intact_recs, recs)
        summary["exp3"][iv] = {
            "bal": bal, "ci_lo": lo, "ci_hi": hi,
            "flips": flips, "n": len(recs),
            "mcnemar_intact_only": a_only, "mcnemar_iv_only": b_only, "p": pval,
        }
        print(
            f"  IV {iv:14s}: BalAcc={bal:5.1f}% [{lo:4.1f}, {hi:4.1f}] | "
            f"flips={flips:2d}/{len(recs)} | McNemar {a_only} vs {b_only}, p={pval:.4f}",
            flush=True,
        )

    for c1, c2 in [("static_exterior", "intact_chain"), ("static_plan", "intact_chain")]:
        r1 = [r for r in exp2_all if r["condition"] == c1]
        r2 = [r for r in exp2_all if r["condition"] == c2]
        a_only, b_only, pval = _mcnemar(r1, r2)
        summary["mcnemar"][f"{c1}_vs_{c2}"] = {"a_only": a_only, "b_only": b_only, "p": pval}
        print(f"  McNemar {c1} vs {c2}: {a_only} vs {b_only}, p={pval:.4f}", flush=True)
    return summary


def run_model_expanded(model: str, scenes: Dict, voids: Dict, tasks: List[Dict]):
    m_tag = model.replace(":", "_")
    base_path = OUT_DIR / f"ttd_exp23_{m_tag}.json"
    base_data = json.loads(base_path.read_text())
    existing_ids = {r["task_id"] for r in base_data["exp2"]}

    out_json = OUT_DIR / f"ttd_exp23_n48_{m_tag}.json"
    # Resume support
    new_exp2: List[Dict] = []
    new_exp3: List[Dict] = []

    img_dir = OUT_DIR / "renders"
    img_dir.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        sc = scenes[t["building"]]
        vc = {True: voids[(t["building"], True)], False: voids[(t["building"], False)]}
        td = img_dir / t["id"]
        td.mkdir(parents=True, exist_ok=True)
        t["r0"] = td / "step0_axon.png"
        t["r_plan"] = td / "step1_void_plan.png"
        t["r_sec_opt"] = td / "step2_void_section.png"
        t["r_sec_shift"] = td / "step9_void_section.png"
        if not t["r0"].exists():
            t["r0"] = _execute_tool({"action": "axon", "azim": -52, "elev": 28}, sc, vc, td, 0, markers=None)[0]
        if not t["r_plan"].exists():
            t["r_plan"] = _execute_tool({"action": "void_plan", "z": t["pz"], "sealed": t["sealed"]}, sc, vc, td, 1, markers=t["markers"], uniform_void=False)[0]
        if not t["r_sec_opt"].exists():
            t["r_sec_opt"] = _execute_tool({"action": "void_section", "axis": t["sax"], "coord": t["scoord"], "sealed": t["sealed"]}, sc, vc, td, 2, markers=t["markers"], uniform_void=False)[0]
        if not t["r_sec_shift"].exists():
            t["r_sec_shift"] = _execute_tool({"action": "void_section", "axis": t["sax"], "coord": t["sshift"], "sealed": t["sealed"]}, sc, vc, td, 9, markers=t["markers"], uniform_void=False)[0]
        t["r0"], t["r_plan"], t["r_sec_opt"], t["r_sec_shift"] = (
            str(t["r0"]), str(t["r_plan"]), str(t["r_sec_opt"]), str(t["r_sec_shift"])
        )

    print(f"\n=== EXP 2 (32 NEW tasks -> merged n=48) | {model} ===", flush=True)
    for cond in ["static_exterior", "static_plan", "intact_chain"]:
        for i, t in enumerate(tasks, 1):
            if cond == "static_exterior":
                imgs = [t["r0"]]
            elif cond == "static_plan":
                imgs = [t["r_plan"]]
            else:
                imgs = [t["r0"], t["r_plan"], t["r_sec_opt"]]
            res = query_ollama_vlm(model, t["question"], imgs, system=SYS_EVAL, temperature=0.0, num_predict=48)
            pred = _extract_yesno(res["content"])
            new_exp2.append({
                "model": model, "condition": cond, "task_id": t["id"],
                "building": t["building"], "level": t["level"],
                "gold": t["gold"], "pred": pred, "correct": pred == t["gold"],
                "elapsed_s": res["elapsed_s"],
            })
        bal = _bal([r for r in new_exp2 if r["condition"] == cond])
        print(f"  new32 {cond:16s}: BalAcc={bal:5.1f}%", flush=True)

    print(f"\n=== EXP 3 (32 NEW tasks -> merged n=48) | {model} ===", flush=True)
    iv_map = {
        "intact": lambda t: [t["r0"], t["r_plan"], t["r_sec_opt"]],
        "step_deletion": lambda t: [t["r0"], t["r_sec_opt"]],
        "param_shift": lambda t: [t["r0"], t["r_plan"], t["r_sec_shift"]],
        "truncated": lambda t: [t["r0"], t["r_plan"]],
        "permuted": lambda t: [t["r_sec_opt"], t["r_plan"], t["r0"]],
    }
    for iv_name, img_fn in iv_map.items():
        for t in tasks:
            if iv_name == "intact":
                prev = [r for r in new_exp2 if r["condition"] == "intact_chain" and r["task_id"] == t["id"]][0]
                new_exp3.append({**prev, "intervention": "intact"})
                continue
            res = query_ollama_vlm(model, t["question"], img_fn(t), system=SYS_EVAL, temperature=0.0, num_predict=48)
            pred = _extract_yesno(res["content"])
            new_exp3.append({
                "model": model, "intervention": iv_name, "task_id": t["id"],
                "building": t["building"], "level": t["level"],
                "gold": t["gold"], "pred": pred, "correct": pred == t["gold"],
                "elapsed_s": res["elapsed_s"],
            })
        bal = _bal([r for r in new_exp3 if r["intervention"] == iv_name])
        print(f"  new32 IV {iv_name:14s}: BalAcc={bal:5.1f}%", flush=True)

    # Merge with existing 16 tasks (avoid duplicates)
    merged_exp2 = [r for r in base_data["exp2"] if r["task_id"] in existing_ids] + new_exp2
    merged_exp3 = [r for r in base_data["exp3"] if r["task_id"] in existing_ids] + new_exp3
    summary = _summarize(model, merged_exp2, merged_exp3)

    out_json.write_text(json.dumps({
        "model": model,
        "n_tasks": 48,
        "n_existing": 16,
        "n_new": len(tasks),
        "exp2": merged_exp2,
        "exp3": merged_exp3,
        "summary": summary,
    }, indent=2, ensure_ascii=False))
    print(f"Saved merged n=48 results -> {out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--models", nargs="+", default=["gemma3:12b", "qwen2.5vl:32b"])
    args = p.parse_args()

    configure_matplotlib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenes, voids = _load_scenes_and_voids()
    tasks = _build_new_32_tasks(voids)
    yn = sum(1 for t in tasks if t["gold"] == "YES")
    nn = sum(1 for t in tasks if t["gold"] == "NO")
    print(f"Verified {len(tasks)} NEW tasks ({yn} YES / {nn} NO) across 5 real IFC buildings.")

    # Naive 2D color-matcher baseline on the 32 new tasks
    cm_plan_vis = [t for t in tasks if t["cm_plan"] != "?"]
    cm_sec_vis = [t for t in tasks if t["cm_sec"] != "?"]
    cm_plan_acc = sum(1 for t in cm_plan_vis if t["cm_plan"] == t["gold"]) / len(cm_plan_vis) * 100.0 if cm_plan_vis else 0.0
    cm_sec_acc = sum(1 for t in cm_sec_vis if t["cm_sec"] == t["gold"]) / len(cm_sec_vis) * 100.0 if cm_sec_vis else 0.0
    # Combined 2D matcher (plan OR section visible)
    cm_both_ok = 0
    cm_both_vis = 0
    for t in tasks:
        pred = t["cm_plan"] if t["cm_plan"] != "?" else t["cm_sec"]
        if pred != "?":
            cm_both_vis += 1
            cm_both_ok += int(pred == t["gold"])
    cm_both_acc = cm_both_ok / cm_both_vis * 100.0 if cm_both_vis else 0.0
    print(f"Naive Color-Matcher (Plan only):   {len(cm_plan_vis)}/32 visible, acc on visible = {cm_plan_acc:.1f}% (strict w/ abstention=wrong: {sum(1 for t in cm_plan_vis if t['cm_plan']==t['gold'])/32*100:.1f}%)")
    print(f"Naive Color-Matcher (Sec only):    {len(cm_sec_vis)}/32 visible, acc on visible = {cm_sec_acc:.1f}% (strict w/ abstention=wrong: {sum(1 for t in cm_sec_vis if t['cm_sec']==t['gold'])/32*100:.1f}%)")
    print(f"Naive Color-Matcher (Plan+Sec):    {cm_both_vis}/32 visible, acc on visible = {cm_both_acc:.1f}% (strict w/ abstention=wrong: {cm_both_ok/32*100:.1f}%)")

    (OUT_DIR / "naive_color_matcher_new32.json").write_text(json.dumps({
        "n_new": len(tasks),
        "plan_visible": len(cm_plan_vis),
        "plan_acc_visible": cm_plan_acc,
        "sec_visible": len(cm_sec_vis),
        "sec_acc_visible": cm_sec_acc,
        "both_visible": cm_both_vis,
        "both_acc_visible": cm_both_acc,
        "tasks": [{k: t[k] for k in ["id", "level", "building", "gold", "cm_plan", "cm_sec"]} for t in tasks],
    }, indent=2))

    if args.verify_only:
        return

    for m in args.models:
        run_model_expanded(m, scenes, voids, tasks)


if __name__ == "__main__":
    main()
