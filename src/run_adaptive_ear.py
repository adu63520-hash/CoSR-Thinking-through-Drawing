"""Adaptive Architectural CoT vs. Fixed Representation Chain (EAR Experiment).

Directly answers the core scientific question:
    Does the preceding spatial representation (R1 Plan) guide the generation
    of the next representation (R2 Section)?

Four controlled Step-2 section placement strategies across n = 24 multi-floor
tasks (L2 + L3: 12 vertical slab + 12 multi-floor stair tasks, 12 YES / 12 NO)
from all 5 real IFC buildings (AC20-FZK-Haus, Duplex_A, Institute, Office, Smiley-West):
  1. random   — uniform random cut plane inside the building bounding box
  2. fixed    — fixed building geometric center plane
  3. adaptive — VLM observes R1 (Plan) and autonomously outputs JSON {axis, coord}
  4. oracle   — optimal ground-truth cut plane passing directly through target A/B

Measures BOTH:
  - Evidence Acquisition Rate (EAR): fraction of R2 sections cutting within
    tolerance of the target point(s) A and/or B (strict geometric check).
  - Evidence Interpretation Accuracy (BalAcc): YES/NO accuracy given (R1, R2).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import OUTPUT_DIR, configure_matplotlib
from src.cosr_agent import _execute_tool, _extract_json


def _to_float(val, default: float = 0.0) -> float:
    if isinstance(val, (list, tuple)) and val:
        return _to_float(val[0], default)
    try:
        return float(val)
    except (TypeError, ValueError):
        return default
from src.ollama_client import query_ollama_vlm
from src.run_ttd_expanded import (
    _bal,
    _bootstrap_ci,
    _build_new_32_tasks,
    _extract_yesno,
    _load_scenes_and_voids,
    _mcnemar,
)

OUT_DIR = OUTPUT_DIR / "adaptive_ear"

SYS_CHOOSE_CUT = (
    "You are an expert architect performing a two-step spatial reasoning chain. "
    "Look at the provided horizontal floor plan (R1) with metric X/Y axes and point markers A and B. "
    "Your job is to decide WHERE to cut ONE vertical cross-section (R2) to inspect the vertical "
    "slab, wall, or stair path between A and B. "
    "Return ONLY valid JSON with no extra text: "
    '{"thought": "one short sentence", "axis": "x" or "y", "coord": <number in meters>}.'
)

SYS_ANSWER = (
    "You are an expert architectural spatial reasoner. "
    "Answer ONLY from the provided floor plan (R1) and vertical section (R2). "
    "Output ONLY 'YES' or 'NO' on the first line, followed by one concise sentence."
)


def _get_original_16_tasks(voids: Dict) -> List[Dict]:
    """Reuse exact verified L1–L4 specs from run_thinking_through_drawing.py."""
    specs = [
        ("L1_fzk_no", 1, "fzk_haus", True, (2.0, 8.0, 1.45), (9.8, 8.0, 1.45), 1.45, "y", 8.0, 2.0, "NO"),
        ("L1_fzk_yes", 1, "fzk_haus", True, (2.0, 2.2, 1.45), (9.8, 2.2, 1.45), 1.45, "y", 2.2, 8.0, "YES"),
        ("L1_dup_no", 1, "duplex", False, (2.2, -8.9, 1.60), (6.6, -8.9, 1.60), 1.60, "y", -8.9, -15.0, "NO"),
        ("L1_dup_yes", 1, "duplex", False, (1.5, -8.9, 1.60), (3.0, -8.9, 1.60), 1.60, "y", -8.9, -2.5, "YES"),
        ("L2_fzk_no", 2, "fzk_haus", True, (9.8, 5.2, 1.45), (9.8, 5.2, 4.20), 1.45, "x", 9.8, 2.0, "NO"),
        ("L2_fzk_yes", 2, "fzk_haus", True, (2.0, 5.2, 1.45), (2.0, 5.2, 4.20), 1.45, "x", 2.0, 9.8, "YES"),
        ("L2_dup_no", 2, "duplex", True, (7.44, -8.98, 4.51), (1.44, -8.98, 4.51), 4.51, "y", -8.98, -14.5, "NO"),
        ("L2_dup_yes", 2, "duplex", True, (7.44, -8.98, 4.51), (6.72, -6.34, 4.03), 4.51, "x", 7.0, 2.0, "YES"),
        ("L3_dup_cross_no", 3, "duplex", False, (2.2, -8.9, 1.60), (7.44, -8.98, 4.51), 1.60, "y", -8.9, -15.0, "NO"),
        ("L3_dup_same_yes", 3, "duplex", False, (1.5, -8.9, 1.60), (1.44, -8.98, 4.51), 1.60, "x", 1.5, 6.8, "YES"),
        ("L3_inst_open_yes", 3, "institute", False, (12.1, 4.4, 1.50), (15.0, 4.4, 4.38), 1.50, "y", 4.4, 12.0, "YES"),
        ("L3_inst_seal_no", 3, "institute", True, (12.1, 4.4, 1.50), (37.4, 4.4, 4.38), 1.50, "y", 4.4, 12.0, "NO"),
        ("L4_inst_seal_no", 4, "institute", True, (12.1, 4.4, 1.50), (10.5, 11.4, 1.50), 1.50, "x", 11.3, 30.0, "NO"),
        ("L4_inst_open_yes", 4, "institute", False, (12.1, 4.4, 1.50), (37.4, 4.4, 4.38), 1.50, "y", 4.4, 13.0, "YES"),
        ("L4_dup_cross2_no", 4, "duplex", False, (6.6, -8.9, 1.60), (1.44, -8.98, 4.51), 1.60, "y", -8.9, -3.0, "NO"),
        ("L4_fzk_open_yes", 4, "fzk_haus", False, (9.8, 8.0, 1.45), (2.0, 5.2, 4.20), 1.45, "y", 6.0, 1.0, "YES"),
    ]
    out = []
    for tid, lvl, bkey, sealed, pA, pB, pz, sax, scoord, sshift, exp in specs:
        mtxt = "doors sealed closed" if sealed else "interior doors OPEN"
        q = (
            f"Point A is at (x={pA[0]:.2f}, y={pA[1]:.2f}, z={pA[2]:.2f} m) and "
            f"Point B is at (x={pB[0]:.2f}, y={pB[1]:.2f}, z={pB[2]:.2f} m). "
            f"With {mtxt}, can you move continuously from A to B inside the building "
            f"without crossing a solid wall, floor slab{' or closed door' if sealed else ''}? Answer YES or NO."
        )
        out.append({
            "id": tid, "level": lvl, "building": bkey, "sealed": sealed,
            "pA": pA, "pB": pB, "pz": pz, "sax": sax, "scoord": scoord, "sshift": sshift,
            "gold": exp, "question": q,
            "markers": [(pA[0], pA[1], pA[2], "A"), (pB[0], pB[1], pB[2], "B")],
        })
    return out


def _check_ear(pA, pB, axis: str, coord: float, tol: float = 1.5) -> Dict:
    """Programmatic Evidence Acquisition Rate (EAR) check.

    - ear_any: cut plane is within tol meters of A OR B (captures at least one target)
    - ear_both: cut plane is within tol meters of BOTH A and B (optimal slice)
    - min_dist: minimum perpendicular distance from cut plane to {A, B}
    """
    idx = 0 if axis == "x" else 1
    da = abs(float(pA[idx]) - float(coord))
    db = abs(float(pB[idx]) - float(coord))
    return {
        "dist_a": round(da, 2),
        "dist_b": round(db, 2),
        "min_dist": round(min(da, db), 2),
        "ear_any": bool(da <= tol or db <= tol),
        "ear_both": bool(da <= tol and db <= tol),
    }


def _parse_cut(text: str, default_axis: str, default_coord: float) -> Tuple[str, float, bool]:
    obj = _extract_json(text)
    if isinstance(obj, dict):
        ax = str(obj.get("axis", default_axis)).strip().lower()
        if ax not in ("x", "y"):
            ax = default_axis
        coord = _to_float(obj.get("coord", default_coord), default_coord)
        return ax, float(coord), True
    # Regex fallback if JSON wrapper had slight syntax glitch
    m_ax = re.search(r'"axis"\s*:\s*"([xyXY])"', text)
    m_c = re.search(r'"coord"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    if m_ax and m_c:
        return m_ax.group(1).lower(), float(m_c.group(1)), True
    return default_axis, default_coord, False


def _render_plan_and_sections(t: Dict, sc, vc, b_lo, b_hi, rng: np.random.Generator, adaptive_cut: Tuple[str, float], strat_name: str, td: Path) -> Tuple[str, str]:
    td.mkdir(parents=True, exist_ok=True)
    p_plan = td / "step1_void_plan.png"
    if not p_plan.exists():
        p_plan = _execute_tool(
            {"action": "void_plan", "z": t["pz"], "sealed": t["sealed"]},
            sc, vc, td, 1, markers=t["markers"], uniform_void=False,
        )[0]
    ax, coord = adaptive_cut
    p_sec = td / f"sec_{strat_name}.png"
    if strat_name == "adaptive" and p_sec.exists():
        p_sec.unlink()
    if not p_sec.exists():
        p_sec = _execute_tool(
            {"action": "void_section", "axis": ax, "coord": coord, "sealed": t["sealed"]},
            sc, vc, td, 100 + {"random": 1, "fixed": 2, "adaptive": 3, "oracle": 4}[strat_name],
            markers=t["markers"], uniform_void=False,
        )[0]
        # rename isn't strictly necessary; return exact path
    return str(p_plan), str(p_sec)


def run_ear_for_model(model: str, scenes: Dict, voids: Dict, tasks: List[Dict], seed: int = 42):
    m_tag = model.replace(":", "_")
    rng = np.random.default_rng(seed)

    # Precompute building bboxes (x, y)
    bboxes = {}
    for bkey, sc in scenes.items():
        b = sc.bounds
        lo, hi = b[0], b[1]
        bboxes[bkey] = (lo, hi)

    # Fixed, Random, and Oracle cuts (deterministic across models for fair comparison!)
    static_cuts = {}
    for t in tasks:
        lo, hi = bboxes[t["building"]]
        # fixed center cut along oracle axis
        fix_ax = t["sax"]
        idx = 0 if fix_ax == "x" else 1
        fix_coord = float(0.5 * (lo[idx] + hi[idx]))
        # random cut (random axis + random coordinate inside 10%..90% of bbox)
        rnd_ax = str(rng.choice(["x", "y"]))
        ridx = 0 if rnd_ax == "x" else 1
        rnd_coord = float(rng.uniform(lo[ridx] + 0.1 * (hi[ridx] - lo[ridx]), hi[ridx] - 0.1 * (hi[ridx] - lo[ridx])))
        static_cuts[t["id"]] = {
            "random": (rnd_ax, round(rnd_coord, 2)),
            "fixed": (fix_ax, round(fix_coord, 2)),
            "oracle": (t["sax"], float(t["scoord"])),
        }

    records: List[Dict] = []
    print(f"\n=== ADAPTIVE CoSR vs FIXED/RANDOM/ORACLE (n={len(tasks)} L2+L3 tasks) | {model} ===", flush=True)

    # Pre-render R1 Plans and static sections
    render_root = OUT_DIR / "renders" / m_tag
    for i, t in enumerate(tasks, 1):
        sc = scenes[t["building"]]
        vc = {True: voids[(t["building"], True)], False: voids[(t["building"], False)]}
        td = render_root / t["id"]
        td.mkdir(parents=True, exist_ok=True)
        plan_path = td / "step1_void_plan.png"
        if not plan_path.exists():
            plan_path = _execute_tool(
                {"action": "void_plan", "z": t["pz"], "sealed": t["sealed"]},
                sc, vc, td, 1, markers=t["markers"], uniform_void=False,
            )[0]

        # Step 1 (ONLY for adaptive): VLM looks at R1 Plan and autonomously chooses R2 cut!
        cut_prompt = (
            f"{t['question']}\n"
            f"Note: Point A is at (x={t['pA'][0]:.2f}, y={t['pA'][1]:.2f} m), "
            f"Point B is at (x={t['pB'][0]:.2f}, y={t['pB'][1]:.2f} m). "
            f"Choose ONE vertical section (axis 'x' or 'y' and coordinate in meters) based on the floor plan."
        )
        res_cut = query_ollama_vlm(model, cut_prompt, [str(plan_path)], system=SYS_CHOOSE_CUT, temperature=0.0, num_predict=96)
        lo, hi = bboxes[t["building"]]
        fb_ax = t["sax"]
        fb_idx = 0 if fb_ax == "x" else 1
        fb_coord = float(0.5 * (lo[fb_idx] + hi[fb_idx]))
        ad_ax, ad_coord, parsed_ok = _parse_cut(res_cut["content"], fb_ax, fb_coord)
        # Clamp strictly into building bounds so renderer never receives invalid plane
        aidx = 0 if ad_ax == "x" else 1
        ad_coord = float(np.clip(ad_coord, lo[aidx] + 0.3, hi[aidx] - 0.3))

        cuts_all = {
            **static_cuts[t["id"]],
            "adaptive": (ad_ax, round(ad_coord, 2)),
        }

        for strat in ["random", "fixed", "adaptive", "oracle"]:
            ax, coord = cuts_all[strat]
            sid = {"random": 11, "fixed": 12, "adaptive": 13, "oracle": 14}[strat]
            sec_path = _execute_tool(
                {"action": "void_section", "axis": ax, "coord": coord, "sealed": t["sealed"]},
                sc, vc, td, sid, markers=t["markers"], uniform_void=False,
            )[0]
            ear = _check_ear(t["pA"], t["pB"], ax, coord, tol=1.5)
            # Step 2: Answer YES/NO using [R1 Plan, R2 Section]
            res_ans = query_ollama_vlm(model, t["question"], [str(plan_path), str(sec_path)], system=SYS_ANSWER, temperature=0.0, num_predict=48)
            pred = _extract_yesno(res_ans["content"])
            records.append({
                "model": model,
                "strategy": strat,
                "task_id": t["id"],
                "level": t["level"],
                "building": t["building"],
                "gold": t["gold"],
                "pred": pred,
                "correct": pred == t["gold"],
                "cut_axis": ax,
                "cut_coord": coord,
                "parsed_ok": parsed_ok if strat == "adaptive" else True,
                **ear,
            })

        if i % 6 == 0 or i == len(tasks):
            print(f"  progress: {i}/{len(tasks)} tasks complete", flush=True)

    # Summary & statistical tests
    summary = {"model": model, "n_tasks": len(tasks), "strategies": {}, "mcnemar_ear_both": {}, "mcnemar_acc": {}}
    print(f"\n--- SUMMARY ({model}, n={len(tasks)} L2+L3 tasks, tol=1.5 m) ---", flush=True)
    for strat in ["random", "fixed", "adaptive", "oracle"]:
        recs = [r for r in records if r["strategy"] == strat]
        ear_any = float(np.mean([r["ear_any"] for r in recs]) * 100.0)
        ear_both = float(np.mean([r["ear_both"] for r in recs]) * 100.0)
        med_dist = float(np.median([r["min_dist"] for r in recs]))
        bal, lo_ci, hi_ci = _bootstrap_ci(recs)
        summary["strategies"][strat] = {
            "ear_any": ear_any, "ear_both": ear_both, "median_min_dist_m": med_dist,
            "bal_acc": bal, "ci_lo": lo_ci, "ci_hi": hi_ci,
        }
        print(
            f"  {strat:9s}: EAR(any)={ear_any:5.1f}% | EAR(both)={ear_both:5.1f}% | "
            f"med_dist={med_dist:4.2f}m | BalAcc={bal:5.1f}% [{lo_ci:4.1f}, {hi_ci:4.1f}]",
            flush=True,
        )

    # Exact paired McNemar on EAR(both) and BalAcc for Adaptive vs Fixed & Random
    for base in ["random", "fixed"]:
        ra = [r for r in records if r["strategy"] == "adaptive"]
        rb = [r for r in records if r["strategy"] == base]
        # EAR(both) McNemar
        ma = {r["task_id"]: r["ear_both"] for r in ra}
        mb = {r["task_id"]: r["ear_both"] for r in rb}
        ao = sum(1 for k in ma if ma[k] and not mb[k])
        bo = sum(1 for k in ma if not ma[k] and mb[k])
        p_ear = float(binomtest(min(ao, bo), ao + bo, 0.5).pvalue) if (ao + bo) > 0 else 1.0
        summary["mcnemar_ear_both"][f"adaptive_vs_{base}"] = {"ad_only": ao, "base_only": bo, "p": p_ear}
        # Acc McNemar
        aa, bb, p_acc = _mcnemar(ra, rb)
        summary["mcnemar_acc"][f"adaptive_vs_{base}"] = {"ad_only": aa, "base_only": bb, "p": p_acc}
        print(f"  McNemar adaptive vs {base:6s}: EAR(both) {ao} vs {bo} (p={p_ear:.4f}) | Acc {aa} vs {bb} (p={p_acc:.4f})", flush=True)

    out_json = OUT_DIR / f"adaptive_ear_{m_tag}.json"
    out_json.write_text(json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False))
    print(f"Saved -> {out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["gemma3:12b", "qwen2.5vl:32b"])
    args = p.parse_args()

    configure_matplotlib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenes, voids = _load_scenes_and_voids()
    all_48 = _get_original_16_tasks(voids) + _build_new_32_tasks(voids)
    # Focus strictly on L2 (vertical slab) + L3 (multi-storey stair) = 24 balanced tasks (12 YES / 12 NO)
    l23_tasks = [t for t in all_48 if t["level"] in (2, 3)]
    yn = sum(1 for t in l23_tasks if t["gold"] == "YES")
    nn = sum(1 for t in l23_tasks if t["gold"] == "NO")
    print(f"Selected {len(l23_tasks)} L2+L3 tasks ({yn} YES / {nn} NO) across 5 real IFC buildings.")

    for m in args.models:
        run_ear_for_model(m, scenes, voids, l23_tasks)


if __name__ == "__main__":
    main()
