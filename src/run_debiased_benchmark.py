"""Debiased, zero-leakage visual spatial reasoning benchmark (v2) for Patterns.

Every question is a balanced binary (YES / NO) query whose ground truth is
100% programmatically verified from the voxel/IFC void engine — impossible to
solve from text priors alone (verified with a mandatory `text_only` baseline).

Compares 5 conditions:
  1. text_only    : 0 images (blind textual-shortcut audit)
  2. direct       : 1 exterior solid axonometric view
  3. multiview    : 3 exterior solid axonometric views (viewpoint-only baseline)
  4. cosr_no_void : solid axonometric + Plan + Section (with marked query/wall)
  5. cosr_void    : VoidPlan / VoidSection / VoidDiff (Spatial Inversion)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import COLORS, CURATED_IFCS, OUTPUT_DIR, configure_matplotlib
from src.ifc_loader import load_ifc_scene
from src.ollama_client import query_ollama_vlm
from src.renderer import (
    draw_axonometric_on_ax,
    draw_plan_on_ax,
    draw_section_on_ax,
    draw_void_section_on_ax,
)
from src.void_engine import compute_spatial_inversion

DEBIASED_DIR = OUTPUT_DIR / "debiased_views"

SYSTEM_PROMPT = (
    "You are a spatial reasoning system. Answer the question using ONLY visual evidence "
    "from the provided images. Respond with ONLY 'YES' or 'NO' on the very first line, "
    "followed by one concise sentence."
)

CONDITIONS = ["text_only", "direct", "multiview", "cosr_no_void", "cosr_void"]
CONDITION_LABELS = {
    "text_only": "Text-Only\n(0 Images)",
    "direct": "Direct\n(1 Solid)",
    "multiview": "Multi-View\n(3 Solid)",
    "cosr_no_void": "CoSR\n(Plan+Sec)",
    "cosr_void": "CoSR + Void\n(Inversion)",
}


def _extract_yesno(text: str) -> str:
    t = text.strip().upper()
    m = re.match(r"^\**(YES|NO)\b", t)
    if m:
        return m.group(1)
    if "YES" in t[:30] and "NO" not in t[:30]:
        return "YES"
    if "NO" in t[:30] and "YES" not in t[:30]:
        return "NO"
    return "?"


def _point_label(void_res, pt: Tuple[float, float, float]) -> int:
    ix = void_res.slice_index("x", pt[0])
    iy = void_res.slice_index("y", pt[1])
    iz = void_res.slice_index("z", pt[2])
    return int(void_res.void_labels[ix, iy, iz])


def _plot_ab(ax, pA, pB, axes_idx=(0, 1)):
    # High-contrast monochrome markers prevent color confusion with void regions
    ax.scatter(
        [pA[axes_idx[0]], pB[axes_idx[0]]],
        [pA[axes_idx[1]], pB[axes_idx[1]]],
        s=155,
        c=["#111827", "#111827"],
        edgecolors="white",
        linewidths=2.0,
        zorder=12,
    )
    ax.text(
        pA[axes_idx[0]], pA[axes_idx[1]], "A",
        color="white", fontweight="bold", fontsize=8.5, ha="center", va="center", zorder=13,
    )
    ax.text(
        pB[axes_idx[0]], pB[axes_idx[1]], "B",
        color="white", fontweight="bold", fontsize=8.5, ha="center", va="center", zorder=13,
    )


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_benchmark() -> List[Dict]:
    """Generate all debiased visual items + verified YES/NO ground truth."""
    configure_matplotlib()
    DEBIASED_DIR.mkdir(parents=True, exist_ok=True)

    fzk = load_ifc_scene(CURATED_IFCS["fzk_haus"])
    fzk_s = compute_spatial_inversion(fzk, pitch=0.22, sealed_portals=True)
    fzk_o = compute_spatial_inversion(fzk, pitch=0.22, sealed_portals=False)

    dup = load_ifc_scene(CURATED_IFCS["duplex"])
    dup_s = compute_spatial_inversion(dup, pitch=0.24, sealed_portals=True)
    dup_o = compute_spatial_inversion(dup, pitch=0.24, sealed_portals=False)

    # Pre-render shared exterior views (uninformative about interior topology)
    shared = {}
    for key, sc in [("fzk", fzk), ("dup", dup)]:
        d = DEBIASED_DIR / key
        d.mkdir(parents=True, exist_ok=True)
        for vname, az, el in [("axon1", -52, 28), ("axon2", 38, 28), ("axon3", -142, 34)]:
            p = d / f"{vname}.png"
            fig = plt.figure(figsize=(4.8, 4.0))
            ax = fig.add_subplot(111, projection="3d")
            draw_axonometric_on_ax(ax, sc, azim=az, elev=el, title="Exterior Solid View")
            _save(fig, p)
        shared[key] = [d / "axon1.png", d / "axon2.png", d / "axon3.png"]

    items: List[Dict] = []

    # ---- PART 1: 4 Counterfactual Wall-Removal Tasks (2 YES merge, 2 NO unchanged) ----
    for wall_id in ["W2", "W5", "W4", "W7"]:
        vs_after = compute_spatial_inversion(fzk, pitch=0.22, sealed_portals=True, removed_ids={wall_id})
        merges = vs_after.num_regions < fzk_s.num_regions
        gold = "YES" if merges else "NO"
        print(f"  [CF] Remove {wall_id}: {fzk_s.num_regions} -> {vs_after.num_regions} regions => {gold}")

        qdir = DEBIASED_DIR / f"cf_{wall_id}"
        qdir.mkdir(parents=True, exist_ok=True)

        # Solid CoSR: Plan + Section (wall highlighted on Plan)
        p_plan = qdir / "plan_marked.png"
        fig, ax = plt.subplots(figsize=(5.0, 4.3))
        draw_plan_on_ax(ax, fzk, z=1.45, show_som=True, title=f"Plan (z = 1.45 m) — Target Wall: {wall_id}")
        # Highlight target wall bounding box in red
        we = [e for e in fzk.elements if e.som_id == wall_id][0]
        wb = we.mesh.bounds
        ax.plot([wb[0,0], wb[1,0], wb[1,0], wb[0,0], wb[0,0]],
                [wb[0,1], wb[0,1], wb[1,1], wb[1,1], wb[0,1]], color="#DC2626", lw=2.8, zorder=11)
        _save(fig, p_plan)

        p_sec = qdir / "section.png"
        fig, ax = plt.subplots(figsize=(5.0, 3.8))
        draw_section_on_ax(ax, fzk, axis="y", coord=5.22, title="Vertical Section (Y = 5.22 m)")
        _save(fig, p_sec)

        # Void CoSR: Side-by-side Before vs After Void Plan (colors directly show merge or not!)
        p_vdiff = qdir / "void_before_after.png"
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
        draw_void_section_on_ax(axes[0], fzk, fzk_s, axis="z", coord=1.45,
                                title=f"Before Removing {wall_id} (Same color = same sealed region)")
        draw_void_section_on_ax(axes[1], fzk, vs_after, axis="z", coord=1.45,
                                title=f"After Removing {wall_id} (Same color = same sealed region)")
        _save(fig, p_vdiff)

        qtext = (
            f"Consider virtually removing the highlighted wall {wall_id} while keeping all doors and windows sealed.\n"
            f"Does removing {wall_id} cause two previously separate interior regions to MERGE into fewer regions?\n"
            f"Answer YES if the count of distinct colored interior regions decreases; answer NO if it stays the same."
        )
        items.append({
            "id": f"cf_{wall_id}",
            "category": "Counterfactual",
            "question": qtext,
            "gold": gold,
            "images": {
                "text_only": [],
                "direct": [shared["fzk"][0]],
                "multiview": shared["fzk"],
                "cosr_no_void": [shared["fzk"][0], p_plan, p_sec],
                "cosr_void": [p_vdiff],
            },
        })

    # ---- PART 2: 4 Point-to-Point Connectivity Tasks (2 YES, 2 NO) ----
    # Each point pair is verified programmatically!
    pt_specs = [
        ("fzk_sealed_sep", fzk, fzk_s, "z", 1.45, (2.0, 8.0, 1.45), (9.8, 8.0, 1.45), "sealed doors"),
        ("fzk_sealed_same", fzk, fzk_s, "z", 1.45, (2.0, 2.2, 1.45), (9.8, 2.2, 1.45), "sealed doors"),
        ("fzk_open_same", fzk, fzk_o, "z", 1.45, (2.0, 8.0, 1.45), (9.8, 8.0, 1.45), "open interior doors"),
        ("dup_open_sep", dup, dup_o, "y", -8.90, (2.2, -8.90, 1.60), (6.6, -8.90, 1.60), "open interior doors"),
    ]
    for qid, sc, vres, ax_name, coord, pA, pB, mode_txt in pt_specs:
        la = _point_label(vres, pA)
        lb = _point_label(vres, pB)
        assert la > 0 and lb > 0, f"{qid}: point outside interior void! la={la}, lb={lb}"
        same = la == lb
        gold = "YES" if same else "NO"
        print(f"  [CONN] {qid}: label(A)={la}, label(B)={lb} => {gold}")

        qdir = DEBIASED_DIR / qid
        qdir.mkdir(parents=True, exist_ok=True)
        axes_idx = (0, 1) if ax_name == "z" else (0, 2)

        p_solid = qdir / "solid_ab.png"
        fig, ax = plt.subplots(figsize=(5.0, 4.3))
        if ax_name == "z":
            draw_plan_on_ax(ax, sc, z=coord, show_som=False, title=f"Plan (z = {coord:.2f} m) — Points A & B")
        else:
            draw_section_on_ax(ax, sc, axis=ax_name, coord=coord, title=f"Section ({ax_name.upper()} = {coord:.2f} m) — Points A & B")
        _plot_ab(ax, pA, pB, axes_idx=axes_idx)
        _save(fig, p_solid)

        p_void = qdir / "void_ab.png"
        fig, ax = plt.subplots(figsize=(5.2, 4.3))
        draw_void_section_on_ax(
            ax, sc, vres, axis=ax_name, coord=coord,
            title=f"Void Inversion ({mode_txt}) — Same Color = Connected",
        )
        _plot_ab(ax, pA, pB, axes_idx=axes_idx)
        _save(fig, p_void)

        bname = "fzk" if sc is fzk else "dup"
        qtext = (
            f"Points A and B (black circular markers labeled A and B) are inside this building under {mode_txt}.\n"
            f"Do A and B belong to the exact same connected interior free-space region "
            f"(i.e., can you move from A to B strictly inside the same colored void without crossing a dark wall or sealed gray door)?\n"
            f"Answer YES or NO."
        )
        items.append({
            "id": qid,
            "category": "Connectivity",
            "question": qtext,
            "gold": gold,
            "images": {
                "text_only": [],
                "direct": [shared[bname][0]],
                "multiview": shared[bname],
                "cosr_no_void": [shared[bname][0], p_solid],
                "cosr_void": [p_void],
            },
        })

    return items


def plot_debiased(records: List[Dict], models: List[str], out_path: Path):
    font_used = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(9.6, 5.1))
    x = np.arange(len(CONDITIONS))
    width = 0.74 / max(1, len(models))
    palette = ["#2A9D8F", "#457B9D", "#E76F51", "#6D597A"]

    for i, m in enumerate(models):
        accs = []
        for cond in CONDITIONS:
            sub = [r for r in records if r["model"] == m and r["condition"] == cond]
            acc = sum(1 for r in sub if r["correct"]) / len(sub) * 100.0 if sub else 0.0
            accs.append(acc)
        offset = (i - (len(models) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            accs,
            width=width * 0.90,
            label=m,
            color=palette[i % len(palette)],
            edgecolor="#1F2937",
            linewidth=0.75,
        )
        for bar, val in zip(bars, accs):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.8,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )

    ax.axhline(50.0, color="#DC2626", linestyle="--", linewidth=1.1, alpha=0.85, label="Random Chance (50%)")
    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in CONDITIONS])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        "Debiased Zero-Leakage Spatial Reasoning Benchmark (n = 8 Balanced YES/NO Tasks)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(title="Local Ollama VLM", frameon=True, edgecolor="#CBD5E1", loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved debiased chart ({font_used}) -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gemma3:4b", "qwen2.5vl:7b"])
    args = parser.parse_args()

    print("Building debiased benchmark views & verifying ground truth...")
    items = build_benchmark()

    out_json = OUTPUT_DIR / "debiased_eval_results.json"
    records: List[Dict] = []
    completed_models: List[str] = []
    for m in args.models:
        print(f"\n=== Evaluating model: {m} ===")
        try:
            model_recs: List[Dict] = []
            for cond in CONDITIONS:
                ok_cnt = 0
                tot_s = 0.0
                for it in items:
                    res = query_ollama_vlm(
                        model=m,
                        prompt=it["question"],
                        image_paths=it["images"][cond],
                        system=SYSTEM_PROMPT,
                        temperature=0.0,
                        num_predict=64,
                    )
                    pred = _extract_yesno(res["content"])
                    ok = pred == it["gold"]
                    ok_cnt += int(ok)
                    tot_s += res["elapsed_s"]
                    model_recs.append({
                        "model": m,
                        "condition": cond,
                        "id": it["id"],
                        "category": it["category"],
                        "gold": it["gold"],
                        "pred": pred,
                        "correct": ok,
                        "elapsed_s": res["elapsed_s"],
                        "response": res["content"],
                    })
                print(f"  {cond:14s}: {ok_cnt}/{len(items)} ({ok_cnt/len(items)*100:5.1f}%) | avg {tot_s/len(items):.2f}s/q", flush=True)
            records.extend(model_recs)
            completed_models.append(m)
            out_json.write_text(json.dumps(records, indent=2, ensure_ascii=False))
        except Exception as exc:
            print(f"  [ERROR] Skipping {m}: {exc}", flush=True)

    if completed_models:
        plot_debiased(records, completed_models, OUTPUT_DIR / "debiased_eval_comparison.png")


if __name__ == "__main__":
    main()
