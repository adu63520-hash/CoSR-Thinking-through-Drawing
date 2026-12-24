"""Honest Scientific Decomposition Benchmark for Cell Press *Patterns*.

Explicitly separates VISUAL RE-ENCODING from SYMBOLIC PRE-COMPUTATION:
  Total Gain = (Pure Void - Solid Ortho)         [Pure Visual Re-encoding]
             + (Labeled Void - Pure Void)        [Symbolic Pre-computation]

Compares 5 conditions on 12 balanced YES/NO tasks across 3 real IFC buildings
(AC20-FZK-Haus, Duplex_A_20110907, SampleHouse):
  1. text_only       : 0 images (blind textual-shortcut audit)
  2. solid_multiview : 3 exterior solid axonometric views (viewpoint-only)
  3. solid_ortho     : traditional orthographic Plan / Section (no void fill)
  4. pure_void       : UNIFORM single-color Figure-Ground Inversion (NO ndimage.label leakage!)
  5. labeled_void    : connected-component colored void (explicit symbolic upper bound)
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CURATED_IFCS, OUTPUT_DIR, configure_matplotlib
from src.ifc_loader import load_ifc_scene
from src.ollama_client import query_ollama_vlm
from src.renderer import (
    draw_axonometric_on_ax,
    draw_plan_on_ax,
    draw_section_on_ax,
    draw_void_section_on_ax,
)
from src.void_engine import compute_spatial_inversion

OUT_VIEWS = OUTPUT_DIR / "honest_views"
CONDITIONS = ["text_only", "solid_multiview", "solid_ortho", "pure_void", "labeled_void"]
COND_LABELS = {
    "text_only": "Text-Only\n(0 Images)",
    "solid_multiview": "Solid\nMulti-View",
    "solid_ortho": "Solid Ortho\n(Plan/Sec)",
    "pure_void": "Pure Void\n(No Leakage)",
    "labeled_void": "Labeled Void\n(Symbolic Aug.)",
}

SYSTEM_PROMPT = (
    "You are a spatial reasoning assistant inspecting an architectural drawing. "
    "Answer ONLY using visual evidence from the image(s). "
    "Output ONLY 'YES' or 'NO' on the first line, followed by one concise sentence."
)


def _extract_yesno(text: str) -> str:
    t = text.strip().upper()
    m = re.match(r"^\**(YES|NO)\b", t)
    if m:
        return m.group(1)
    if "YES" in t[:28] and "NO" not in t[:28]:
        return "YES"
    if "NO" in t[:28] and "YES" not in t[:28]:
        return "NO"
    return "?"


def _point_label(void_res, pt: Tuple[float, float, float]) -> int:
    ix = void_res.slice_index("x", pt[0])
    iy = void_res.slice_index("y", pt[1])
    iz = void_res.slice_index("z", pt[2])
    return int(void_res.void_labels[ix, iy, iz])


def _plot_ab(ax, pA, pB, axes_idx=(0, 1)):
    ax.scatter(
        [pA[axes_idx[0]], pB[axes_idx[0]]],
        [pA[axes_idx[1]], pB[axes_idx[1]]],
        s=155,
        c=["#111827", "#111827"],
        edgecolors="white",
        linewidths=2.0,
        zorder=12,
    )
    ax.text(pA[axes_idx[0]], pA[axes_idx[1]], "A", color="white", fontweight="bold", fontsize=8.5, ha="center", va="center", zorder=13)
    ax.text(pB[axes_idx[0]], pB[axes_idx[1]], "B", color="white", fontweight="bold", fontsize=8.5, ha="center", va="center", zorder=13)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def build_tasks() -> List[Dict]:
    configure_matplotlib()
    OUT_VIEWS.mkdir(parents=True, exist_ok=True)

    fzk = load_ifc_scene(CURATED_IFCS["fzk_haus"])
    fzk_s = compute_spatial_inversion(fzk, pitch=0.22, sealed_portals=True)
    fzk_o = compute_spatial_inversion(fzk, pitch=0.22, sealed_portals=False)

    dup = load_ifc_scene(CURATED_IFCS["duplex"])
    dup_s = compute_spatial_inversion(dup, pitch=0.24, sealed_portals=True)
    dup_o = compute_spatial_inversion(dup, pitch=0.24, sealed_portals=False)

    sh = load_ifc_scene(CURATED_IFCS["sample_house"])
    sh_s = compute_spatial_inversion(sh, pitch=0.22, sealed_portals=True)
    sh_o = compute_spatial_inversion(sh, pitch=0.22, sealed_portals=False)

    # Pre-render 3 exterior solid views per building
    shared: Dict[str, List[Path]] = {}
    for key, sc in [("fzk", fzk), ("dup", dup), ("sh", sh)]:
        d = OUT_VIEWS / key
        d.mkdir(parents=True, exist_ok=True)
        for vn, az, el in [("ax1", -52, 28), ("ax2", 38, 28), ("ax3", -142, 34)]:
            p = d / f"{vn}.png"
            fig = plt.figure(figsize=(4.8, 4.0))
            ax = fig.add_subplot(111, projection="3d")
            draw_axonometric_on_ax(ax, sc, azim=az, elev=el, title="Exterior Solid View")
            _save(fig, p)
        shared[key] = [d / "ax1.png", d / "ax2.png", d / "ax3.png"]

    # 12 programmatically verified tasks (strictly 6 YES, 6 NO) across 3 real buildings
    # Tuple: (id, bkey, scene, void_res, axis, coord, pA, pB, mode_desc)
    specs = [
        # FZK-Haus (Plan z=1.45, sealed)
        ("fzk_s_1", "fzk", fzk, fzk_s, "z", 1.45, (2.0, 8.0, 1.45), (9.8, 8.0, 1.45), "sealed doors"),   # NO
        ("fzk_s_2", "fzk", fzk, fzk_s, "z", 1.45, (2.0, 8.0, 1.45), (5.8, 8.0, 1.45), "sealed doors"),   # NO
        ("fzk_s_3", "fzk", fzk, fzk_s, "z", 1.45, (2.0, 2.2, 1.45), (9.8, 2.2, 1.45), "sealed doors"),   # YES
        ("fzk_s_4", "fzk", fzk, fzk_s, "z", 1.45, (2.0, 2.2, 1.45), (2.0, 5.0, 1.45), "sealed doors"),   # YES
        # FZK-Haus (Vertical Section Y=5.22, sealed)
        ("fzk_v_1", "fzk", fzk, fzk_s, "y", 5.22, (9.8, 5.22, 1.45), (9.8, 5.22, 4.20), "sealed doors"), # NO (slab separates)
        ("fzk_v_2", "fzk", fzk, fzk_s, "y", 5.22, (2.0, 5.22, 1.45), (2.0, 5.22, 4.20), "sealed doors"), # YES (stair opens!)
        # FZK-Haus (Open doors)
        ("fzk_o_1", "fzk", fzk, fzk_o, "z", 1.45, (2.0, 8.0, 1.45), (9.8, 8.0, 1.45), "open doors"),     # YES
        # Duplex_A (Vertical Section Y=-8.90, open & sealed)
        ("dup_o_1", "dup", dup, dup_o, "y", -8.90, (2.2, -8.90, 1.60), (6.6, -8.90, 1.60), "open doors"), # NO (party wall)
        ("dup_o_2", "dup", dup, dup_o, "y", -8.90, (1.5, -8.90, 1.60), (3.0, -8.90, 1.60), "open doors"), # YES (same unit)
        ("dup_o_3", "dup", dup, dup_o, "y", -8.90, (5.8, -8.90, 1.60), (7.5, -8.90, 1.60), "open doors"), # YES (same unit)
        ("dup_s_1", "dup", dup, dup_s, "y", -8.90, (1.5, -8.90, 1.60), (1.5, -8.90, 4.50), "sealed doors"), # NO (slab)
        ("dup_s_2", "dup", dup, dup_s, "y", -8.90, (6.6, -8.90, 1.60), (6.6, -8.90, 4.50), "sealed doors"), # NO (slab)
    ]

    # Validate points and check YES/NO balance
    tasks: List[Dict] = []
    yes_cnt = no_cnt = 0
    for tid, bkey, sc, vres, ax_name, coord, pA, pB, mode_desc in specs:
        la = _point_label(vres, pA)
        lb = _point_label(vres, pB)
        if la <= 0 or lb <= 0:
            print(f"  [WARN] {tid}: point outside void (la={la}, lb={lb}) — skipping")
            continue
        gold = "YES" if la == lb else "NO"
        if gold == "YES":
            yes_cnt += 1
        else:
            no_cnt += 1
        print(f"  [{gold:3s}] {tid:8s} ({bkey}, {ax_name}={coord:5.2f}, {mode_desc:12s}) la={la}, lb={lb}")

        qdir = OUT_VIEWS / tid
        qdir.mkdir(parents=True, exist_ok=True)
        axes_idx = (0, 1) if ax_name == "z" else (0, 2)

        # 1) Solid Ortho (Plan or Section — no void fill)
        p_solid = qdir / "solid_ortho.png"
        fig, ax = plt.subplots(figsize=(5.1, 4.2))
        if ax_name == "z":
            draw_plan_on_ax(ax, sc, z=coord, show_som=False, title=f"Solid Plan (z = {coord:.2f} m, {mode_desc})")
        else:
            draw_section_on_ax(ax, sc, axis=ax_name, coord=coord, title=f"Solid Section ({ax_name.upper()} = {coord:.2f} m, {mode_desc})")
        _plot_ab(ax, pA, pB, axes_idx=axes_idx)
        _save(fig, p_solid)

        # 2) Pure Void (ZERO algorithmic leakage — ALL interior void is ONE uniform color!)
        p_pure = qdir / "pure_void.png"
        fig, ax = plt.subplots(figsize=(5.1, 4.2))
        draw_void_section_on_ax(
            ax, sc, vres, axis=ax_name, coord=coord,
            title=f"Pure Figure-Ground Void ({mode_desc})",
            uniform_color=True,
        )
        _plot_ab(ax, pA, pB, axes_idx=axes_idx)
        _save(fig, p_pure)

        # 3) Labeled Void (Explicit symbolic upper bound — connected components pre-colored)
        p_lbl = qdir / "labeled_void.png"
        fig, ax = plt.subplots(figsize=(5.1, 4.2))
        draw_void_section_on_ax(
            ax, sc, vres, axis=ax_name, coord=coord,
            title=f"Component-Labeled Void ({mode_desc})",
            uniform_color=False,
        )
        _plot_ab(ax, pA, pB, axes_idx=axes_idx)
        _save(fig, p_lbl)

        # Save one clean triptych figure illustrating the 3 representations for our paper!
        if tid == "fzk_v_2":
            trip = OUTPUT_DIR / "honest_representation_triptych.png"
            fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
            fig.suptitle(
                "Separating Pure Visual Re-encoding from Symbolic Pre-computation (AC20-FZK-Haus, Y = 5.22 m)",
                fontsize=12.5, fontweight="bold", y=0.98,
            )
            draw_section_on_ax(axes[0], sc, axis=ax_name, coord=coord, title="(a) Solid Ortho Section (Baseline)")
            _plot_ab(axes[0], pA, pB, axes_idx=axes_idx)
            draw_void_section_on_ax(axes[1], sc, vres, axis=ax_name, coord=coord, title="(b) Pure Void (Uniform, Zero Leakage)", uniform_color=True)
            _plot_ab(axes[1], pA, pB, axes_idx=axes_idx)
            draw_void_section_on_ax(axes[2], sc, vres, axis=ax_name, coord=coord, title="(c) Labeled Void (Symbolic Aug. Upper Bound)", uniform_color=False)
            _plot_ab(axes[2], pA, pB, axes_idx=axes_idx)
            plt.tight_layout(rect=[0, 0, 1, 0.93])
            fig.savefig(trip, dpi=220)
            plt.close(fig)
            print(f"  Saved representation triptych -> {trip}")

        door_rule = "without crossing any dark solid wall/slab or closed gray door" if "sealed" in mode_desc else "without crossing any dark solid wall or floor slab (doors may be passed through)"
        qtext = (
            f"Two locations A and B (black circular markers labeled A and B) are inside a building shown under {mode_desc}.\n"
            f"Question: In 3D architectural space, can you move continuously from A to B inside the interior space {door_rule}?\n"
            f"Answer YES or NO."
        )
        tasks.append({
            "id": tid,
            "building": bkey,
            "gold": gold,
            "question": qtext,
            "images": {
                "text_only": [],
                "solid_multiview": shared[bkey],
                "solid_ortho": [p_solid],
                "pure_void": [p_pure],
                "labeled_void": [p_lbl],
            },
        })

    print(f"\nVerified {len(tasks)} tasks: {yes_cnt} YES / {no_cnt} NO")
    return tasks


def plot_decomposition(records: List[Dict], models: List[str], out_path: Path):
    font_used = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    x = np.arange(len(CONDITIONS))
    width = 0.74 / max(1, len(models))
    palette = ["#2A9D8F", "#457B9D", "#E76F51"]

    for i, m in enumerate(models):
        accs = []
        for c in CONDITIONS:
            sub = [r for r in records if r["model"] == m and r["condition"] == c]
            accs.append(sum(1 for r in sub if r["correct"]) / len(sub) * 100.0 if sub else 0.0)
        offset = (i - (len(models) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset, accs, width=width * 0.90, label=m,
            color=palette[i % len(palette)], edgecolor="#1F2937", linewidth=0.75,
        )
        for bar, val in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + 1.8, f"{val:.1f}%",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax.axhline(50.0, color="#DC2626", linestyle="--", linewidth=1.1, alpha=0.85, label="Random Chance (50%)")
    ax.axvline(3.5, color="#6B7280", linestyle=":", linewidth=1.2, alpha=0.85)
    ax.text(3.53, 107.0, "Symbolic\nAug. →", fontsize=7.8, color="#4B5563", va="top", ha="left")
    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels([COND_LABELS[c] for c in CONDITIONS])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        "Visual Re-encoding vs. Symbolic Pre-computation on Real BIMs (n = 12 Tasks)",
        fontsize=12, fontweight="bold", pad=10,
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(title="Local Ollama VLM", frameon=True, edgecolor="#CBD5E1", loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved honest decomposition chart ({font_used}) -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gemma3:4b", "qwen2.5vl:7b"])
    args = parser.parse_args()

    print("Building honest decomposition benchmark (zero-leakage Pure Void)...")
    tasks = build_tasks()

    out_json = OUTPUT_DIR / "honest_decomposition_results.json"
    records: List[Dict] = []
    done_models: List[str] = []

    for m in args.models:
        print(f"\n=== Evaluating model: {m} ===")
        try:
            mrecs = []
            for c in CONDITIONS:
                ok_cnt = 0
                tot_s = 0.0
                for t in tasks:
                    res = query_ollama_vlm(
                        model=m, prompt=t["question"], image_paths=t["images"][c],
                        system=SYSTEM_PROMPT, temperature=0.0, num_predict=64,
                    )
                    pred = _extract_yesno(res["content"])
                    ok = pred == t["gold"]
                    ok_cnt += int(ok)
                    tot_s += res["elapsed_s"]
                    mrecs.append({
                        "model": m, "condition": c, "id": t["id"], "building": t["building"],
                        "gold": t["gold"], "pred": pred, "correct": ok,
                        "elapsed_s": res["elapsed_s"], "response": res["content"],
                    })
                print(f"  {c:16s}: {ok_cnt}/{len(tasks)} ({ok_cnt/len(tasks)*100:5.1f}%) | avg {tot_s/len(tasks):.2f}s/q", flush=True)
            records.extend(mrecs)
            done_models.append(m)
            out_json.write_text(json.dumps(records, indent=2, ensure_ascii=False))
        except Exception as exc:
            print(f"  [ERROR] Skipping {m}: {exc}", flush=True)

    if done_models:
        plot_decomposition(records, done_models, OUTPUT_DIR / "honest_decomposition_comparison.png")


if __name__ == "__main__":
    main()
