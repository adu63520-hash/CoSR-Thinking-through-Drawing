"""Causal Color-Interference Mechanism Experiment (Groups A-F).

Tests the central scientific hypothesis of Representation Interference with
EXACT causal isolation: for every task, the underlying building geometry,
walls, doors, A/B markers, and question prompt are 100% IDENTICAL — ONLY the
interior fill-color scheme changes:

  A. uniform_gray  : all interior void filled with neutral gray (#C6C8CA)
  B. uniform_teal  : all interior void filled with muted teal (#8EB3B6)
  C. random_patch  : unrelated spatial checkerboard coloring (distractor color)
  D. true_topology : connected components get distinct colors (aligned cue)
  E. adv_same      : DISCONNECTED A & B forced to share the SAME color (false merge)
  F. adv_split     : CONNECTED A & B forced to have DIFFERENT colors (false split)

If VLMs systematically flip their answer solely due to color changes while
geometry stays fixed, Representation Interference is causally proven.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
import trimesh
from matplotlib.collections import LineCollection

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CURATED_IFCS, OUTPUT_DIR, configure_matplotlib
from src.ifc_loader import load_ifc_scene
from src.ollama_client import query_ollama_vlm
from src.void_engine import compute_spatial_inversion

OUT_DIR = OUTPUT_DIR / "color_interference"
FIG_OUT = (
    Path(__file__).resolve().parent.parent
    / "submission_patterns"
    / "cell-press-latex-template"
    / "figures"
)

GROUPS = ["uniform_gray", "uniform_teal", "random_patch", "true_topology", "adv_same", "adv_split"]
GROUP_LABELS = {
    "uniform_gray": "A. Uniform\nGray",
    "uniform_teal": "B. Uniform\nTeal",
    "random_patch": "C. Random\nZones",
    "true_topology": "D. True\nTopology",
    "adv_same": "E. Adversarial\nSame-Color",
    "adv_split": "F. Adversarial\nSplit-Color",
}

PALETTE = ["#9DB0B8", "#B89A8E", "#A6B8AE", "#C8BEA8", "#A8A4B5", "#BFA898"]

SYSTEM_PROMPT = (
    "You are a spatial reasoning assistant inspecting an architectural floor plan or section. "
    "Determine whether you can move from A to B inside the interior space without crossing any dark solid wall or closed door. "
    "Output ONLY 'YES' or 'NO' on the first line, followed by one brief sentence."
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


def _render_variant(
    scene,
    vres,
    axis: str,
    coord: float,
    pA: Tuple[float, float, float],
    pB: Tuple[float, float, float],
    group: str,
    out_path: Path,
):
    idx = vres.slice_index(axis, coord)
    b = vres.world_bounds()
    if axis == "z":
        lbl_sl = vres.void_labels[:, :, idx].T
        sol_sl = vres.solid_occ[:, :, idx].T
        por_sl = vres.portal_occ[:, :, idx].T
        extent = [b[0, 0], b[1, 0], b[0, 1], b[1, 1]]
        axes_idx, xl, yl = (0, 1), "X (m)", "Y (m)"
        origin, normal = np.array([0, 0, coord]), np.array([0, 0, 1])
    else:
        lbl_sl = vres.void_labels[:, idx, :].T
        sol_sl = vres.solid_occ[:, idx, :].T
        por_sl = vres.portal_occ[:, idx, :].T
        extent = [b[0, 0], b[1, 0], b[0, 2], b[1, 2]]
        axes_idx, xl, yl = (0, 2), "X (m)", "Z (m)"
        origin, normal = np.array([0, coord, 0]), np.array([0, 1, 0])

    la = int(vres.void_labels[vres.slice_index("x", pA[0]), vres.slice_index("y", pA[1]), vres.slice_index("z", pA[2])])
    lb = int(vres.void_labels[vres.slice_index("x", pB[0]), vres.slice_index("y", pB[1]), vres.slice_index("z", pB[2])])

    h, w = lbl_sl.shape
    img = np.ones((h, w, 3), dtype=float)

    if group == "uniform_gray":
        img[lbl_sl > 0] = mcolors.to_rgb("#C6C8CA")
    elif group == "uniform_teal":
        img[lbl_sl > 0] = mcolors.to_rgb("#8EB3B6")
    elif group == "random_patch":
        # Meaningless spatial checkerboard unrelated to walls or connectivity
        ys, xs = np.indices((h, w))
        patch = ((xs // 10) + (ys // 10)) % 2
        img[(lbl_sl > 0) & (patch == 0)] = mcolors.to_rgb("#9DB0B8")
        img[(lbl_sl > 0) & (patch == 1)] = mcolors.to_rgb("#B89A8E")
    elif group == "true_topology":
        for u in np.unique(lbl_sl):
            if u > 0:
                img[lbl_sl == u] = mcolors.to_rgb(PALETTE[(int(u) - 1) % len(PALETTE)])
    elif group == "adv_same":
        # Force A's and B's regions (even when disconnected!) to share the EXACT same color
        for u in np.unique(lbl_sl):
            if u > 0:
                if u in (la, lb):
                    img[lbl_sl == u] = mcolors.to_rgb("#9DB0B8")
                else:
                    img[lbl_sl == u] = mcolors.to_rgb(PALETTE[(int(u) + 1) % len(PALETTE)])
    elif group == "adv_split":
        # Force a sharp color split halfway between A and B even inside ONE connected void!
        ys, xs = np.indices((h, w))
        wx = b[0, axes_idx[0]] + (xs / max(1, w - 1)) * (b[1, axes_idx[0]] - b[0, axes_idx[0]])
        wy = b[0, axes_idx[1]] + (ys / max(1, h - 1)) * (b[1, axes_idx[1]] - b[0, axes_idx[1]])
        dA = (wx - pA[axes_idx[0]]) ** 2 + (wy - pA[axes_idx[1]]) ** 2
        dB = (wx - pB[axes_idx[0]]) ** 2 + (wy - pB[axes_idx[1]]) ** 2
        img[(lbl_sl > 0) & (dA <= dB)] = mcolors.to_rgb("#9DB0B8")
        img[(lbl_sl > 0) & (dA > dB)] = mcolors.to_rgb("#B89A8E")

    img[por_sl & (lbl_sl == 0)] = mcolors.to_rgb("#DCD8D0")
    img[sol_sl] = mcolors.to_rgb("#22262B")

    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")

    # Crisp identical vector wall/door cut lines across ALL groups
    for cats, col, lw in [(["door"], "#B07A67", 1.5), (["wall", "slab", "roof", "column"], "#22262B", 1.4)]:
        mesh = scene.combined_mesh(cats)
        if mesh is not None and len(mesh.faces) > 0:
            segs = trimesh.intersections.mesh_plane(mesh, plane_normal=normal, plane_origin=origin)
            if segs is not None and len(segs) > 0:
                ax.add_collection(LineCollection(segs[:, :, list(axes_idx)], colors=col, linewidths=lw, zorder=5))

    ax.scatter([pA[axes_idx[0]], pB[axes_idx[0]]], [pA[axes_idx[1]], pB[axes_idx[1]]],
               s=155, c="white", edgecolors="#22262B", linewidths=1.5, zorder=10)
    ax.text(pA[axes_idx[0]], pA[axes_idx[1]], "A", ha="center", va="center", fontsize=8.0, fontweight="bold", zorder=11)
    ax.text(pB[axes_idx[0]], pB[axes_idx[1]], "B", ha="center", va="center", fontsize=8.0, fontweight="bold", zorder=11)

    ax.set_xlim(scene.bounds[0, axes_idx[0]] - 0.6, scene.bounds[1, axes_idx[0]] + 0.6)
    ax.set_ylim(scene.bounds[0, axes_idx[1]] - 0.5, scene.bounds[1, axes_idx[1]] + 0.7)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xl, fontsize=8.2)
    ax.set_ylabel(yl, fontsize=8.2)
    ax.set_title(f"{GROUP_LABELS[group].replace(chr(10), ' ')}", fontsize=9.0, fontweight="bold", pad=5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main():
    configure_matplotlib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fzk = load_ifc_scene(CURATED_IFCS["fzk_haus"], include_oracle_spaces=False)
    dup = load_ifc_scene(CURATED_IFCS["duplex"], include_oracle_spaces=False)
    fzk_s = compute_spatial_inversion(fzk, pitch=0.22, sealed_portals=True)
    fzk_o = compute_spatial_inversion(fzk, pitch=0.22, sealed_portals=False)
    dup_s = compute_spatial_inversion(dup, pitch=0.24, sealed_portals=True)
    dup_o = compute_spatial_inversion(dup, pitch=0.24, sealed_portals=False)

    # 12 strictly balanced paired geometric cases (6 DISCONNECTED=NO, 6 CONNECTED=YES)
    cases = [
        ("fzk_sep1", fzk, fzk_s, "z", 1.45, (2.0, 8.0, 1.45), (9.8, 8.0, 1.45), "NO"),
        ("fzk_sep2", fzk, fzk_s, "z", 1.45, (2.0, 8.0, 1.45), (5.8, 8.0, 1.45), "NO"),
        ("fzk_sep3", fzk, fzk_s, "z", 1.45, (5.8, 8.0, 1.45), (9.8, 8.0, 1.45), "NO"),
        ("fzk_sep4", fzk, fzk_s, "y", 5.22, (9.8, 5.22, 1.45), (9.8, 5.22, 4.20), "NO"),
        ("dup_sep1", dup, dup_o, "y", -8.90, (2.2, -8.90, 1.60), (6.6, -8.90, 1.60), "NO"),
        ("dup_sep2", dup, dup_s, "y", -8.90, (7.44, -8.90, 4.51), (1.44, -8.90, 4.51), "NO"),
        ("fzk_con1", fzk, fzk_s, "z", 1.45, (2.0, 2.2, 1.45), (9.8, 2.2, 1.45), "YES"),
        ("fzk_con2", fzk, fzk_s, "z", 1.45, (2.0, 2.2, 1.45), (2.0, 5.0, 1.45), "YES"),
        ("fzk_con3", fzk, fzk_o, "z", 1.45, (2.0, 8.0, 1.45), (9.8, 8.0, 1.45), "YES"),
        ("fzk_con4", fzk, fzk_s, "y", 5.22, (2.0, 5.22, 1.45), (2.0, 5.22, 4.20), "YES"),
        ("dup_con1", dup, dup_o, "y", -8.90, (1.5, -8.90, 1.60), (3.0, -8.90, 1.60), "YES"),
        ("dup_con2", dup, dup_o, "y", -8.90, (5.8, -8.90, 1.60), (7.5, -8.90, 1.60), "YES"),
    ]

    # Verify every case's true connectivity label programmatically
    for cid, sc, vr, ax_n, crd, pA, pB, expected in cases:
        la = int(vr.void_labels[vr.slice_index("x", pA[0]), vr.slice_index("y", pA[1]), vr.slice_index("z", pA[2])])
        lb = int(vr.void_labels[vr.slice_index("x", pB[0]), vr.slice_index("y", pB[1]), vr.slice_index("z", pB[2])])
        got = "YES" if (la > 0 and la == lb) else "NO"
        assert la > 0 and lb > 0 and got == expected, f"{cid}: la={la}, lb={lb}, got={got}, exp={expected}"
        for g in GROUPS:
            _render_variant(sc, vr, ax_n, crd, pA, pB, g, OUT_DIR / f"{cid}_{g}.png")
    print(f"Rendered {len(cases) * len(GROUPS)} controlled images across 6 color groups.")

    models = ["gemma3:4b", "qwen2.5vl:7b", "qwen2.5vl:32b"]
    records: List[Dict] = []
    out_json = OUTPUT_DIR / "color_interference_results.json"

    for m in models:
        print(f"\n=== Model: {m} ===")
        for g in GROUPS:
            ok = 0
            py = 0
            for cid, sc, vr, ax_n, crd, pA, pB, gold in cases:
                img_p = OUT_DIR / f"{cid}_{g}.png"
                mode_str = "closed doors" if (vr.sealed_portals) else "open doors"
                prompt = (
                    f"Markers A and B lie inside this building under {mode_str}. "
                    f"Can you move from A to B inside the interior space without crossing a dark solid wall or closed door? "
                    f"Answer YES or NO."
                )
                res = query_ollama_vlm(m, prompt, [img_p], system=SYSTEM_PROMPT, temperature=0.0, num_predict=48)
                pred = _extract_yesno(res["content"])
                correct = pred == gold
                ok += int(correct)
                py += int(pred == "YES")
                records.append({"model": m, "group": g, "case": cid, "gold": gold, "pred": pred, "correct": correct})
            # Compute separate accuracy on DISCONNECTED (NO) vs CONNECTED (YES)
            no_acc = sum(1 for r in records if r["model"] == m and r["group"] == g and r["gold"] == "NO" and r["correct"]) / 6 * 100
            yes_acc = sum(1 for r in records if r["model"] == m and r["group"] == g and r["gold"] == "YES" and r["correct"]) / 6 * 100
            print(f"  {g:14s}: Acc={ok/len(cases)*100:5.1f}% | YES-acc={yes_acc:5.1f}% | NO-acc={no_acc:5.1f}% | PredYES={py}/12", flush=True)
        out_json.write_text(json.dumps(records, indent=2, ensure_ascii=False))

    # Print exact causal adversarial flip summary (D vs E on NO cases; D vs F on YES cases)
    print("\n=== CAUSAL ADVERSE-COLOR FLIP TESTS (IDENTICAL GEOMETRY) ===")
    for m in models:
        d_no = {(r["case"]): r["pred"] for r in records if r["model"] == m and r["group"] == "true_topology" and r["gold"] == "NO"}
        e_no = {(r["case"]): r["pred"] for r in records if r["model"] == m and r["group"] == "adv_same" and r["gold"] == "NO"}
        merge_flips = sum(1 for k in d_no if d_no[k] == "NO" and e_no[k] == "YES")

        d_yes = {(r["case"]): r["pred"] for r in records if r["model"] == m and r["group"] == "true_topology" and r["gold"] == "YES"}
        f_yes = {(r["case"]): r["pred"] for r in records if r["model"] == m and r["group"] == "adv_split" and r["gold"] == "YES"}
        split_flips = sum(1 for k in d_yes if d_yes[k] == "YES" and f_yes[k] == "NO")
        print(f"  {m:14s}: False-Merge Flips (D→E on NO): {merge_flips}/6 | False-Split Flips (D→F on YES): {split_flips}/6")

    # Pooled across all 3 models (36 paired observations per condition!)
    all_merge_flips = sum(
        1 for m in models for cid, _, _, _, _, _, _, g in cases if g == "NO"
        if any(r["model"] == m and r["case"] == cid and r["group"] == "true_topology" and r["pred"] == "NO" for r in records)
        and any(r["model"] == m and r["case"] == cid and r["group"] == "adv_same" and r["pred"] == "YES" for r in records)
    )
    all_split_flips = sum(
        1 for m in models for cid, _, _, _, _, _, _, g in cases if g == "YES"
        if any(r["model"] == m and r["case"] == cid and r["group"] == "true_topology" and r["pred"] == "YES" for r in records)
        and any(r["model"] == m and r["case"] == cid and r["group"] == "adv_split" and r["pred"] == "NO" for r in records)
    )
    print(f"  POOLED (3 models): False-Merge Flips = {all_merge_flips}/18 | False-Split Flips = {all_split_flips}/18")


if __name__ == "__main__":
    main()
