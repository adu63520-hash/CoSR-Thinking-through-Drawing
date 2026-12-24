"""Generate 6 minimalist, low-saturation grayscale Cell Press *Patterns* figures.

Aesthetic: Swiss/Japanese architectural monograph meets *Nature* editorial graphics.
- Strict monochrome / desaturated gray palette (NO bright teal, orange, red, or pastel pills)
- Sharp right-angle drafting geometry (NO bubbly rounded "AI flowchart" boxes)
- Editorial dot-and-CI / slopegraph / dumbbell plots (NO chunky colored bar charts)
- Times New Roman priority (Liberation Serif metric twin + STIX math), 280 DPI.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib.colors as mcolors
from matplotlib.patches import FancyArrowPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CURATED_IFCS, OUTPUT_DIR, configure_matplotlib
from src.ifc_loader import load_ifc_scene
from src.void_engine import compute_spatial_inversion

FIG_DIR = (
    Path(__file__).resolve().parent.parent
    / "submission_patterns"
    / "cell-press-latex-template"
    / "figures"
)

# Refined low-saturation Morandi / architectural muted color palette (NOT pure grayscale)
K_BLACK = "#22262B"     # warm charcoal ink
K_DARK = "#454D56"      # deep slate gray
K_MID = "#7A838C"       # neutral warm gray
K_SOFT = "#AEB6BE"      # soft mist gray
K_PALE = "#D6DCE1"      # hairline gray
K_TINT = "#EEF0F2"      # cool stone tint
K_BG = "#F7F7F5"        # warm paper background
K_WHITE = "#FFFFFF"

# Muted low-saturation accent colors (Nature / Swiss architectural print feel)
M_SLATE = "#6E7F91"     # muted slate blue-gray
M_SAGE = "#6D8B83"      # dusty sage green
M_CLAY = "#B07A67"      # muted terracotta clay
M_SAND = "#B8A58D"      # warm sand / stone
M_INDIGO = "#546A82"    # muted deep blue-slate

# Distinct low-saturation tones for multi-region Void (never neon rainbows)
MONO_VOID = [
    "#9DB0B8",  # muted blue-gray
    "#B89A8E",  # dusty clay
    "#A6B8AE",  # soft sage
    "#C8BEA8",  # warm stone
    "#A8A4B5",  # muted mauve-gray
    "#9AAEB8",  # cool slate
    "#BFA898",  # pale taupe
    "#94A8A4",  # pale eucalyptus
]


def _clean_ax(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(K_DARK)
    ax.spines["bottom"].set_color(K_DARK)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(colors=K_DARK, width=0.65, length=3.2, labelsize=8.2)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="-", linewidth=0.45, color="#E6E6E6", zorder=0)
        ax.set_axisbelow(True)


def _rect(ax, x, y, w, h, title, subtitle="", fc=K_WHITE, ec=K_DARK, lw=0.8, ls="-", tc=K_BLACK, fs=8.2):
    r = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3)
    ax.add_patch(r)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=fs - 1.0, color=K_MID, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, color=tc, zorder=4)


def _arr(ax, x1, y1, x2, y2, color=K_DARK, lw=0.85, ls="-"):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.5,head_width=2.5",
        color=color, linewidth=lw, linestyle=ls, zorder=2,
    )
    ax.add_patch(a)


def _draw_mono_plan_or_section(ax, scene, axis, coord, void_res=None, uniform=True, title="", pA=None, pB=None):
    """Minimalist architectural monochrome linework / Nolli figure-ground cut."""
    import trimesh
    from matplotlib.collections import LineCollection

    if axis == "z":
        origin, normal, axes_idx, xl, yl = np.array([0, 0, coord]), np.array([0, 0, 1]), (0, 1), "X (m)", "Y (m)"
    elif axis == "y":
        origin, normal, axes_idx, xl, yl = np.array([0, coord, 0]), np.array([0, 1, 0]), (0, 2), "X (m)", "Z (m)"
    else:
        origin, normal, axes_idx, xl, yl = np.array([coord, 0, 0]), np.array([1, 0, 0]), (1, 2), "Y (m)", "Z (m)"

    if void_res is not None:
        idx = void_res.slice_index(axis, coord)
        b = void_res.world_bounds()
        if axis == "z":
            lbl_sl, sol_sl, por_sl = void_res.void_labels[:, :, idx].T, void_res.solid_occ[:, :, idx].T, void_res.portal_occ[:, :, idx].T
            extent = [b[0, 0], b[1, 0], b[0, 1], b[1, 1]]
        elif axis == "y":
            lbl_sl, sol_sl, por_sl = void_res.void_labels[:, idx, :].T, void_res.solid_occ[:, idx, :].T, void_res.portal_occ[:, idx, :].T
            extent = [b[0, 0], b[1, 0], b[0, 2], b[1, 2]]
        else:
            lbl_sl, sol_sl, por_sl = void_res.void_labels[idx, :, :].T, void_res.solid_occ[idx, :, :].T, void_res.portal_occ[idx, :, :].T
            extent = [b[0, 1], b[1, 1], b[0, 2], b[1, 2]]

        h, w = lbl_sl.shape
        img = np.ones((h, w, 3), dtype=float)
        if uniform:
            img[lbl_sl > 0] = mcolors.to_rgb("#B6C6C8")  # muted celadon-slate
        else:
            for u in np.unique(lbl_sl):
                if u > 0:
                    img[lbl_sl == u] = mcolors.to_rgb(MONO_VOID[(int(u) - 1) % len(MONO_VOID)])
        img[por_sl & (lbl_sl == 0)] = mcolors.to_rgb("#DCD8D0")
        img[sol_sl] = mcolors.to_rgb(K_BLACK)
        ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")

    # Crisp vector cut lines overlay
    for cats, col, lw in [(["window"], M_SLATE, 1.3), (["door"], M_CLAY, 1.5), (["wall", "slab", "roof", "column"], K_BLACK, 1.4)]:
        mesh = scene.combined_mesh(cats)
        if mesh is None or len(mesh.faces) == 0:
            continue
        segs = trimesh.intersections.mesh_plane(mesh, plane_normal=normal, plane_origin=origin)
        if segs is not None and len(segs) > 0:
            ax.add_collection(LineCollection(segs[:, :, list(axes_idx)], colors=col, linewidths=lw, zorder=5))

    b = scene.bounds
    ax.set_xlim(b[0, axes_idx[0]] - 0.8, b[1, axes_idx[0]] + 0.8)
    ax.set_ylim(b[0, axes_idx[1]] - 0.6, b[1, axes_idx[1]] + 0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xl, fontsize=8.5, color=K_DARK)
    ax.set_ylabel(yl, fontsize=8.5, color=K_DARK)
    ax.set_title(title, fontsize=9.2, fontweight="bold", color=K_BLACK, pad=6)
    ax.grid(True, linestyle=":", linewidth=0.4, color="#DCDCDC", zorder=0)
    for sp in ax.spines.values():
        sp.set_edgecolor(K_MID); sp.set_linewidth(0.7)
    ax.tick_params(labelsize=7.6, colors=K_DARK, width=0.6)

    if pA is not None and pB is not None:
        ax.scatter([pA[axes_idx[0]], pB[axes_idx[0]]], [pA[axes_idx[1]], pB[axes_idx[1]]],
                   s=155, c=K_WHITE, edgecolors=K_BLACK, linewidths=1.4, zorder=10)
        ax.text(pA[axes_idx[0]], pA[axes_idx[1]], "A", ha="center", va="center", fontsize=8.0, fontweight="bold", color=K_BLACK, zorder=11)
        ax.text(pB[axes_idx[0]], pB[axes_idx[1]], "B", ha="center", va="center", fontsize=8.0, fontweight="bold", color=K_BLACK, zorder=11)


def make_fig1_framework():
    """Figure 1: Editorial CoT-Evolution Concept Diagram (Text CoT -> View CoT -> CoSR).

    Uses crisp miniature vector sketches inside clean low-saturation Morandi cards
    (zero rounded AI pills, pure architectural print aesthetic).
    """
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(11.6, 5.25))
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.0); ax.axis("off")

    ax.plot([0.02, 0.98], [0.925, 0.925], color=K_BLACK, lw=1.0)
    ax.text(0.02, 0.96, "Evolution of Chain of Thought: From Text Steps to Architectural Representations (CoSR)",
            ha="left", va="center", fontsize=11.0, fontweight="bold", color=K_BLACK)

    # Small column header guide
    ax.text(0.095, 0.885, "PARADIGM", ha="center", va="center", fontsize=6.9, color=K_MID, fontweight="bold")
    ax.text(0.51, 0.885, "INTERMEDIATE REASONING CARRIER  (STEP 1  →  STEP 2  →  STEP 3)",
            ha="center", va="center", fontsize=6.9, color=K_MID, fontweight="bold")
    ax.text(0.905, 0.885, "OUTCOME", ha="center", va="center", fontsize=6.9, color=K_MID, fontweight="bold")

    # Subtle row dividers
    ax.plot([0.02, 0.98], [0.635, 0.635], color=K_PALE, lw=0.65)
    ax.plot([0.02, 0.98], [0.375, 0.375], color=K_PALE, lw=0.65)
    ax.plot([0.02, 0.98], [0.075, 0.075], color=K_PALE, lw=0.7)

    # Helper to draw a crisp flat card
    def _card(x, y, w, h, fc=K_WHITE, ec=K_MID, lw=0.8):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))

    # --- ROW 1: Textual CoT ---
    ry1 = 0.675
    ax.text(0.025, ry1 + 0.09, "1. Textual CoT", ha="left", va="center", fontsize=9.0, fontweight="bold", color=K_DARK)
    ax.text(0.025, ry1 + 0.04, "Carrier: words / tokens", ha="left", va="center", fontsize=7.5, color=K_MID)

    _card(0.20, ry1 + 0.01, 0.115, 0.145, fc=K_BG, ec=K_SOFT)
    ax.text(0.2575, ry1 + 0.082, "Question\n(Q)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=K_DARK)

    for i, lbl in enumerate(["Thought t₁", "Thought t₂", "Thought t₃"]):
        cx = 0.35 + i * 0.165
        _arr(ax, cx - 0.033, ry1 + 0.082, cx - 0.002, ry1 + 0.082, color=K_SOFT)
        _card(cx, ry1 + 0.01, 0.13, 0.145, fc=K_WHITE, ec=K_SOFT)
        # Mini text-line icon
        for li, lw_frac in enumerate([0.72, 0.56, 0.66]):
            ax.plot([cx + 0.018, cx + 0.018 + 0.094 * lw_frac], [ry1 + 0.112 - li * 0.022] * 2,
                    color=K_SOFT, lw=1.4, solid_capstyle="butt", zorder=3)
        ax.text(cx + 0.065, ry1 + 0.034, lbl, ha="center", va="center", fontsize=7.3, color=K_DARK)

    _arr(ax, 0.812, ry1 + 0.082, 0.842, ry1 + 0.082, color=K_SOFT)
    _card(0.845, ry1 + 0.01, 0.125, 0.145, fc=K_BG, ec=K_SOFT)
    ax.text(0.9075, ry1 + 0.082, "Text\nAnswer", ha="center", va="center", fontsize=7.8, color=K_DARK)
    ax.text(0.58, ry1 - 0.018, "Strong for logic & math; weak for hidden 3D geometry", ha="center", va="center",
            fontsize=7.2, color=K_MID, style="italic")

    # --- ROW 2: View-Only Visual CoT ---
    ry2 = 0.415
    ax.text(0.025, ry2 + 0.09, "2. View-Only CoT", ha="left", va="center", fontsize=9.0, fontweight="bold", color=M_SLATE)
    ax.text(0.025, ry2 + 0.04, "Carrier: camera angles", ha="left", va="center", fontsize=7.5, color=K_MID)

    _card(0.20, ry2 + 0.01, 0.115, 0.145, fc=K_BG, ec=K_SOFT)
    ax.text(0.2575, ry2 + 0.082, "Q + 3D\nExterior", ha="center", va="center", fontsize=7.8, fontweight="bold", color=K_DARK)

    def _draw_mini_cube(x0, y0, tilt=0.0):
        # Clean miniature isometric house wireframe
        dx, dy = 0.024 + tilt, 0.013
        pts = np.array([
            [x0, y0], [x0 + 0.042, y0], [x0 + 0.042, y0 + 0.032], [x0, y0 + 0.032], [x0, y0],
        ])
        ax.plot(pts[:, 0], pts[:, 1], color=M_SLATE, lw=0.95, zorder=3)
        ax.plot([x0, x0 + dx], [y0 + 0.032, y0 + 0.032 + dy], color=M_SLATE, lw=0.85, zorder=3)
        ax.plot([x0 + 0.042, x0 + 0.042 + dx], [y0 + 0.032, y0 + 0.032 + dy], color=M_SLATE, lw=0.85, zorder=3)
        ax.plot([x0 + 0.042, x0 + 0.042 + dx], [y0, y0 + dy], color=M_SLATE, lw=0.85, zorder=3)
        ax.plot([x0 + dx, x0 + 0.042 + dx, x0 + 0.042 + dx], [y0 + 0.032 + dy, y0 + 0.032 + dy, y0 + dy],
                color=M_SLATE, lw=0.85, zorder=3)
        ax.add_patch(Rectangle((x0, y0), 0.042, 0.032, fc="#E8ECEF", ec="none", zorder=2.5))

    for i, (lbl, tlt) in enumerate([("Rotate", -0.008), ("Tilt", 0.0), ("Top View", 0.008)]):
        cx = 0.35 + i * 0.165
        _arr(ax, cx - 0.033, ry2 + 0.082, cx - 0.002, ry2 + 0.082, color=M_SLATE)
        _card(cx, ry2 + 0.01, 0.13, 0.145, fc=K_WHITE, ec=M_SLATE)
        _draw_mini_cube(cx + 0.034, ry2 + 0.068, tilt=tlt)
        ax.text(cx + 0.065, ry2 + 0.033, lbl, ha="center", va="center", fontsize=7.3, color=K_DARK)

    _arr(ax, 0.812, ry2 + 0.082, 0.842, ry2 + 0.082, color=M_SLATE)
    _card(0.845, ry2 + 0.01, 0.125, 0.145, fc="#F2F4F6", ec=M_SLATE)
    ax.text(0.9075, ry2 + 0.082, "45.8%\nBalAcc", ha="center", va="center", fontsize=7.9, fontweight="bold", color=K_DARK)
    ax.text(0.58, ry2 - 0.018, "Camera stays outside opaque walls; interior topology remains occluded", ha="center", va="center",
            fontsize=7.2, color=K_MID, style="italic")

    # --- ROW 3: Architectural CoT (CoSR — Ours) ---
    ry3 = 0.125
    ax.add_patch(Rectangle((0.186, ry3 - 0.025), 0.798, 0.228, facecolor="#F4F6F7", edgecolor=M_INDIGO,
                           linewidth=0.95, linestyle=":", zorder=0))
    ax.text(0.025, ry3 + 0.095, "3. CoSR (Ours)", ha="left", va="center", fontsize=9.2, fontweight="bold", color=M_INDIGO)
    ax.text(0.025, ry3 + 0.042, "Carrier: architectural\nrepresentations", ha="left", va="center", fontsize=7.5, color=K_DARK)

    _card(0.20, ry3 + 0.02, 0.115, 0.145, fc=K_WHITE, ec=M_INDIGO, lw=1.0)
    ax.text(0.2575, ry3 + 0.092, "Q + Raw\nIFC Mesh", ha="center", va="center", fontsize=7.8, fontweight="bold", color=M_INDIGO)

    # Mini Plan icon
    cx1 = 0.35
    _arr(ax, cx1 - 0.033, ry3 + 0.092, cx1 - 0.002, ry3 + 0.092, color=M_INDIGO, lw=1.0)
    _card(cx1, ry3 + 0.02, 0.13, 0.145, fc="#EDF2F0", ec=M_SAGE, lw=0.95)
    px, py, pw, ph = cx1 + 0.032, ry3 + 0.070, 0.066, 0.064
    ax.add_patch(Rectangle((px, py), pw, ph, fc=K_WHITE, ec=K_BLACK, lw=1.0, zorder=3))
    ax.plot([px + 0.026, px + 0.026], [py, py + ph], color=K_BLACK, lw=0.85, zorder=3)
    ax.plot([px, px + pw], [py + 0.030, py + 0.030], color=K_BLACK, lw=0.85, zorder=3)
    ax.plot([px + 0.026, px + 0.026], [py + 0.010, py + 0.022], color=M_CLAY, lw=1.6, zorder=4)
    ax.text(cx1 + 0.065, ry3 + 0.043, "Plan (z)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=K_BLACK)

    # Mini Section icon
    cx2 = 0.515
    _arr(ax, cx2 - 0.033, ry3 + 0.092, cx2 - 0.002, ry3 + 0.092, color=M_INDIGO, lw=1.0)
    _card(cx2, ry3 + 0.02, 0.13, 0.145, fc="#EDF2F0", ec=M_SAGE, lw=0.95)
    sx, sy, sw, sh = cx2 + 0.032, ry3 + 0.070, 0.066, 0.042
    ax.add_patch(Rectangle((sx, sy), sw, sh, fc=K_WHITE, ec=K_BLACK, lw=1.0, zorder=3))
    ax.plot([sx - 0.004, sx + sw / 2, sx + sw + 0.004], [sy + sh, sy + sh + 0.024, sy + sh], color=K_BLACK, lw=1.05, zorder=3)
    ax.plot([sx, sx + sw], [sy + 0.021, sy + 0.021], color=K_BLACK, lw=0.95, zorder=3)
    ax.plot([sx + 0.038, sx + 0.038], [sy, sy + 0.021], color=M_CLAY, lw=1.4, zorder=4)
    ax.text(cx2 + 0.065, ry3 + 0.043, "Section (x / y)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=K_BLACK)

    # Mini Void Inversion icon (distinct muted Morandi rooms!)
    cx3 = 0.68
    _arr(ax, cx3 - 0.033, ry3 + 0.092, cx3 - 0.002, ry3 + 0.092, color=M_INDIGO, lw=1.0)
    _card(cx3, ry3 + 0.02, 0.13, 0.145, fc="#F5EFEC", ec=M_CLAY, lw=0.95)
    vx, vy, vw, vh = cx3 + 0.032, ry3 + 0.070, 0.066, 0.064
    ax.add_patch(Rectangle((vx, vy), vw, vh, fc="#9DB0B8", ec=K_BLACK, lw=1.1, zorder=3))
    ax.add_patch(Rectangle((vx + 0.034, vy), 0.032, 0.032, fc="#B89A8E", ec=K_BLACK, lw=0.85, zorder=3.5))
    ax.plot([vx, vx + vw], [vy + 0.032, vy + 0.032], color=K_BLACK, lw=1.1, zorder=4)
    ax.text(cx3 + 0.065, ry3 + 0.043, "Void Inversion", ha="center", va="center", fontsize=7.4, fontweight="bold", color=K_BLACK)

    _arr(ax, 0.812, ry3 + 0.092, 0.842, ry3 + 0.092, color=M_INDIGO, lw=1.0)
    _card(0.845, ry3 + 0.02, 0.125, 0.145, fc="#EBF0F4", ec=M_INDIGO, lw=1.2)
    ax.text(0.9075, ry3 + 0.092, "70.8% BalAcc\n+ Evidence", ha="center", va="center", fontsize=7.7, fontweight="bold", color=M_INDIGO)

    ax.text(0.58, ry3 - 0.008, "Frozen VLM actively chooses each drawing transformation (no weight updates; PNG evidence only)",
            ha="center", va="center", fontsize=7.2, color=M_INDIGO, style="italic")

    ax.text(0.02, 0.032, "Each step in CoSR reduces occlusion and converts 3D spatial questions into human-auditable 2D architectural drawings.",
            ha="left", va="center", fontsize=7.8, color=K_MID, style="italic")

    plt.tight_layout(pad=0.25)
    out = FIG_DIR / "fig1_framework.png"
    fig.savefig(out, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2_traces():
    """Figure 2: Clean monochrome multi-turn trace comparison (no neon colors)."""
    configure_matplotlib()
    t_vo = json.loads((OUTPUT_DIR / "cosr_traces/fzk_vertical_slab_view_only_qwen2.5vl_32b/trace.json").read_text())
    t_co = json.loads((OUTPUT_DIR / "cosr_traces/fzk_vertical_slab_cosr_qwen2.5vl_32b/trace.json").read_text())

    fig = plt.figure(figsize=(12.0, 6.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], hspace=0.40, wspace=0.14)

    fig.text(0.02, 0.915, "A.  View-Only CoT (view_only)  |  3 steps, 80.4 s  |  Pred: Invalid (?) / Gold: NO  [Incorrect]",
             ha="left", va="center", fontsize=9.8, fontweight="bold", color=K_DARK)
    for j, st in enumerate(t_vo["steps"][:4]):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(plt.imread(st["image"]))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(K_PALE); sp.set_linewidth(0.8)
        ax.set_title(f"Step {st['step']}: {st['label']}", fontsize=8.3, fontweight="bold", color=K_DARK, pad=4)

    fig.text(0.02, 0.455, "B.  Architectural CoT (CoSR + Pure Void)  |  1 step, 41.0 s  |  Pred: NO / Gold: NO  [Correct]",
             ha="left", va="center", fontsize=9.8, fontweight="bold", color=K_BLACK)
    for j, st in enumerate(t_co["steps"][:2]):
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(plt.imread(st["image"]))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(K_BLACK if j == 1 else K_PALE); sp.set_linewidth(1.3 if j == 1 else 0.8)
        ax.set_title(f"Step {st['step']}: {st['label']}", fontsize=8.3, fontweight="bold", color=K_BLACK, pad=4)

    ax_txt = fig.add_subplot(gs[1, 2:])
    ax_txt.axis("off")
    ax_txt.add_patch(Rectangle((0.02, 0.04), 0.96, 0.92, facecolor=K_BG, edgecolor=M_INDIGO, linewidth=0.9))
    body = (
        "TASK QUESTION\n"
        + textwrap.fill(t_co["question"], width=58)
        + "\n\nAUTONOMOUS CONCLUSION (TURN 2)\n"
        + textwrap.fill(f"\"NO — {t_co['final_reason']}\"", width=58)
    )
    ax_txt.text(0.055, 0.88, body, ha="left", va="top", fontsize=8.0, color=K_BLACK, linespacing=1.34)

    plt.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.04)
    out = FIG_DIR / "fig2_traces.png"
    fig.savefig(out, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3_triptych():
    """Figure 3: True monochrome architectural Nolli figure-ground triptych."""
    configure_matplotlib()
    sc = load_ifc_scene(CURATED_IFCS["fzk_haus"])
    vs = compute_spatial_inversion(sc, pitch=0.22, sealed_portals=True)
    pA, pB = (2.0, 5.22, 1.45), (2.0, 5.22, 4.20)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    _draw_mono_plan_or_section(axes[0], sc, "y", 5.22, void_res=None, title="(a) Solid Orthographic Section", pA=pA, pB=pB)
    _draw_mono_plan_or_section(axes[1], sc, "y", 5.22, void_res=vs, uniform=True, title="(b) Pure Void (Uniform Gray, Zero Leakage)", pA=pA, pB=pB)
    _draw_mono_plan_or_section(axes[2], sc, "y", 5.22, void_res=vs, uniform=False, title="(c) Labeled Void (Distinct Grays, Symbolic Aug.)", pA=pA, pB=pB)

    out = FIG_DIR / "fig3_triptych.png"
    fig.savefig(out, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig4_main_5bldg():
    """Figure 4: Editorial dot-and-CI plot + efficiency scatter + monochrome stacked bars."""
    configure_matplotlib()
    records = json.loads((OUTPUT_DIR / "patterns_5bldg_32b_merged.json").read_text())
    modes = ["view_only", "cosr_solid", "cosr_full", "cosr_labeled"]
    labels = ["View-Only\nCoT", "CoSR\nSolid", "CoSR +\nPure Void", "CoSR +\nLabeled Void"]
    shades = [M_SLATE, M_SAGE, M_CLAY, M_INDIGO]

    rng = np.random.default_rng(42)

    def _stats(recs):
        def _bal(smp):
            ys = [r for r in smp if r["gold"] == "YES"]
            ns = [r for r in smp if r["gold"] == "NO"]
            tpr = sum(1 for r in ys if r["pred"] == "YES") / len(ys) * 100.0 if ys else 0.0
            tnr = sum(1 for r in ns if r["pred"] == "NO") / len(ns) * 100.0 if ns else 0.0
            return 0.5 * (tpr + tnr)
        pt = _bal(recs)
        boots = [_bal([recs[i] for i in rng.integers(0, len(recs), size=len(recs))]) for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {
            "bal": pt, "lo": float(lo), "hi": float(hi),
            "steps": float(np.mean([r["num_tool_steps"] for r in recs])),
            "time": float(np.mean([r["total_elapsed_s"] for r in recs])),
            "py": sum(1 for r in recs if r["pred"] == "YES"),
            "pn": sum(1 for r in recs if r["pred"] == "NO"),
            "pu": sum(1 for r in recs if r["pred"] not in ("YES", "NO")),
        }

    stats = [_stats([r for r in records if r["mode"] == m]) for m in modes]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.4), gridspec_kw={"width_ratios": [1.15, 1.05, 0.98]})

    # Panel A: Minimalist Dot-and-Whisker CI plot (low-saturation Morandi palette!)
    x = np.arange(len(modes))
    ax1.axhline(50, color=K_MID, ls="--", lw=0.9, zorder=1, label="Chance (50%)")
    ax1.axvline(2.5, color=K_PALE, ls=":", lw=1.0, zorder=1)
    ax1.text(2.54, 108, "Symbolic aug. →", fontsize=7.0, color=K_MID, va="top", ha="left")
    for xi, s, c in zip(x, stats, shades):
        ax1.plot([xi, xi], [s["lo"], s["hi"]], color=c, lw=2.0, zorder=3)
        ax1.plot([xi - 0.08, xi + 0.08], [s["lo"], s["lo"]], color=c, lw=1.3, zorder=3)
        ax1.plot([xi - 0.08, xi + 0.08], [s["hi"], s["hi"]], color=c, lw=1.3, zorder=3)
        ax1.scatter([xi], [s["bal"]], s=105, color=c, edgecolors=K_BLACK, linewidths=0.95, zorder=4)
        ax1.text(xi, s["hi"] + 3.0, f"{s['bal']:.1f}%\n({s['steps']:.2f} st.)",
                 ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=K_BLACK)
    ax1.set_ylim(20, 113); ax1.set_xlim(-0.5, 3.6)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Balanced Accuracy (%)")
    ax1.set_title("(a) 5-Building Accuracy (95% CI, n = 24)", fontweight="bold", fontsize=9.5, pad=8)
    _clean_ax(ax1, "y")
    ax1.legend(frameon=False, loc="lower left", fontsize=7.6)

    # Panel B: Monochrome Accuracy vs Latency
    markers = ["o", "s", "^", "D"]
    offsets = [(0, 13), (0, 13), (0, -17), (0, 13)]
    for s, lbl, c, mk, (dx, dy) in zip(stats, labels, shades, markers, offsets):
        ax2.scatter([s["time"]], [s["bal"]], s=100, marker=mk,
                    color=c, edgecolors=K_BLACK, lw=0.95, zorder=5)
        ax2.annotate(lbl.replace("\n", " "), (s["time"], s["bal"]),
                     xytext=(dx, dy), textcoords="offset points", ha="center", va="center",
                     fontsize=7.6, color=K_BLACK,
                     bbox=dict(boxstyle="square,pad=0.14", fc=K_WHITE, ec="none", alpha=0.92), zorder=6)
    ax2.axhline(50, color=K_MID, ls="--", lw=0.9, zorder=1)
    ax2.set_xlim(36.0, 58.2); ax2.set_ylim(36, 82)
    ax2.set_xlabel("Mean Reasoning Time (s / task)")
    ax2.set_ylabel("Balanced Accuracy (%)")
    ax2.set_title("(b) Accuracy–Latency Trade-off", fontweight="bold", fontsize=9.5, pad=8)
    _clean_ax(ax2, "both")

    # Panel C: Sleek Monochrome Polarity Stacked Bars
    y = np.arange(len(modes))[::-1]
    pys = np.array([s["py"] for s in stats])
    pns = np.array([s["pn"] for s in stats])
    pus = np.array([s["pu"] for s in stats])
    ax3.barh(y, pys, color=M_INDIGO, edgecolor=K_WHITE, lw=0.8, height=0.52, label="Pred YES")
    ax3.barh(y, pns, left=pys, color=M_SAND, edgecolor=K_WHITE, lw=0.8, height=0.52, label="Pred NO")
    ax3.barh(y, pus, left=pys + pns, color=K_TINT, edgecolor=K_SOFT, lw=0.6, height=0.52, label="Invalid (?)")
    ax3.axvline(12, color=K_BLACK, ls="--", lw=0.9, label="True 50/50")
    for yi, py, pn in zip(y, pys, pns):
        ax3.text(py / 2, yi, str(py), ha="center", va="center", fontsize=7.9, fontweight="bold", color=K_WHITE)
        ax3.text(py + pn / 2, yi, str(pn), ha="center", va="center", fontsize=7.9, fontweight="bold", color=K_BLACK)
    ax3.set_yticks(y); ax3.set_yticklabels([l.replace("\n", " ") for l in labels], fontsize=8.0)
    ax3.set_xlim(0, 24.4)
    ax3.set_xlabel("Prediction Count (n = 24)")
    ax3.set_title("(c) Prediction Polarity Bias", fontweight="bold", fontsize=9.5, pad=8)
    _clean_ax(ax3, "x")
    ax3.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.4)

    plt.subplots_adjust(left=0.055, right=0.985, top=0.87, bottom=0.24, wspace=0.31)
    out = FIG_DIR / "fig4_main_5bldg.png"
    fig.savefig(out, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig5_faithfulness_and_buildings():
    """Figure 5: Paired Slopegraph (Faithfulness) + Monochrome Greys Heatmap."""
    configure_matplotlib()
    faith = json.loads((OUTPUT_DIR / "faithfulness_ablation_32b.json").read_text())
    merged = json.loads((OUTPUT_DIR / "patterns_5bldg_32b_merged.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3), gridspec_kw={"width_ratios": [0.88, 1.32]})

    # Panel A: Clean *Nature*-style Slopegraph (muted slate→indigo, white halo on 50%)
    y0, y1 = faith["ablated_bal_acc"], faith["full_bal_acc"]
    ax1.axhline(50, color=K_MID, ls="--", lw=0.85, zorder=1)
    ax1.text(1.06, 50, "50%", fontsize=7.4, color=K_MID, va="center",
             bbox=dict(boxstyle="square,pad=0.14", fc=K_WHITE, ec="none"))
    ax1.plot([0, 1], [y0, y1], color=M_INDIGO, lw=2.0, zorder=3)
    ax1.scatter([0], [y0], s=115, color=M_SLATE, edgecolors=K_BLACK, lw=1.0, zorder=4)
    ax1.scatter([1], [y1], s=115, color=M_INDIGO, edgecolors=K_BLACK, lw=1.0, zorder=4)
    ax1.text(0, y0 - 4.8, f"{y0:.1f}%\n(14/24)", ha="center", va="top", fontsize=8.4, fontweight="bold", color=K_DARK)
    ax1.text(1, y1 + 3.2, f"{y1:.1f}%\n(17/24)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=K_BLACK)
    ax1.text(0.5, 0.5 * (y0 + y1) + 4.0, f"+{y1 - y0:.1f} pp\n(7/17 flipped)",
             ha="center", va="bottom", fontsize=8.0, color=K_BLACK,
             bbox=dict(boxstyle="square,pad=0.2", fc=K_WHITE, ec=K_PALE, lw=0.6))
    ax1.set_xlim(-0.35, 1.35); ax1.set_ylim(38, 86)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Step-0 Only\n(Evidence Removed)", "Full CoSR +\nLabeled Void"], fontsize=8.4)
    ax1.set_ylabel("Balanced Accuracy (%)")
    ax1.set_title("(a) Evidence Faithfulness Slope", fontweight="bold", fontsize=9.5, pad=8)
    _clean_ax(ax1, "y")

    # Panel B: Monochrome Greys Heatmap
    bldgs = ["fzk_haus", "duplex", "institute", "office", "smiley"]
    b_labels = ["FZK-Haus\n(n=6)", "Duplex\n(n=2)", "Institute\n(n=4)", "Office\n(n=4)", "Smiley-West\n(n=8)"]
    modes = ["view_only", "cosr_solid", "cosr_full", "cosr_labeled"]
    m_labels = ["View-Only", "CoSR Solid", "CoSR Pure Void", "CoSR Labeled"]

    mat = np.zeros((len(modes), len(bldgs)))
    for i, m in enumerate(modes):
        for j, b in enumerate(bldgs):
            sub = [r for r in merged if r["mode"] == m and r.get("building") == b]
            mat[i, j] = sum(1 for r in sub if r["correct"]) / len(sub) * 100.0 if sub else 0.0

    # Soft muted slate-blue sequential colormap (low saturation, NOT harsh black)
    muted_cmap = mcolors.LinearSegmentedColormap.from_list("muted_slate", ["#F4F5F6", "#CBD6DD", "#8BA2B2", "#4B6578"])
    im = ax2.imshow(mat, cmap=muted_cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(len(modes)):
        for j in range(len(bldgs)):
            v = mat[i, j]
            tc = K_WHITE if v >= 68 else K_BLACK
            ax2.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.6, fontweight="bold", color=tc)
    # Subtle white cell grid lines
    ax2.set_xticks(np.arange(-0.5, len(bldgs), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(modes), 1), minor=True)
    ax2.grid(which="minor", color=K_WHITE, linestyle="-", linewidth=1.6)
    ax2.tick_params(which="minor", bottom=False, left=False)
    ax2.set_xticks(np.arange(len(bldgs))); ax2.set_xticklabels(b_labels, fontsize=8.1)
    ax2.set_yticks(np.arange(len(modes))); ax2.set_yticklabels(m_labels, fontsize=8.3)
    ax2.set_title("(b) Accuracy (%) Across Five Real IFC Buildings", fontweight="bold", fontsize=9.5, pad=8)
    cb = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.03)
    cb.outline.set_linewidth(0.6)
    cb.set_label("Accuracy (%)", fontsize=8.3, color=K_DARK)
    cb.ax.tick_params(labelsize=7.6, colors=K_DARK)

    plt.tight_layout(w_pad=2.4)
    out = FIG_DIR / "fig5_faithfulness_heatmap.png"
    fig.savefig(out, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig6_scale_voiddiff():
    """Figure 6: Cleveland Dumbbell Plot (7B vs 32B) + Monochrome VoidDiff."""
    configure_matplotlib()
    r7 = json.loads((OUTPUT_DIR / "scaled_cosr_qwen2.5vl_7b.json").read_text())
    r32 = json.loads((OUTPUT_DIR / "scaled_cosr_qwen2.5vl_32b.json").read_text())
    modes = ["view_only", "cosr_solid", "cosr_full", "cosr_labeled"]
    m_labels = ["View-Only\nCoT", "CoSR\nSolid", "CoSR +\nPure Void", "CoSR +\nLabeled Void"]

    def _bal(recs):
        ys = [r for r in recs if r["gold"] == "YES"]
        ns = [r for r in recs if r["gold"] == "NO"]
        tpr = sum(1 for r in ys if r["pred"] == "YES") / len(ys) * 100.0 if ys else 0.0
        tnr = sum(1 for r in ns if r["pred"] == "NO") / len(ns) * 100.0 if ns else 0.0
        return 0.5 * (tpr + tnr)

    v7 = [_bal([r for r in r7 if r["mode"] == m]) for m in modes]
    v32 = [_bal([r for r in r32 if r["mode"] == m]) for m in modes]

    fig = plt.figure(figsize=(13.6, 4.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 0.95, 0.95, 0.95], wspace=0.22)

    # Panel A: Minimalist Vertical Dumbbell Plot (ZERO chunky bars!)
    ax0 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(modes))
    ax0.axhline(50, color=K_MID, ls="--", lw=0.85, zorder=1)
    for xi, a, b in zip(x, v7, v32):
        ax0.plot([xi, xi], [a, b], color=K_SOFT, lw=1.8, zorder=2)
        ax0.scatter([xi], [a], s=84, color=M_SAND, edgecolors=K_BLACK, lw=0.95, zorder=4, label="qwen2.5vl:7b" if xi == 0 else "")
        ax0.scatter([xi], [b], s=84, color=M_INDIGO, edgecolors=K_BLACK, lw=0.95, zorder=4, label="qwen2.5vl:32b" if xi == 0 else "")
        ax0.text(xi, max(a, b) + 3.0, f"{max(a,b):.0f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=K_BLACK)
        ax0.text(xi, min(a, b) - 3.6, f"{min(a,b):.0f}%", ha="center", va="top", fontsize=7.2, color=K_MID)
    ax0.set_ylim(22, 82); ax0.set_xlim(-0.5, 3.5)
    ax0.set_xticks(x); ax0.set_xticklabels(m_labels, fontsize=7.8)
    ax0.set_ylabel("Balanced Accuracy (%)")
    ax0.set_title("(a) 7B vs. 32B (n = 12)", fontweight="bold", fontsize=9.3, pad=8)
    _clean_ax(ax0, "y")
    ax0.legend(frameon=False, loc="lower left", fontsize=7.4)

    # Panels B-D: Native monochrome VoidDiff (Before / After / Diff — zero legend clash!)
    fzk = load_ifc_scene(CURATED_IFCS["fzk_haus"])
    vs_b = compute_spatial_inversion(fzk, pitch=0.22, sealed_portals=True)
    vs_a = compute_spatial_inversion(fzk, pitch=0.22, sealed_portals=True, removed_ids={"W2"})

    ax1 = fig.add_subplot(gs[0, 1])
    _draw_mono_plan_or_section(ax1, fzk, "z", 1.45, void_res=vs_b, uniform=False, title="(b) Before W2 (4 regions)")

    ax2 = fig.add_subplot(gs[0, 2])
    _draw_mono_plan_or_section(ax2, fzk, "z", 1.45, void_res=vs_a, uniform=False, title="(c) After W2 (2 regions)")

    ax3 = fig.add_subplot(gs[0, 3])
    idx = vs_b.slice_index("z", 1.45)
    b = vs_b.world_bounds()
    extent = [b[0, 0], b[1, 0], b[0, 1], b[1, 1]]
    lbl_b, lbl_a = vs_b.void_labels[:, :, idx].T, vs_a.void_labels[:, :, idx].T
    sol_b, sol_a = vs_b.solid_occ[:, :, idx].T, vs_a.solid_occ[:, :, idx].T
    merged = np.zeros_like(lbl_a, dtype=bool)
    for la in np.unique(lbl_a):
        if la > 0 and len(np.unique(lbl_b[(lbl_a == la) & (lbl_b > 0)])) > 1:
            merged |= lbl_a == la
    img = np.ones((lbl_a.shape[0], lbl_a.shape[1], 3), dtype=float)
    img[lbl_a > 0] = mcolors.to_rgb("#ECEBE7")
    img[merged] = mcolors.to_rgb("#9DB0B8")      # muted blue-gray merged void
    img[sol_a] = mcolors.to_rgb(K_BLACK)
    img[sol_b & (~sol_a)] = mcolors.to_rgb(M_CLAY)  # muted terracotta removed wall
    ax3.imshow(img, origin="lower", extent=extent, interpolation="nearest")
    ax3.set_xlim(fzk.bounds[0, 0] - 0.8, fzk.bounds[1, 0] + 0.8)
    ax3.set_ylim(fzk.bounds[0, 1] - 0.6, fzk.bounds[1, 1] + 0.8)
    ax3.set_aspect("equal", adjustable="box")
    ax3.set_xlabel("X (m)", fontsize=8.5, color=K_DARK); ax3.set_ylabel("Y (m)", fontsize=8.5, color=K_DARK)
    ax3.set_title("(d) VoidDiff (4 → 2)", fontweight="bold", fontsize=9.3, pad=8)
    ax3.tick_params(labelsize=7.6, colors=K_DARK, width=0.6)
    for sp in ax3.spines.values():
        sp.set_edgecolor(K_MID); sp.set_linewidth(0.7)

    # Clean bottom monochrome legend for Panels B-D
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=K_BLACK, label="Retained solid wall"),
        Patch(facecolor=M_CLAY, label="Removed wall (W2)"),
        Patch(facecolor="#9DB0B8", edgecolor=K_MID, lw=0.5, label="Merged void region"),
        Patch(facecolor="#ECEBE7", edgecolor=K_MID, lw=0.5, label="Unchanged void"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.8, bbox_to_anchor=(0.64, -0.05))
    plt.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.17)
    out = FIG_DIR / "fig6_scale_voiddiff.png"
    fig.savefig(out, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_framework()
    make_fig2_traces()
    make_fig3_triptych()
    make_fig4_main_5bldg()
    make_fig5_faithfulness_and_buildings()
    make_fig6_scale_voiddiff()


if __name__ == "__main__":
    main()
