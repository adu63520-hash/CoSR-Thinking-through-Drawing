"""Generate individual CoSR evidence views and a VoidDiff counterfactual board."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import COLORS, OUTPUT_DIR, VOID_PALETTE, configure_matplotlib, CURATED_IFCS
from src.ifc_loader import load_ifc_scene
from src.renderer import (
    draw_axonometric_on_ax,
    draw_plan_on_ax,
    draw_section_on_ax,
    draw_void_axon_on_ax,
    draw_void_section_on_ax,
)
from src.void_engine import compute_spatial_inversion


VIEWS_DIR = OUTPUT_DIR / "views"


def _save_single(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_counterfactual_void_diff(
    scene,
    wall_id: str = "W2",
    pitch: float = 0.22,
    plan_z: float = 1.45,
    out_path: Path | None = None,
) -> Path:
    """Render a 1x3 Before / After / Void-Diff counterfactual comparison board."""
    out = out_path or (OUTPUT_DIR / f"mvp_{scene.name}_void_diff_{wall_id}.png")
    vs_before = compute_spatial_inversion(scene, pitch=pitch, sealed_portals=True)
    vs_after = compute_spatial_inversion(scene, pitch=pitch, sealed_portals=True, removed_ids={wall_id})

    idx = vs_before.slice_index("z", plan_z)
    b = vs_before.world_bounds()
    extent = [b[0, 0], b[1, 0], b[0, 1], b[1, 1]]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9))
    fig.suptitle(
        f"Counterfactual Spatial Inversion — Virtual Removal of Wall {wall_id} ({scene.name})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    draw_void_section_on_ax(
        axes[0],
        scene,
        vs_before,
        axis="z",
        coord=plan_z,
        title=f"(a) Before Removal (Sealed: {vs_before.num_regions} regions)",
    )
    draw_void_section_on_ax(
        axes[1],
        scene,
        vs_after,
        axis="z",
        coord=plan_z,
        title=f"(b) After Removing {wall_id} (Sealed: {vs_after.num_regions} regions)",
    )

    # Panel (c): Diff overlay — highlight newly freed solid voxels + region-merge zone
    lbl_b = vs_before.void_labels[:, :, idx].T
    lbl_a = vs_after.void_labels[:, :, idx].T
    sol_b = vs_before.solid_occ[:, :, idx].T
    sol_a = vs_after.solid_occ[:, :, idx].T

    removed_solid = sol_b & (~sol_a)
    # Check which regions merged (different before-label sharing same after-label)
    merged_mask = np.zeros_like(lbl_a, dtype=bool)
    for la in np.unique(lbl_a):
        if la == 0:
            continue
        prev_vals = np.unique(lbl_b[(lbl_a == la) & (lbl_b > 0)])
        if len(prev_vals) > 1:
            merged_mask |= lbl_a == la

    h, w = lbl_a.shape
    diff_img = np.ones((h, w, 3), dtype=float)
    diff_img[lbl_a > 0] = mcolors.to_rgb("#E2E8F0")  # unchanged void
    diff_img[merged_mask] = mcolors.to_rgb("#F4A261")  # merged void region
    diff_img[sol_a] = mcolors.to_rgb(COLORS["wall_cut"])
    diff_img[removed_solid] = mcolors.to_rgb("#DC2626")  # removed wall / newly exposed void

    axes[2].imshow(diff_img, origin="lower", extent=extent, interpolation="nearest")
    axes[2].set_xlabel("X (m)")
    axes[2].set_ylabel("Y (m)")
    axes[2].grid(True, linestyle="--", linewidth=0.4, color="#CBD5E1", alpha=0.6)
    axes[2].set_title(f"(c) VoidDiff Highlight ({vs_before.num_regions} → {vs_after.num_regions} regions)")

    legend_handles = [
        Patch(facecolor=COLORS["wall_cut"], label="Retained Solid Wall"),
        Patch(facecolor="#DC2626", label=f"Removed Wall ({wall_id}) / Freed Void"),
        Patch(facecolor="#F4A261", label="Topologically Merged Void"),
        Patch(facecolor="#E2E8F0", edgecolor="#94A3B8", label="Unchanged Void"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=True, edgecolor="#CBD5E1", bbox_to_anchor=(0.5, 0.015))
    plt.tight_layout(rect=[0, 0.10, 1, 0.93])
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def generate_eval_views() -> Dict[str, Dict[str, Path]]:
    """Generate clean individual PNG views for FZK-Haus and Duplex_A."""
    VIEWS_DIR.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Dict[str, Path]] = {}

    specs = [
        ("fzk_haus", 0.22, 1.45, "y", 5.22),
        ("duplex", 0.24, 1.45, "y", -8.90),
    ]
    for key, pitch, plan_z, sec_ax, sec_coord in specs:
        scene = load_ifc_scene(CURATED_IFCS[key])
        vs = compute_spatial_inversion(scene, pitch=pitch, sealed_portals=True)
        vo = compute_spatial_inversion(scene, pitch=pitch, sealed_portals=False)
        d = VIEWS_DIR / key
        d.mkdir(parents=True, exist_ok=True)
        paths: Dict[str, Path] = {}

        # 3 exterior axonometric viewpoints (for Direct & Multi-view baselines)
        for vname, az, el in [("axon_1", -52, 28), ("axon_2", 38, 28), ("axon_3", -142, 34)]:
            p = d / f"{vname}.png"
            fig = plt.figure(figsize=(5.2, 4.4))
            ax = fig.add_subplot(111, projection="3d")
            draw_axonometric_on_ax(ax, scene, azim=az, elev=el, title=f"Solid View ({vname})")
            _save_single(fig, p)
            paths[vname] = p

        # Orthographic Plan & Section
        p_plan = d / "plan.png"
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        draw_plan_on_ax(ax, scene, z=plan_z, show_som=True, title=f"Plan (z = {plan_z:.2f} m)")
        _save_single(fig, p_plan)
        paths["plan"] = p_plan

        p_sec = d / "section.png"
        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        draw_section_on_ax(ax, scene, axis=sec_ax, coord=sec_coord, title=f"Section ({sec_ax.upper()} = {sec_coord:.2f} m)")
        _save_single(fig, p_sec)
        paths["section"] = p_sec

        # Void representations (Spatial Inversion)
        p_vsec_s = d / "void_section_sealed.png"
        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        draw_void_section_on_ax(ax, scene, vs, axis=sec_ax, coord=sec_coord, title="Void Section (Sealed Portals)")
        _save_single(fig, p_vsec_s)
        paths["void_section_sealed"] = p_vsec_s

        p_vsec_o = d / "void_section_open.png"
        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        draw_void_section_on_ax(ax, scene, vo, axis=sec_ax, coord=sec_coord, title="Void Section (Open Portals)")
        _save_single(fig, p_vsec_o)
        paths["void_section_open"] = p_vsec_o

        p_vplan_s = d / "void_plan_sealed.png"
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        draw_void_section_on_ax(ax, scene, vs, axis="z", coord=plan_z, title="Void Plan (Sealed Portals)")
        _save_single(fig, p_vplan_s)
        paths["void_plan_sealed"] = p_vplan_s

        p_vaxon = d / "void_axon.png"
        fig = plt.figure(figsize=(5.2, 4.4))
        ax = fig.add_subplot(111, projection="3d")
        draw_void_axon_on_ax(ax, scene, vs, clip_z=vs.world_bounds()[1, 2] - 0.5, dual_overlay=True, title="3D Void Inversion (Sealed)")
        _save_single(fig, p_vaxon)
        paths["void_axon"] = p_vaxon

        if key == "fzk_haus":
            diff_out = render_counterfactual_void_diff(scene, wall_id="W2", pitch=pitch, plan_z=plan_z)
            print(f"Saved VoidDiff demo -> {diff_out}")
            paths["void_diff_w2"] = diff_out

        result[key] = paths
        print(f"Generated {len(paths)} individual views for [{key}] in {d}")

    return result


def main():
    configure_matplotlib()
    generate_eval_views()


if __name__ == "__main__":
    main()
