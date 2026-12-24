"""Evidence-only architectural representation renderer.

All functions return PNG figures (NEVER symbolic answers, adjacency graphs, or
occlusion booleans). Styled with Times New Roman (or Liberation Serif fallback)
for Cell Press *Patterns*-ready clarity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh

from .config import COLORS, VOID_PALETTE, configure_matplotlib
from .ifc_loader import BuildingScene
from .void_engine import VoidVolume

ACTIVE_FONT = configure_matplotlib()


def _void_color(label: int) -> Tuple[float, float, float]:
    hex_c = VOID_PALETTE[(label - 1) % len(VOID_PALETTE)]
    return mcolors.to_rgb(hex_c)


def _shade_rgb(rgb: Tuple[float, float, float], normal: np.ndarray) -> Tuple[float, float, float]:
    light = np.array([0.45, -0.55, 0.70], dtype=float)
    light /= np.linalg.norm(light)
    n = normal / (np.linalg.norm(normal) + 1e-9)
    intensity = 0.58 + 0.42 * max(0.0, float(np.dot(n, light)))
    return tuple(float(np.clip(c * intensity, 0.0, 1.0)) for c in rgb)


def _plot_section_lines(
    ax: plt.Axes,
    mesh: Optional[trimesh.Trimesh],
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
    axes_idx: Tuple[int, int],
    color: str,
    linewidth: float = 1.6,
    zorder: int = 3,
):
    if mesh is None or len(mesh.faces) == 0:
        return
    segs = trimesh.intersections.mesh_plane(
        mesh, plane_normal=plane_normal, plane_origin=plane_origin
    )
    if segs is None or len(segs) == 0:
        return
    i, j = axes_idx
    from matplotlib.collections import LineCollection

    lc = LineCollection(segs[:, :, [i, j]], colors=color, linewidths=linewidth, zorder=zorder)
    ax.add_collection(lc)


def _set_equal_3d(ax, bounds: np.ndarray):
    lo, hi = bounds[0], bounds[1]
    mid = 0.5 * (lo + hi)
    span = float(np.max(hi - lo)) * 0.55
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] - span, mid[1] + span)
    ax.set_zlim(mid[2] - span * 0.75, mid[2] + span * 0.75)
    try:
        ax.set_box_aspect([1, 1, 0.75])
    except Exception:
        pass


def _extract_voxel_boundary_quads(
    labels: np.ndarray,
    origin: np.ndarray,
    pitch: float,
    alpha: float = 0.72,
    clip_z_idx: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[Tuple[float, float, float, float]]]:
    """Fast vectorized boundary-face extraction for labeled 3D voxel grids."""
    if clip_z_idx is not None:
        labels = labels.copy()
        labels[:, :, clip_z_idx + 1 :] = 0

    nx, ny, nz = labels.shape
    half = 0.5 * pitch
    quads: List[np.ndarray] = []
    facecolors: List[Tuple[float, float, float, float]] = []

    # Pad with 0 so boundary faces of the outer volume are always emitted
    padded = np.pad(labels, 1, mode="constant", constant_values=0)

    # Six cardinal face definitions: (neighbor slice shift, 4 corner offsets, normal)
    face_defs = [
        ((1, 0, 0), [[half, -half, -half], [half, half, -half], [half, half, half], [half, -half, half]], np.array([1, 0, 0])),
        ((-1, 0, 0), [[-half, -half, -half], [-half, -half, half], [-half, half, half], [-half, half, -half]], np.array([-1, 0, 0])),
        ((0, 1, 0), [[-half, half, -half], [-half, half, half], [half, half, half], [half, half, -half]], np.array([0, 1, 0])),
        ((0, -1, 0), [[-half, -half, -half], [half, -half, -half], [half, -half, half], [-half, -half, half]], np.array([0, -1, 0])),
        ((0, 0, 1), [[-half, -half, half], [half, -half, half], [half, half, half], [-half, half, half]], np.array([0, 0, 1])),
        ((0, 0, -1), [[-half, -half, -half], [-half, half, -half], [half, half, -half], [half, -half, -half]], np.array([0, 0, -1])),
    ]

    for (dx, dy, dz), corners, normal in face_defs:
        neigh = padded[1 + dx : 1 + dx + nx, 1 + dy : 1 + dy + ny, 1 + dz : 1 + dz + nz]
        mask = (labels > 0) & (neigh == 0)
        xs, ys, zs = np.nonzero(mask)
        if len(xs) == 0:
            continue
        lbls = labels[xs, ys, zs]
        centers = origin[None, :] + np.stack([xs, ys, zs], axis=1) * pitch
        c_arr = np.asarray(corners, dtype=float)
        # Shade once per unique label + face normal
        shade_cache: Dict[int, Tuple[float, float, float, float]] = {}
        for u in np.unique(lbls):
            rgb = _shade_rgb(_void_color(int(u)), normal)
            shade_cache[int(u)] = (rgb[0], rgb[1], rgb[2], alpha)
        for center, u in zip(centers, lbls):
            quads.append(center[None, :] + c_arr)
            facecolors.append(shade_cache[int(u)])

    return quads, facecolors


def draw_plan_on_ax(
    ax: plt.Axes,
    scene: BuildingScene,
    z: float,
    show_som: bool = True,
    removed_ids: Optional[Set[str]] = None,
    title: Optional[str] = None,
):
    """Draw horizontal orthographic cut Plan(z) with coordinate grid & optional SoM IDs."""
    bounds = scene.bounds
    origin = np.array([0.0, 0.0, z])
    normal = np.array([0.0, 0.0, 1.0])

    # Subtle projection of slabs/stairs below
    _plot_section_lines(
        ax, scene.combined_mesh(["slab"], removed_ids), origin, normal, (0, 1), "#9CA3AF", 0.8, zorder=1
    )
    _plot_section_lines(
        ax, scene.combined_mesh(["stair"], removed_ids), origin, normal, (0, 1), COLORS["stair"], 1.1, zorder=2
    )
    # Doors & windows
    _plot_section_lines(
        ax, scene.combined_mesh(["window"], removed_ids), origin, normal, (0, 1), COLORS["window"], 2.4, zorder=4
    )
    _plot_section_lines(
        ax, scene.combined_mesh(["door"], removed_ids), origin, normal, (0, 1), COLORS["door"], 2.4, zorder=5
    )
    # Walls cut boldly
    _plot_section_lines(
        ax, scene.combined_mesh(["wall"], removed_ids), origin, normal, (0, 1), COLORS["wall_cut"], 2.1, zorder=6
    )
    _plot_section_lines(
        ax, scene.combined_mesh(["column"], removed_ids), origin, normal, (0, 1), COLORS["column"], 2.2, zorder=6
    )

    if show_som:
        for e in scene.filter_elements(categories=["wall"], removed_ids=removed_ids):
            b = e.mesh.bounds
            if b[0, 2] - 0.1 <= z <= b[1, 2] + 0.1:
                horiz_span = max(float(b[1, 0] - b[0, 0]), float(b[1, 1] - b[0, 1]))
                if horiz_span < 1.25:
                    continue
                c = 0.5 * (b[0] + b[1])
                ax.text(
                    c[0],
                    c[1],
                    e.som_id,
                    fontsize=6.0,
                    ha="center",
                    va="center",
                    color="#111827",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#6B7280", alpha=0.86, lw=0.45),
                    zorder=8,
                )

    pad = 1.0
    ax.set_xlim(bounds[0, 0] - pad, bounds[1, 0] + pad)
    ax.set_ylim(bounds[0, 1] - pad, bounds[1, 1] + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.5, color=COLORS["grid"], zorder=0)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(title or f"Plan (z = {z:.2f} m)")


def draw_section_on_ax(
    ax: plt.Axes,
    scene: BuildingScene,
    axis: str,
    coord: float,
    removed_ids: Optional[Set[str]] = None,
    title: Optional[str] = None,
):
    """Draw vertical orthographic Section cut along X=coord or Y=coord."""
    bounds = scene.bounds
    if axis.lower() == "y":
        origin = np.array([0.0, coord, 0.0])
        normal = np.array([0.0, 1.0, 0.0])
        axes_idx = (0, 2)
        xlabel = "X (m)"
    else:
        origin = np.array([coord, 0.0, 0.0])
        normal = np.array([1.0, 0.0, 0.0])
        axes_idx = (1, 2)
        xlabel = "Y (m)"

    _plot_section_lines(
        ax, scene.combined_mesh(["stair"], removed_ids), origin, normal, axes_idx, COLORS["stair"], 1.4, zorder=2
    )
    _plot_section_lines(
        ax, scene.combined_mesh(["window"], removed_ids), origin, normal, axes_idx, COLORS["window"], 2.2, zorder=4
    )
    _plot_section_lines(
        ax, scene.combined_mesh(["door"], removed_ids), origin, normal, axes_idx, COLORS["door"], 2.2, zorder=5
    )
    _plot_section_lines(
        ax, scene.combined_mesh(["slab", "roof", "beam"], removed_ids), origin, normal, axes_idx, "#374151", 2.0, zorder=5
    )
    _plot_section_lines(
        ax, scene.combined_mesh(["wall", "column"], removed_ids), origin, normal, axes_idx, COLORS["wall_cut"], 2.3, zorder=6
    )

    pad = 0.9
    ax.set_xlim(bounds[0, axes_idx[0]] - pad, bounds[1, axes_idx[0]] + pad)
    ax.set_ylim(bounds[0, 2] - 0.5, bounds[1, 2] + 0.8)

    # Storey elevation reference lines
    for st in scene.storeys:
        if bounds[0, 2] - 0.4 <= st.elevation <= bounds[1, 2] + 0.6:
            ax.axhline(st.elevation, color=COLORS["accent"], linestyle=":", linewidth=0.9, alpha=0.8, zorder=1)
            ax.text(
                bounds[0, axes_idx[0]] - pad + 0.15,
                st.elevation + 0.10,
                f"{st.name} ({st.elevation:.2f} m)",
                fontsize=6.2,
                color=COLORS["accent"],
                va="bottom",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.78),
                zorder=7,
            )

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.5, color=COLORS["grid"], zorder=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Z (m)")
    ax.set_title(title or f"Section ({axis.upper()} = {coord:.2f} m)")


def draw_axonometric_on_ax(
    ax,
    scene: BuildingScene,
    azim: float = -52.0,
    elev: float = 28.0,
    cutaway_z: Optional[float] = None,
    removed_ids: Optional[Set[str]] = None,
    title: Optional[str] = None,
):
    """Draw parallel-projected 3D Solid Axonometric view (no perspective distortion)."""
    cat_styles = [
        ("slab", "#C8D0D8", "#4B5563", 0.92, 0.25),
        ("wall", "#E2E8F0", "#334155", 0.85, 0.30),
        ("roof", "#94A3B8", "#334155", 0.72, 0.30),
        ("stair", "#7E8C9A", "#334155", 0.90, 0.25),
        ("window", "#60A5FA", "#1D4ED8", 0.42, 0.30),
        ("door", "#E08A4E", "#9A3412", 0.82, 0.30),
    ]
    all_tris_limit = 5000
    for cat, fc, ec, alpha, lw in cat_styles:
        mesh = scene.combined_mesh([cat], removed_ids=removed_ids)
        if mesh is None or len(mesh.faces) == 0:
            continue
        tris = mesh.triangles
        if cutaway_z is not None:
            keep = tris[:, :, 2].min(axis=1) <= cutaway_z
            tris = tris[keep]
            if len(tris) == 0:
                continue
        if len(tris) > all_tris_limit:
            step = max(1, len(tris) // all_tris_limit)
            tris = tris[::step]
        base_rgb = mcolors.to_rgb(fc)
        # Directional face shading
        v1 = tris[:, 1] - tris[:, 0]
        v2 = tris[:, 2] - tris[:, 0]
        normals = np.cross(v1, v2)
        norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
        normals = normals / norms
        light = np.array([0.45, -0.55, 0.70])
        light /= np.linalg.norm(light)
        intens = 0.62 + 0.38 * np.clip(normals @ light, 0.0, 1.0)
        fcols = np.column_stack(
            [
                np.clip(base_rgb[0] * intens, 0, 1),
                np.clip(base_rgb[1] * intens, 0, 1),
                np.clip(base_rgb[2] * intens, 0, 1),
                np.full(len(tris), alpha),
            ]
        )
        poly = Poly3DCollection(tris, facecolors=fcols, edgecolors=ec, linewidths=lw)
        ax.add_collection3d(poly)

    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass
    _set_equal_3d(ax, scene.bounds)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("X (m)", labelpad=2)
    ax.set_ylabel("Y (m)", labelpad=2)
    ax.set_zlabel("Z (m)", labelpad=2)
    ax.tick_params(labelsize=7, pad=1)
    mode = f"Cutaway z≤{cutaway_z:.1f}m" if cutaway_z is not None else "Full"
    ax.set_title(title or f"Axonometric — Solid ({mode})", pad=4)


def draw_void_axon_on_ax(
    ax,
    scene: BuildingScene,
    void_res: VoidVolume,
    azim: float = -52.0,
    elev: float = 28.0,
    clip_z: Optional[float] = None,
    dual_overlay: bool = True,
    title: Optional[str] = None,
):
    """Draw 3D Spatial Inversion (Void Volume) with optional wireframe solid overlay."""
    clip_idx = void_res.slice_index("z", clip_z) if clip_z is not None else None
    quads, fcols = _extract_voxel_boundary_quads(
        void_res.void_labels,
        void_res.origin,
        void_res.pitch,
        alpha=0.72,
        clip_z_idx=clip_idx,
    )
    if quads:
        poly = Poly3DCollection(quads, facecolors=fcols, edgecolors="none")
        ax.add_collection3d(poly)

    if dual_overlay:
        wall_mesh = scene.combined_mesh(["wall", "slab"])
        if wall_mesh is not None and len(wall_mesh.faces) > 0:
            tris = wall_mesh.triangles
            if clip_z is not None:
                tris = tris[tris[:, :, 2].min(axis=1) <= clip_z]
            if len(tris) > 1200:
                tris = tris[:: max(1, len(tris) // 1200)]
            wire = Poly3DCollection(
                tris,
                facecolors=(1, 1, 1, 0.0),
                edgecolors=(0.12, 0.16, 0.22, 0.20),
                linewidths=0.35,
            )
            ax.add_collection3d(wire)

    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass
    _set_equal_3d(ax, scene.bounds)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("X (m)", labelpad=2)
    ax.set_ylabel("Y (m)", labelpad=2)
    ax.set_zlabel("Z (m)", labelpad=2)
    ax.tick_params(labelsize=7, pad=1)
    pmode = "Sealed Portals" if void_res.sealed_portals else "Open Portals"
    ax.set_title(title or f"Spatial Inversion — {pmode}", pad=4)


def draw_void_section_on_ax(
    ax: plt.Axes,
    scene: BuildingScene,
    void_res: VoidVolume,
    axis: str,
    coord: float,
    title: Optional[str] = None,
    uniform_color: bool = False,
):
    """Draw 2D Void Section cut showing interior void vs solid walls.

    If uniform_color=True (Pure Figure-Ground Inversion), ALL interior void
    voxels share ONE single color — ZERO connected-component pre-computation is
    visually leaked to the VLM.
    """
    idx = void_res.slice_index(axis, coord)
    b = void_res.world_bounds()

    if axis.lower() == "z":
        lbl_sl = void_res.void_labels[:, :, idx].T
        sol_sl = void_res.solid_occ[:, :, idx].T
        por_sl = void_res.portal_occ[:, :, idx].T
        extent = [b[0, 0], b[1, 0], b[0, 1], b[1, 1]]
        xlabel, ylabel = "X (m)", "Y (m)"
    elif axis.lower() == "y":
        lbl_sl = void_res.void_labels[:, idx, :].T
        sol_sl = void_res.solid_occ[:, idx, :].T
        por_sl = void_res.portal_occ[:, idx, :].T
        extent = [b[0, 0], b[1, 0], b[0, 2], b[1, 2]]
        xlabel, ylabel = "X (m)", "Z (m)"
    else:
        lbl_sl = void_res.void_labels[idx, :, :].T
        sol_sl = void_res.solid_occ[idx, :, :].T
        por_sl = void_res.portal_occ[idx, :, :].T
        extent = [b[0, 1], b[1, 1], b[0, 2], b[1, 2]]
        xlabel, ylabel = "Y (m)", "Z (m)"

    h, w = lbl_sl.shape
    img = np.ones((h, w, 3), dtype=float)  # white exterior
    if uniform_color:
        # Pure Figure-Ground Inversion: zero connectivity information leaked!
        img[lbl_sl > 0] = mcolors.to_rgb("#38A3A5")
    else:
        for u in np.unique(lbl_sl):
            if u > 0:
                img[lbl_sl == u] = _void_color(int(u))
    # Overlay portals (doors/windows) in neutral slate gray so they never mimic
    # warm-colored void rooms, and solid walls in deep charcoal.
    img[por_sl & (lbl_sl == 0)] = mcolors.to_rgb("#94A3B8")
    img[sol_sl] = mcolors.to_rgb(COLORS["wall_cut"])

    ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")

    # Crisp IFC cut line overlay for architectural precision
    if axis.lower() == "y":
        _plot_section_lines(ax, scene.combined_mesh(["wall", "slab", "roof"]), np.array([0, coord, 0]), np.array([0, 1, 0]), (0, 2), "#111827", 1.1, zorder=5)
    elif axis.lower() == "x":
        _plot_section_lines(ax, scene.combined_mesh(["wall", "slab", "roof"]), np.array([coord, 0, 0]), np.array([1, 0, 0]), (1, 2), "#111827", 1.1, zorder=5)
    else:
        _plot_section_lines(ax, scene.combined_mesh(["wall"]), np.array([0, 0, coord]), np.array([0, 0, 1]), (0, 1), "#111827", 1.1, zorder=5)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", linewidth=0.4, color="#CBD5E1", alpha=0.6)
    pmode = "Sealed" if void_res.sealed_portals else "Open"
    ax.set_title(title or f"Void Section ({axis.upper()} = {coord:.2f} m, {pmode})")


def render_overview_board(
    scene: BuildingScene,
    void_sealed: VoidVolume,
    void_open: VoidVolume,
    plan_z: float,
    section_axis: str,
    section_coord: float,
    out_path: str | Path,
) -> Path:
    """Render a 2x3 Cell Press *Patterns*-style composite architectural CoSR board."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(15.5, 9.2))
    fig.suptitle(
        f"Chain of Spatial Representations (CoSR) & Spatial Inversion — {scene.name}",
        fontsize=14,
        fontweight="bold",
        y=0.975,
    )

    ax1 = fig.add_subplot(2, 3, 1, projection="3d")
    draw_axonometric_on_ax(ax1, scene, title="(a) Solid Axonometric")

    ax2 = fig.add_subplot(2, 3, 2)
    draw_plan_on_ax(ax2, scene, z=plan_z, show_som=True, title=f"(b) Plan (z = {plan_z:.2f} m, SoM IDs)")

    ax3 = fig.add_subplot(2, 3, 3)
    draw_section_on_ax(ax3, scene, axis=section_axis, coord=section_coord, title=f"(c) Vertical Section ({section_axis.upper()} = {section_coord:.2f} m)")

    def _reg_lbl(n: int) -> str:
        return "1 region" if n == 1 else f"{n} regions"

    ax4 = fig.add_subplot(2, 3, 4, projection="3d")
    draw_void_axon_on_ax(
        ax4,
        scene,
        void_sealed,
        clip_z=void_sealed.world_bounds()[1, 2] - 0.5,
        dual_overlay=True,
        title=f"(d) 3D Void Inversion — Sealed ({_reg_lbl(void_sealed.num_regions)})",
    )

    ax5 = fig.add_subplot(2, 3, 5)
    draw_void_section_on_ax(
        ax5,
        scene,
        void_sealed,
        axis=section_axis,
        coord=section_coord,
        title=f"(e) Void Section — Sealed ({section_axis.upper()} = {section_coord:.2f} m)",
    )

    ax6 = fig.add_subplot(2, 3, 6)
    draw_void_section_on_ax(
        ax6,
        scene,
        void_open,
        axis=section_axis,
        coord=section_coord,
        title=f"(f) Void Section — Open Connectivity ({_reg_lbl(void_open.num_regions)})",
    )

    legend_handles = [
        Patch(facecolor=COLORS["wall_cut"], edgecolor="none", label="Solid Wall / Slab"),
        Patch(facecolor=COLORS["door"], edgecolor="none", label="Door (Portal)"),
        Patch(facecolor=COLORS["window"], edgecolor="none", label="Window (Glazing)"),
        Patch(facecolor=VOID_PALETTE[0], edgecolor="none", alpha=0.8, label="Interior Void (Free Space)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, 0.012),
    )

    plt.tight_layout(rect=[0.0, 0.045, 1.0, 0.945])
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out
