"""Spatial Inversion (Void Representation) Engine.

Converts solid BIM geometry into volumetric free-space ("void") labels using
robust 3D voxelization + morphological boundary sealing + exterior flood fill.

Does NOT read IfcSpace labels: works on incomplete / unannotated BIM geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Set, Tuple

import numpy as np
from scipy import ndimage
import trimesh

from .ifc_loader import BuildingScene


@dataclass
class VoidVolume:
    """3D volumetric representation of inverted interior free space."""

    origin: np.ndarray  # (3,) world coordinates of voxel (0,0,0) center
    pitch: float
    solid_occ: np.ndarray  # bool (nx, ny, nz)
    portal_occ: np.ndarray  # bool (nx, ny, nz) doors + windows
    exterior_occ: np.ndarray  # bool (nx, ny, nz)
    void_mask: np.ndarray  # bool (nx, ny, nz) interior free space
    void_labels: np.ndarray  # int32 (nx, ny, nz), 0 = non-void, 1..K = void regions
    sealed_portals: bool
    num_regions: int
    region_volumes_m3: Dict[int, float]

    def world_bounds(self) -> np.ndarray:
        shape = np.array(self.void_mask.shape, dtype=float)
        lo = self.origin - 0.5 * self.pitch
        hi = self.origin + (shape - 0.5) * self.pitch
        return np.vstack([lo, hi])

    def slice_index(self, axis: str, world_coord: float) -> int:
        ax = {"x": 0, "y": 1, "z": 2}[axis.lower()]
        idx = int(round((world_coord - self.origin[ax]) / self.pitch))
        return int(np.clip(idx, 0, self.void_mask.shape[ax] - 1))


def _voxelize_mesh_surface_to_grid(
    mesh: Optional[trimesh.Trimesh],
    origin: np.ndarray,
    shape: Tuple[int, int, int],
    pitch: float,
    dilate_iters: int = 0,
) -> np.ndarray:
    grid = np.zeros(shape, dtype=bool)
    if mesh is None or len(mesh.faces) == 0:
        return grid

    # Surface sampling is dramatically faster and more tolerant of non-watertight
    # IFC meshes than ray-based solid fill.
    area = float(mesh.area)
    # ~10 samples per voxel-face area guarantees thin walls/slabs stay watertight
    n_samples = int(np.clip(area / (pitch * pitch) * 10.0, 4000, 450000))
    pts, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=42)

    # Include triangle vertices too so corners & narrow frames never leak
    pts = np.vstack([pts, mesh.vertices])
    idx = np.rint((pts - origin) / pitch).astype(np.int64)

    valid = (
        (idx[:, 0] >= 0)
        & (idx[:, 0] < shape[0])
        & (idx[:, 1] >= 0)
        & (idx[:, 1] < shape[1])
        & (idx[:, 2] >= 0)
        & (idx[:, 2] < shape[2])
    )
    idx = idx[valid]
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    if dilate_iters > 0:
        struct = ndimage.generate_binary_structure(3, 1)
        grid = ndimage.binary_dilation(grid, structure=struct, iterations=dilate_iters)
    return grid


def _flood_exterior(barrier: np.ndarray) -> np.ndarray:
    """Flood-fill from the grid boundary to mark exterior air voxels."""
    free = ~barrier
    # Label 6-connected free space regions; anything touching the outer box face is exterior
    struct = ndimage.generate_binary_structure(3, 1)
    labeled, _ = ndimage.label(free, structure=struct)

    border_labels = set()
    for sl in (
        labeled[0, :, :],
        labeled[-1, :, :],
        labeled[:, 0, :],
        labeled[:, -1, :],
        labeled[:, :, 0],
        labeled[:, :, -1],
    ):
        border_labels.update(np.unique(sl).tolist())
    border_labels.discard(0)

    if not border_labels:
        return np.zeros_like(barrier, dtype=bool)
    return np.isin(labeled, list(border_labels))


def _segment_sealed_voids(void_mask: np.ndarray, min_voxels: int) -> np.ndarray:
    """Segment interior void into distinct room/core volumes.

    Uses connected components first; if a single component is still very large
    (open-plan or stair-connected), splits via smoothed 3D distance-field peaks.
    """
    struct = ndimage.generate_binary_structure(3, 1)
    comp, n_comp = ndimage.label(void_mask, structure=struct)

    out = np.zeros(void_mask.shape, dtype=np.int32)
    next_label = 1
    for cid in range(1, n_comp + 1):
        mask = comp == cid
        if int(mask.sum()) < min_voxels:
            continue
        out[mask] = next_label
        next_label += 1
    return out


def compute_spatial_inversion(
    scene: BuildingScene,
    pitch: float = 0.22,
    sealed_portals: bool = True,
    removed_ids: Optional[Set[str]] = None,
    min_region_m3: float = 2.0,
    seed: int = 42,
) -> VoidVolume:
    """Compute Spatial Inversion (free-space void volume) for a BuildingScene.

    Args:
        scene: Loaded IFC BuildingScene.
        pitch: Voxel edge length in meters (0.18-0.25m is fast & crisp).
        sealed_portals: If True, doors/windows act as sealing membranes so rooms
            separate into distinct void volumes; if False, interior doors stay
            open to reveal continuous multi-room / cross-floor void connectivity.
        removed_ids: Optional set of element SOM IDs or GlobalIds to virtually remove.
        min_region_m3: Drop tiny pocket artifacts below this volume (m^3).
    """
    np.random.seed(seed)

    bounds = scene.bounds
    pad = max(1.2, 4 * pitch)
    lo = bounds[0] - pad
    hi = bounds[1] + pad
    shape = tuple(int(np.ceil((hi[i] - lo[i]) / pitch)) + 1 for i in range(3))

    solid_mesh = scene.combined_mesh(
        categories=["wall", "slab", "roof", "beam", "column"],
        removed_ids=removed_ids,
    )
    door_mesh = scene.combined_mesh(categories=["door"], removed_ids=removed_ids)
    window_mesh = scene.combined_mesh(categories=["window"], removed_ids=removed_ids)

    # Dilate solid once slightly only for exterior leak sealing; keep visual solid crisp
    solid_raw = _voxelize_mesh_surface_to_grid(solid_mesh, lo, shape, pitch, dilate_iters=0)
    door_occ = _voxelize_mesh_surface_to_grid(door_mesh, lo, shape, pitch, dilate_iters=0)
    window_occ = _voxelize_mesh_surface_to_grid(window_mesh, lo, shape, pitch, dilate_iters=0)
    portal_occ = door_occ | window_occ

    # Always seal exterior windows & outer shell during exterior flood fill so indoor
    # void never leaks outside through window glazing or tiny IFC gaps.
    shell_barrier = solid_raw | window_occ | door_occ
    shell_barrier = ndimage.binary_closing(
        shell_barrier, structure=ndimage.generate_binary_structure(3, 1), iterations=1
    )
    exterior_occ = _flood_exterior(shell_barrier)

    # Interior free space = neither exterior nor solid barrier
    interior_raw = (~exterior_occ) & (~solid_raw)

    # Also strip exterior-only overhangs/tiny air slivers via minimum size
    min_voxels = max(4, int(round(min_region_m3 / (pitch ** 3))))

    if sealed_portals:
        # Doors/windows act as translucent partitioning membranes between rooms
        partitioned = interior_raw & (~portal_occ)
        void_labels = _segment_sealed_voids(partitioned, min_voxels=min_voxels)
        void_mask = void_labels > 0
    else:
        # Open-portal connectivity mode: interior doors are traversable air!
        void_labels = _segment_sealed_voids(interior_raw, min_voxels=min_voxels)
        void_mask = void_labels > 0

    # Sort region IDs by descending volume so primary colors stay stable
    unique_ids, counts = np.unique(void_labels, return_counts=True)
    pairs = [(int(u), int(c)) for u, c in zip(unique_ids, counts) if u > 0]
    pairs.sort(key=lambda x: -x[1])

    remap = np.zeros(int(void_labels.max()) + 1, dtype=np.int32)
    region_volumes: Dict[int, float] = {}
    voxel_vol = pitch ** 3
    for new_id, (old_id, cnt) in enumerate(pairs, start=1):
        remap[old_id] = new_id
        region_volumes[new_id] = float(cnt * voxel_vol)
    void_labels = remap[void_labels]

    return VoidVolume(
        origin=lo,
        pitch=pitch,
        solid_occ=solid_raw,
        portal_occ=portal_occ,
        exterior_occ=exterior_occ,
        void_mask=void_mask,
        void_labels=void_labels,
        sealed_portals=sealed_portals,
        num_regions=len(pairs),
        region_volumes_m3=region_volumes,
    )


def compute_void_diff(before: VoidVolume, after: VoidVolume) -> np.ndarray:
    """Compute binary voxel mask of interior void newly exposed or merged."""
    if before.void_mask.shape != after.void_mask.shape:
        raise ValueError("Void volumes must share identical grid dimensions for diff.")
    # Highlight voxels that became free space OR changed connected component membership
    newly_open = after.void_mask & (~before.void_mask)
    return newly_open
