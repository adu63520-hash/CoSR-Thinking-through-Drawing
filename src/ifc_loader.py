"""Read-only IFC geometry loader for CoSR / Seeing the Void.

Extracts clean, deduplicated world-space trimesh elements grouped by
architectural category (walls, slabs, roofs, doors, windows, stairs, beams,
columns). Ground-truth IfcSpace meshes are stored separately and NEVER used by
the Spatial Inversion void engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import ifcopenshell
import ifcopenshell.geom
import numpy as np
import trimesh


SOLID_CLASSES = {
    "wall": ["IfcWall"],
    "slab": ["IfcSlab"],
    "roof": ["IfcRoof"],
    "stair": ["IfcStair", "IfcStairFlight"],
    "beam": ["IfcBeam"],
    "column": ["IfcColumn"],
}

PORTAL_CLASSES = {
    "door": ["IfcDoor"],
    "window": ["IfcWindow"],
}


@dataclass
class ElementMesh:
    som_id: str
    global_id: str
    category: str
    name: str
    mesh: trimesh.Trimesh


@dataclass
class StoreyInfo:
    name: str
    elevation: float


@dataclass
class BuildingScene:
    name: str
    source_path: Path
    schema: str
    elements: List[ElementMesh] = field(default_factory=list)
    storeys: List[StoreyInfo] = field(default_factory=list)
    # Oracle only: NOT exposed to VLM tools or Void computation
    oracle_spaces: List[ElementMesh] = field(default_factory=list)

    def filter_elements(
        self,
        categories: Optional[Iterable[str]] = None,
        removed_ids: Optional[Set[str]] = None,
    ) -> List[ElementMesh]:
        cats = set(categories) if categories is not None else None
        rem = removed_ids or set()
        return [
            e
            for e in self.elements
            if (cats is None or e.category in cats)
            and e.som_id not in rem
            and e.global_id not in rem
        ]

    def combined_mesh(
        self,
        categories: Optional[Iterable[str]] = None,
        removed_ids: Optional[Set[str]] = None,
    ) -> Optional[trimesh.Trimesh]:
        meshes = [
            e.mesh
            for e in self.filter_elements(categories=categories, removed_ids=removed_ids)
            if len(e.mesh.faces) > 0
        ]
        if not meshes:
            return None
        return trimesh.util.concatenate(meshes)

    @property
    def bounds(self) -> np.ndarray:
        solid = self.combined_mesh(categories=["wall", "slab", "roof", "stair", "beam", "column"])
        if solid is None:
            solid = self.combined_mesh()
        if solid is None:
            return np.array([[0, 0, 0], [1, 1, 1]], dtype=float)
        return solid.bounds

    def summary(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for e in self.elements:
            counts[e.category] = counts.get(e.category, 0) + 1
        return counts


def _shape_to_trimesh(shape) -> Optional[trimesh.Trimesh]:
    verts = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3)
    faces = np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
    if len(verts) == 0 or len(faces) == 0:
        return None
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    return mesh


def _get_storey_elevations(ifc_file) -> List[StoreyInfo]:
    storeys: List[StoreyInfo] = []
    unit_scale = 1.0
    try:
        import ifcopenshell.util.unit

        unit_scale = float(ifcopenshell.util.unit.calculate_unit_scale(ifc_file))
    except Exception:
        unit_scale = 1.0

    for s in ifc_file.by_type("IfcBuildingStorey"):
        elev = float(s.Elevation) * unit_scale if s.Elevation is not None else 0.0
        storeys.append(StoreyInfo(name=str(s.Name or "Storey"), elevation=elev))
    storeys.sort(key=lambda x: x.elevation)
    return storeys


def load_ifc_scene(ifc_path: str | Path, include_oracle_spaces: bool = True) -> BuildingScene:
    """Load an IFC file into a normalized world-space BuildingScene (meters)."""
    path = Path(ifc_path)
    ifc_file = ifcopenshell.open(str(path))

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    settings.set("weld-vertices", True)

    scene = BuildingScene(
        name=path.stem,
        source_path=path,
        schema=str(ifc_file.schema),
        storeys=_get_storey_elevations(ifc_file),
    )

    seen_guids: Set[str] = set()
    cat_counters: Dict[str, int] = {}
    prefix_map = {
        "wall": "W",
        "slab": "SL",
        "roof": "R",
        "stair": "ST",
        "beam": "B",
        "column": "C",
        "door": "D",
        "window": "WN",
        "space": "SP",
    }

    def _extract_group(cat: str, ifc_classes: List[str], target: List[ElementMesh]):
        for cls in ifc_classes:
            for elem in ifc_file.by_type(cls):
                gid = str(elem.GlobalId)
                if gid in seen_guids:
                    continue
                if getattr(elem, "Representation", None) is None:
                    continue
                try:
                    shape = ifcopenshell.geom.create_shape(settings, elem)
                except Exception:
                    continue
                mesh = _shape_to_trimesh(shape)
                if mesh is None:
                    continue
                seen_guids.add(gid)
                cat_counters[cat] = cat_counters.get(cat, 0) + 1
                som_id = f"{prefix_map.get(cat, cat[:2].upper())}{cat_counters[cat]}"
                target.append(
                    ElementMesh(
                        som_id=som_id,
                        global_id=gid,
                        category=cat,
                        name=str(getattr(elem, "Name", "") or som_id),
                        mesh=mesh,
                    )
                )

    for cat, classes in SOLID_CLASSES.items():
        _extract_group(cat, classes, scene.elements)
    for cat, classes in PORTAL_CLASSES.items():
        _extract_group(cat, classes, scene.elements)

    if include_oracle_spaces:
        _extract_group("space", ["IfcSpace"], scene.oracle_spaces)

    return scene
