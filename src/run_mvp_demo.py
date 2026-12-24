"""MVP demo: load real IFC models and render CoSR + Spatial Inversion boards."""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Allow running directly as `python src/run_mvp_demo.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CURATED_IFCS, OUTPUT_DIR, configure_matplotlib
from src.ifc_loader import load_ifc_scene
from src.renderer import render_overview_board
from src.void_engine import compute_spatial_inversion


def run_model(key: str, pitch: float = 0.22, section_axis: str = "y", section_frac: float = 0.50):
    path = CURATED_IFCS[key]
    t0 = time.perf_counter()
    scene = load_ifc_scene(path, include_oracle_spaces=True)
    t_load = time.perf_counter() - t0
    b = scene.bounds
    print(f"\n[{key}] {path.name} ({scene.schema})")
    print(f"  Loaded in {t_load:.2f}s | Elements: {scene.summary()} | Oracle IfcSpaces: {len(scene.oracle_spaces)}")
    print(f"  Storeys: {[(s.name, round(s.elevation, 2)) for s in scene.storeys]}")
    print(f"  Bounds: X[{b[0,0]:.2f}, {b[1,0]:.2f}] Y[{b[0,1]:.2f}, {b[1,1]:.2f}] Z[{b[0,2]:.2f}, {b[1,2]:.2f}]")

    t1 = time.perf_counter()
    void_sealed = compute_spatial_inversion(scene, pitch=pitch, sealed_portals=True, min_region_m3=2.0)
    void_open = compute_spatial_inversion(scene, pitch=pitch, sealed_portals=False, min_region_m3=2.0)
    t_void = time.perf_counter() - t1
    print(
        f"  Void inversion ({pitch:.2f}m pitch) in {t_void:.2f}s | "
        f"Sealed regions: {void_sealed.num_regions} | Open regions: {void_open.num_regions}"
    )

    plan_z = 1.45  # standard architectural cut height above F1 (0.0m)
    ax_idx = 0 if section_axis.lower() == "x" else 1
    sec_coord = float(b[0, ax_idx] + (b[1, ax_idx] - b[0, ax_idx]) * section_frac)

    out_path = OUTPUT_DIR / f"mvp_{key}_cosr_board.png"
    t2 = time.perf_counter()
    render_overview_board(
        scene=scene,
        void_sealed=void_sealed,
        void_open=void_open,
        plan_z=plan_z,
        section_axis=section_axis,
        section_coord=sec_coord,
        out_path=out_path,
    )
    print(f"  Rendered in {time.perf_counter() - t2:.2f}s -> {out_path}")


def main():
    font_used = configure_matplotlib()
    print(f"Active serif font (Times New Roman priority): {font_used}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_model("fzk_haus", pitch=0.22, section_axis="y", section_frac=0.52)
    run_model("duplex", pitch=0.24, section_axis="y", section_frac=0.50)


if __name__ == "__main__":
    main()
