"""Global configuration for CoSR / Seeing the Void MVP.

Enforces Times New Roman typography (falling back cleanly to metric-compatible
Liberation Serif on Linux systems without MS core fonts) and publication-ready
styling suitable for Cell Press *Patterns*.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
from matplotlib import font_manager

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
IFC_ROOT = Path("/home/liudeli/Documents/Paper/BIMpatterns/data/ifc")

# Read-only curated real IFC models from existing local corpus
CURATED_IFCS = {
    "fzk_haus": IFC_ROOT / "AC20-FZK-Haus.ifc",
    "duplex": IFC_ROOT / "Duplex_A_20110907.ifc",
    "institute": IFC_ROOT / "AC20-Institute-Var-2.ifc",
    "rac_advanced": IFC_ROOT / "rac_advanced_sample_project.ifc",
    "sample_house": IFC_ROOT / "corpus/XbimSamples/BasicCreate/SampleHouse.ifc",
    "sample_house_ext": IFC_ROOT / "corpus/XbimSamples/BasicCreate/SampleHouseExtension.ifc",
    "digital_hub_sb": IFC_ROOT / "DigitalHub/Version_1/FM_ARC_DigitalHub_with_SB_v1.ifc",
    "digital_hub_nosb": IFC_ROOT / "DigitalHub/Version_1/FM_ARC_DigitalHub_v1.ifc",
}

FONT_PRIORITY = [
    "Times New Roman",
    "Liberation Serif",
    "Nimbus Roman",
    "DejaVu Serif",
]

# Publication color palette (muted architectural ink + colorblind-friendly voids)
COLORS = {
    "wall_cut": "#232B35",
    "wall_fill": "#D8DEE6",
    "slab_fill": "#B9C2CC",
    "roof_fill": "#9AA6B2",
    "window": "#4EA8DE",
    "door": "#D97736",
    "stair": "#7E8C9A",
    "beam": "#6B7280",
    "column": "#374151",
    "grid": "#E5E7EB",
    "accent": "#C0392B",
    "wireframe": "#1F2937",
}

VOID_PALETTE = [
    "#2A9D8F",  # teal
    "#E76F51",  # terracotta
    "#457B9D",  # steel blue
    "#E9C46A",  # muted gold
    "#6D597A",  # plum
    "#52B788",  # sage green
    "#F4A261",  # warm amber
    "#4EA8DE",  # sky
    "#B56576",  # dusty rose
    "#577590",  # slate
]


def configure_matplotlib() -> str:
    """Apply Times New Roman (or metric-compatible serif) globally."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((name for name in FONT_PRIORITY if name in installed), "serif")

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [chosen] + [n for n in FONT_PRIORITY if n != chosen],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 220,
        }
    )
    return chosen
