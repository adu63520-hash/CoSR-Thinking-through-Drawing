"""Controlled local-Ollama evaluation comparing:
  1. direct       : single exterior solid axonometric view
  2. multiview    : 3 exterior solid viewpoints (viewpoint-only baseline)
  3. cosr_no_void : solid axonometric + Plan + Section
  4. cosr_void    : Plan + Section + Void Plan/Section (Sealed & Open) + 3D Void

All ground-truth labels are programmatically verified against IFC/voxel topology.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import OUTPUT_DIR, configure_matplotlib
from src.ollama_client import query_ollama_vlm
from src.render_counterfactual_demo import VIEWS_DIR, generate_eval_views

SYSTEM_PROMPT = (
    "You are an expert architectural spatial reasoning assistant. "
    "Inspect ONLY the provided images carefully. "
    "Answer the multiple-choice question by outputting ONLY the single letter "
    "(A, B, C, or D) on the very first line, followed by one brief sentence."
)

# 8 programmatically grounded questions on FZK-Haus & Duplex_A
QUESTIONS: List[Dict] = [
    {
        "id": "fzk_open_connectivity",
        "model_key": "fzk_haus",
        "category": "Verticality & Connectivity",
        "question": (
            "When interior doors are treated as open, into how many separate disconnected "
            "interior free-space (void) volumes does this house split?\n"
            "A) 1 continuous connected volume across both floors\n"
            "B) 2 separate floor volumes (no stair opening)\n"
            "C) 4 separate volumes\n"
            "D) 8 separate volumes"
        ),
        "answer": "A",
    },
    {
        "id": "fzk_sealed_count",
        "model_key": "fzk_haus",
        "category": "Enclosure & Partitioning",
        "question": (
            "When doors and windows act as closed sealing membranes, how many distinct "
            "main interior void regions appear in the building?\n"
            "A) 1\n"
            "B) 4\n"
            "C) 9\n"
            "D) 16"
        ),
        "answer": "B",
    },
    {
        "id": "fzk_floor_link",
        "model_key": "fzk_haus",
        "category": "Verticality & Connectivity",
        "question": (
            "In this house, is the ground-floor (F1) right-hand room separated from the "
            "second floor (F2) by a solid floor slab when doors are sealed?\n"
            "A) Yes, it forms an isolated lower region separated by the slab and door\n"
            "B) No, there is no slab anywhere in the house\n"
            "C) No, the entire second floor is open outdoors\n"
            "D) Cannot exist because it is a single-storey house"
        ),
        "answer": "A",
    },
    {
        "id": "fzk_counterfactual_w2",
        "model_key": "fzk_haus",
        "category": "Counterfactual",
        "question": (
            "On the ground-floor plan (z = 1.45 m), wall W2 is the interior vertical wall "
            "at X ≈ 7.5 m, Y ∈ [5, 10] m. If W2 is virtually removed (with doors still sealed), "
            "what happens to the number of separate sealed interior void regions?\n"
            "A) It drops (adjacent rooms merge into fewer regions)\n"
            "B) It doubles\n"
            "C) It stays exactly unchanged because W2 is an exterior roof beam\n"
            "D) It becomes zero"
        ),
        "answer": "A",
    },
    {
        "id": "duplex_unit_separation",
        "model_key": "duplex",
        "category": "Topology & Separation",
        "question": (
            "Looking across the vertical section of this duplex building (width X ≈ 0 to 8.8 m), "
            "how are the left half and right half related when interior doors are open?\n"
            "A) They are one single open loft with no dividing wall\n"
            "B) They form two separate primary dwelling voids divided by a central party wall\n"
            "C) Only the right half has an interior space\n"
            "D) The building has only one level"
        ),
        "answer": "B",
    },
    {
        "id": "duplex_storeys",
        "model_key": "duplex",
        "category": "Verticality & Connectivity",
        "question": (
            "How many main habitable above-ground storeys (excluding the foundation level "
            "below z = 0 m and the top roof line) does this duplex building have?\n"
            "A) 1\n"
            "B) 2\n"
            "C) 4\n"
            "D) 6"
        ),
        "answer": "B",
    },
    {
        "id": "duplex_sealed_vs_open",
        "model_key": "duplex",
        "category": "Enclosure & Partitioning",
        "question": (
            "In this duplex building, how does the number of distinct interior void regions "
            "change when switching from Sealed Portals (doors closed) to Open Portals (doors open)?\n"
            "A) It increases sharply\n"
            "B) It decreases noticeably because rooms within each unit merge together\n"
            "C) It stays identical\n"
            "D) It drops to 0"
        ),
        "answer": "B",
    },
    {
        "id": "duplex_aspect_ratio",
        "model_key": "duplex",
        "category": "Spatial Layout",
        "question": (
            "What is the approximate overall horizontal footprint proportion of this duplex "
            "building (X span vs. Y span)?\n"
            "A) Almost square (X ≈ Y)\n"
            "B) Much wider in X than long in Y (X > 2 × Y)\n"
            "C) Elongated along Y (Y is roughly 3× longer than X)\n"
            "D) Circular"
        ),
        "answer": "C",
    },
]

CONDITIONS = ["direct", "multiview", "cosr_no_void", "cosr_void"]
CONDITION_LABELS = {
    "direct": "Direct\n(1 Solid View)",
    "multiview": "Multi-view\n(3 Solid Views)",
    "cosr_no_void": "CoSR\n(Plan+Sec+Axon)",
    "cosr_void": "CoSR + Void\n(Seeing the Void)",
}


def _select_images(model_key: str, condition: str) -> List[Path]:
    d = VIEWS_DIR / model_key
    if condition == "direct":
        return [d / "axon_1.png"]
    if condition == "multiview":
        return [d / "axon_1.png", d / "axon_2.png", d / "axon_3.png"]
    if condition == "cosr_no_void":
        return [d / "axon_1.png", d / "plan.png", d / "section.png"]
    if condition == "cosr_void":
        return [
            d / "plan.png",
            d / "section.png",
            d / "void_section_sealed.png",
            d / "void_section_open.png",
            d / "void_axon.png",
        ]
    raise ValueError(condition)


def _extract_choice(text: str) -> str:
    m = re.match(r"^\s*\**([A-D])\b", text.strip(), flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-D])\)", text)
    if m2:
        return m2.group(1).upper()
    m3 = re.search(r"\banswer\s*[:is]*\s*([A-D])\b", text, flags=re.IGNORECASE)
    if m3:
        return m3.group(1).upper()
    return "?"


def plot_results(records: List[Dict], models: List[str], out_path: Path):
    font_used = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(8.6, 4.9))

    x = np.arange(len(CONDITIONS))
    width = 0.72 / max(1, len(models))
    palette = ["#2A9D8F", "#457B9D", "#E76F51", "#6D597A"]

    for i, m in enumerate(models):
        accs = []
        for cond in CONDITIONS:
            sub = [r for r in records if r["model"] == m and r["condition"] == cond]
            acc = (sum(1 for r in sub if r["correct"]) / len(sub) * 100.0) if sub else 0.0
            accs.append(acc)
        offset = (i - (len(models) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            accs,
            width=width * 0.92,
            label=m,
            color=palette[i % len(palette)],
            edgecolor="#1F2937",
            linewidth=0.7,
        )
        for bar, val in zip(bars, accs):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.8,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in CONDITIONS])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        "Pilot Real-BIM Spatial Reasoning Benchmark (n = 8 Verified Questions)",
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
    print(f"Saved plot ({font_used}) -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gemma3:4b", "qwen2.5vl:7b"],
        help="Ollama VLM models to evaluate.",
    )
    parser.add_argument(
        "--regen-views",
        action="store_true",
        help="Regenerate PNG views before running evaluation.",
    )
    args = parser.parse_args()

    if args.regen_views or not (VIEWS_DIR / "fzk_haus" / "void_axon.png").exists():
        generate_eval_views()

    records: List[Dict] = []
    for model in args.models:
        print(f"\n=== Evaluating model: {model} ===")
        for cond in CONDITIONS:
            correct = 0
            total_s = 0.0
            for q in QUESTIONS:
                imgs = _select_images(q["model_key"], cond)
                res = query_ollama_vlm(
                    model=model,
                    prompt=q["question"],
                    image_paths=imgs,
                    system=SYSTEM_PROMPT,
                    temperature=0.0,
                    num_predict=80,
                )
                pred = _extract_choice(res["content"])
                ok = pred == q["answer"]
                correct += int(ok)
                total_s += res["elapsed_s"]
                records.append(
                    {
                        "model": model,
                        "condition": cond,
                        "question_id": q["id"],
                        "category": q["category"],
                        "gold": q["answer"],
                        "pred": pred,
                        "correct": ok,
                        "elapsed_s": res["elapsed_s"],
                        "response": res["content"],
                    }
                )
            acc = correct / len(QUESTIONS) * 100.0
            print(f"  {cond:14s}: {correct}/{len(QUESTIONS)} ({acc:5.1f}%) | avg {total_s/len(QUESTIONS):.2f}s/q")

    out_json = OUTPUT_DIR / "eval_results.json"
    out_json.write_text(json.dumps(records, indent=2, ensure_ascii=False))
    print(f"\nSaved raw records -> {out_json}")

    out_png = OUTPUT_DIR / "eval_accuracy_comparison.png"
    plot_results(records, args.models, out_png)


if __name__ == "__main__":
    main()
