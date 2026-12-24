"""Genuine Multi-Turn Architectural Chain of Thought (CoSR) Agent.

A frozen local Ollama VLM iteratively:
  1. Inspects the accumulated visual evidence I_{0:t}
  2. Reasons about what geometric/topological ambiguity remains ("thought")
  3. Invokes an evidence-only architectural representation tool (returns PNG ONLY —
     zero symbolic answers, connectivity booleans, or room lists!)
  4. Terminates with an answer citing the evidence step indices it relied on.

Supports two action-space modes for clean controlled comparison:
  - view_only : camera rotation/elevation only (`axon`)  [CoV/Think3D-style]
  - cosr      : `axon`, `plan`, `section`, `void_plan`, `void_section` (Pure Void)
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import textwrap
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CURATED_IFCS, OUTPUT_DIR, configure_matplotlib
from src.ifc_loader import BuildingScene, load_ifc_scene
from src.ollama_client import OLLAMA_CHAT_URL
from src.renderer import (
    draw_axonometric_on_ax,
    draw_plan_on_ax,
    draw_section_on_ax,
    draw_void_section_on_ax,
)
from src.void_engine import VoidVolume, compute_spatial_inversion


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _extract_json(text: str) -> Dict:
    """Robustly parse the first JSON object emitted by the VLM."""
    cleaned = text.strip()
    # Strip markdown fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {"thought": cleaned[:160], "action": "invalid"}


def _build_system_prompt(mode: str, scene: BuildingScene) -> str:
    b = scene.bounds
    storeys = ", ".join(f"{s.name}: z={s.elevation:.2f}m" for s in scene.storeys)
    bounds_txt = f"X=[{b[0,0]:.1f}, {b[1,0]:.1f}]m, Y=[{b[0,1]:.1f}, {b[1,1]:.1f}]m, Z=[{b[0,2]:.1f}, {b[1,2]:.1f}]m"

    if mode == "view_only":
        tools = (
            '- {"thought": "...", "action": "axon", "azim": <deg -180..180>, "elev": <deg 5..80>}\n'
            '- {"thought": "...", "action": "answer", "choice": "YES"|"NO", "evidence_steps": [idx,...], "reason": "..."}'
        )
    elif mode == "cosr_solid":
        tools = (
            '- {"thought": "...", "action": "axon", "azim": <deg>, "elev": <deg>}  (exterior solid view)\n'
            '- {"thought": "...", "action": "plan", "z": <meters>}  (horizontal cut; dark=wall, orange=door, blue=window)\n'
            '- {"thought": "...", "action": "section", "axis": "x"|"y", "coord": <meters>}  (vertical cut; dark=wall/slab, orange=door)\n'
            '- {"thought": "...", "action": "answer", "choice": "YES"|"NO", "evidence_steps": [idx,...], "reason": "..."}'
        )
    elif mode == "cosr_labeled":
        tools = (
            '- {"thought": "...", "action": "axon", "azim": <deg>, "elev": <deg>}  (exterior solid view)\n'
            '- {"thought": "...", "action": "plan", "z": <meters>}  (horizontal cut; dark=wall, orange=door, blue=window)\n'
            '- {"thought": "...", "action": "section", "axis": "x"|"y", "coord": <meters>}  (vertical cut; dark=wall/slab, orange=door)\n'
            '- {"thought": "...", "action": "void_plan", "z": <meters>, "sealed": true|false}  (symbolic-assisted void: DISTINCT color = disconnected region, SAME color = connected; dark=wall, gray=door/window)\n'
            '- {"thought": "...", "action": "void_section", "axis": "x"|"y", "coord": <meters>, "sealed": true|false}  (vertical symbolic-assisted void: same color = connected)\n'
            '- {"thought": "...", "action": "answer", "choice": "YES"|"NO", "evidence_steps": [idx,...], "reason": "..."}'
        )
    else:
        tools = (
            '- {"thought": "...", "action": "axon", "azim": <deg>, "elev": <deg>}  (exterior solid view)\n'
            '- {"thought": "...", "action": "plan", "z": <meters>}  (horizontal cut; dark=wall, orange=door, blue=window)\n'
            '- {"thought": "...", "action": "section", "axis": "x"|"y", "coord": <meters>}  (vertical cut; dark=wall/slab, orange=door)\n'
            '- {"thought": "...", "action": "void_plan", "z": <meters>, "sealed": true|false}  (pure figure-ground inversion: teal=ALL interior air, dark=solid wall, gray=door/window; sealed=doors closed)\n'
            '- {"thought": "...", "action": "void_section", "axis": "x"|"y", "coord": <meters>, "sealed": true|false}  (vertical figure-ground inversion showing vertical openings/slabs)\n'
            '- {"thought": "...", "action": "answer", "choice": "YES"|"NO", "evidence_steps": [idx,...], "reason": "..."}'
        )

    return (
        "You are an architectural spatial reasoning agent using Chain of Spatial Representations (CoSR).\n"
        f"Building geometry bounds: {bounds_txt}. Storeys: {storeys}.\n"
        "You MUST respond with EXACTLY ONE JSON object per turn (no extra prose outside JSON).\n"
        "Available actions (images ONLY — no symbolic answers are returned):\n"
        f"{tools}\n"
        "Strategy: Never guess from an exterior solid view alone if interior topology is occluded. "
        "Choose informative representation transformations step by step to gather visual evidence, "
        "then call `answer` citing which step image(s) support your conclusion."
    )


def _execute_tool(
    action_obj: Dict,
    scene: BuildingScene,
    void_cache: Dict[bool, VoidVolume],
    out_dir: Path,
    step_idx: int,
    markers: Optional[List[Tuple[float, float, float, str]]] = None,
    uniform_void: bool = True,
) -> Tuple[Path, str]:
    """Execute an evidence-only rendering action and save PNG."""
    act = str(action_obj.get("action", "")).lower()
    b = scene.bounds
    out_path = out_dir / f"step_{step_idx}_{act}.png"

    def _draw_markers(ax, axes_idx: Tuple[int, int], slice_axis: Optional[str] = None, slice_coord: Optional[float] = None):
        if not markers:
            return
        for x, y, z, lbl in markers:
            coords = (x, y, z)
            if slice_axis is not None and slice_coord is not None:
                aidx = {"x": 0, "y": 1, "z": 2}[slice_axis]
                if abs(coords[aidx] - slice_coord) > 1.8:
                    continue
            u, v = coords[axes_idx[0]], coords[axes_idx[1]]
            ax.scatter([u], [v], s=145, c=["#111827"], edgecolors="white", linewidths=1.8, zorder=12)
            ax.text(u, v, lbl, color="white", fontweight="bold", fontsize=8.0, ha="center", va="center", zorder=13)

    def _to_float(val, default: float) -> float:
        if isinstance(val, (list, tuple)) and val:
            return _to_float(val[0], default)
        try:
            return float(val)
        except Exception:
            return default

    if act == "axon":
        az = float(np.clip(_to_float(action_obj.get("azim", -52), -52.0), -180, 180))
        el = float(np.clip(_to_float(action_obj.get("elev", 28), 28.0), 5, 85))
        fig = plt.figure(figsize=(5.0, 4.2))
        ax = fig.add_subplot(111, projection="3d")
        draw_axonometric_on_ax(ax, scene, azim=az, elev=el, title=f"Step {step_idx}: Axon (az={az:.0f}°, el={el:.0f}°)")
        desc = f"axon(azim={az:.0f}, elev={el:.0f})"
    elif act == "plan":
        z = float(np.clip(_to_float(action_obj.get("z", 1.45), 1.45), b[0, 2] + 0.2, b[1, 2] - 0.2))
        fig, ax = plt.subplots(figsize=(5.0, 4.2))
        draw_plan_on_ax(ax, scene, z=z, show_som=True, title=f"Step {step_idx}: Plan (z = {z:.2f} m)")
        _draw_markers(ax, (0, 1), "z", z)
        desc = f"plan(z={z:.2f})"
    elif act == "section":
        axis = str(action_obj.get("axis", "y")).lower()
        axis = "x" if axis == "x" else "y"
        aidx = 0 if axis == "x" else 1
        default_c = float(0.5 * (b[0, aidx] + b[1, aidx]))
        coord = float(np.clip(_to_float(action_obj.get("coord", default_c), default_c), b[0, aidx] + 0.2, b[1, aidx] - 0.2))
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        draw_section_on_ax(ax, scene, axis=axis, coord=coord, title=f"Step {step_idx}: Section ({axis.upper()} = {coord:.2f} m)")
        _draw_markers(ax, (1, 2) if axis == "x" else (0, 2), axis, coord)
        desc = f"section({axis}={coord:.2f})"
    elif act in ("void_plan", "void_section"):
        sealed = bool(action_obj.get("sealed", True))
        vres = void_cache[sealed]
        if act == "void_plan":
            axis = "z"
            coord = float(np.clip(_to_float(action_obj.get("z", 1.45), 1.45), b[0, 2] + 0.2, b[1, 2] - 0.2))
            axes_idx = (0, 1)
            desc = f"void_plan(z={coord:.2f}, sealed={sealed})"
        else:
            axis = "x" if str(action_obj.get("axis", "y")).lower() == "x" else "y"
            aidx = 0 if axis == "x" else 1
            default_c = float(0.5 * (b[0, aidx] + b[1, aidx]))
            coord = float(np.clip(_to_float(action_obj.get("coord", default_c), default_c), b[0, aidx] + 0.2, b[1, aidx] - 0.2))
            axes_idx = (1, 2) if axis == "x" else (0, 2)
            desc = f"void_section({axis}={coord:.2f}, sealed={sealed})"
        fig, ax = plt.subplots(figsize=(5.0, 4.1))
        mode_lbl = "Sealed" if sealed else "Open"
        vtype = "Pure Void" if uniform_void else "Labeled Void"
        draw_void_section_on_ax(
            ax, scene, vres, axis=axis, coord=coord,
            title=f"Step {step_idx}: {vtype} ({axis.upper()}={coord:.2f}m, {mode_lbl})",
            uniform_color=uniform_void,
        )
        _draw_markers(ax, axes_idx, axis, coord)
    else:
        raise ValueError(f"Unsupported action: {act}")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path, desc


def _chat_turn(model: str, messages: List[Dict], num_predict: int = 220) -> Tuple[str, float]:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": num_predict},
    }
    t0 = time.perf_counter()
    resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=240)
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    return str(resp.json().get("message", {}).get("content", "")).strip(), elapsed


def render_trace_storyboard(trace: Dict, out_path: Path):
    """Render a horizontal Cell Press *Patterns*-style visual CoT storyboard."""
    configure_matplotlib()
    steps = trace["steps"]
    n_imgs = len(steps)
    fig, axes = plt.subplots(1, n_imgs, figsize=(4.2 * n_imgs, 4.9))
    if n_imgs == 1:
        axes = [axes]

    verdict = "CORRECT" if trace.get("correct") else "INCORRECT"
    title_color = "#15803D" if trace.get("correct") else "#B91C1C"
    fig.suptitle(
        f"Architectural CoT Trace — {trace['model']} ({trace['mode']}) | "
        f"Pred: {trace['pred']} / Gold: {trace['gold']} [{verdict}]",
        fontsize=12.5,
        fontweight="bold",
        color=title_color,
        y=0.97,
    )

    for ax, st in zip(axes, steps):
        img = plt.imread(st["image"])
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.9)
        ax.set_title(f"Step {st['step']}: {st['label']}", fontsize=9.8, fontweight="bold", pad=6)
        thought_wrap = textwrap.fill(st.get("thought", ""), width=42)
        ax.set_xlabel(thought_wrap, fontsize=7.6, color="#374151", labelpad=6)

    ans_note = textwrap.fill(
        f"Question: {trace['question']}   |   Final Answer ({trace['pred']}): {trace.get('final_reason', '')}",
        width=135,
    )
    fig.text(0.5, 0.015, ans_note, ha="center", va="bottom", fontsize=8.3, color="#111827",
             bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1", lw=0.8))
    plt.tight_layout(rect=[0.0, 0.08, 1.0, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved Visual CoT storyboard -> {out_path}")


def run_agent_episode(
    model: str,
    scene: BuildingScene,
    question: str,
    gold: str,
    mode: str = "cosr",
    max_steps: int = 4,
    markers: Optional[List[Tuple[float, float, float, str]]] = None,
    run_name: str = "demo",
) -> Dict:
    configure_matplotlib()
    out_dir = OUTPUT_DIR / "cosr_traces" / f"{run_name}_{mode}_{model.replace(':', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if "duplex" in scene.name.lower():
        pitch = 0.24
    elif "institute" in scene.name.lower():
        pitch = 0.32
    elif "office" in scene.name.lower():
        pitch = 0.36
    elif "smiley" in scene.name.lower():
        pitch = 0.38
    else:
        pitch = 0.22
    void_cache = {
        True: compute_spatial_inversion(scene, pitch=pitch, sealed_portals=True),
        False: compute_spatial_inversion(scene, pitch=pitch, sealed_portals=False),
    }

    # Step 0: always start from the EXACT SAME occluded exterior solid view
    init_img, init_desc = _execute_tool(
        {"action": "axon", "azim": -52, "elev": 28}, scene, void_cache, out_dir, 0, markers=None
    )

    system_prompt = _build_system_prompt(mode, scene)
    messages: List[Dict] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                "Step 0 image attached (exterior solid view only). "
                "Decide your next representation tool call or answer in JSON."
            ),
            "images": [_b64(init_img)],
        },
    ]

    steps_log: List[Dict] = [
        {
            "step": 0,
            "label": "Initial Exterior View",
            "image": str(init_img),
            "thought": "Starting observation (occluded exterior solid massing).",
        }
    ]
    pred = "?"
    final_reason = ""
    total_s = 0.0

    for t in range(1, max_steps + 1):
        raw, dt = _chat_turn(model, messages, num_predict=220)
        total_s += dt
        obj = _extract_json(raw)
        act = str(obj.get("action", "invalid")).lower()
        thought = str(obj.get("thought", "")).strip()
        print(f"  [Turn {t} | {dt:.2f}s] action={act} | thought={thought[:95]}", flush=True)

        if act == "answer":
            choice = str(obj.get("choice", "?")).strip().upper()
            pred = "YES" if choice.startswith("Y") else ("NO" if choice.startswith("N") else "?")
            final_reason = str(obj.get("reason", thought))
            steps_log[-1]["thought"] = f"(→ Final Answer: {pred}) {thought[:110]}"
            break

        if mode == "view_only":
            allowed = {"axon"}
        elif mode == "cosr_solid":
            allowed = {"axon", "plan", "section"}
        else:
            allowed = {"axon", "plan", "section", "void_plan", "void_section"}
        if act not in allowed:
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"Invalid or disallowed action '{act}'. Choose from {sorted(allowed)} or 'answer' in JSON.",
            })
            continue

        img_path, desc = _execute_tool(
            obj, scene, void_cache, out_dir, t, markers=markers,
            uniform_void=(mode != "cosr_labeled"),
        )
        steps_log.append({
            "step": t,
            "label": desc,
            "image": str(img_path),
            "thought": thought,
        })
        messages.append({"role": "assistant", "content": raw})
        extra = " You have reached the tool budget; you MUST call `answer` now." if t == max_steps else " Inspect the new image and either invoke another tool or call `answer`."
        messages.append({
            "role": "user",
            "content": f"Step {t} rendered: {desc}.{extra}",
            "images": [_b64(img_path)],
        })

    # If budget exhausted without calling answer, ask one final forced answer turn
    if pred == "?":
        messages.append({
            "role": "user",
            "content": 'Budget exhausted. Respond NOW with JSON ONLY: {"thought": "...", "action": "answer", "choice": "YES" or "NO", "evidence_steps": [1], "reason": "..."}',
        })
        raw, dt = _chat_turn(model, messages, num_predict=160)
        total_s += dt
        obj = _extract_json(raw)
        choice = str(obj.get("choice", raw)).strip().upper()
        pred = "YES" if "YES" in choice[:20] else ("NO" if "NO" in choice[:20] else "?")
        final_reason = str(obj.get("reason", obj.get("thought", raw[:140])))

    trace = {
        "run_name": run_name,
        "model": model,
        "mode": mode,
        "question": question,
        "gold": gold,
        "pred": pred,
        "correct": pred == gold,
        "num_tool_steps": len(steps_log) - 1,
        "total_elapsed_s": round(total_s, 2),
        "final_reason": final_reason,
        "steps": steps_log,
    }
    (out_dir / "trace.json").write_text(json.dumps(trace, indent=2, ensure_ascii=False))
    render_trace_storyboard(trace, OUTPUT_DIR / f"cot_trace_{run_name}_{mode}_{model.replace(':', '_')}.png")
    print(f"  => Result: pred={pred} gold={gold} correct={trace['correct']} | steps={trace['num_tool_steps']} | {total_s:.1f}s")
    return trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5vl:7b")
    parser.add_argument("--mode", choices=["view_only", "cosr", "both"], default="both")
    parser.add_argument("--max-steps", type=int, default=3)
    args = parser.parse_args()

    scene = load_ifc_scene(CURATED_IFCS["fzk_haus"])
    # Programmatically verified task on AC20-FZK-Haus:
    # A=(9.8, 5.22, 1.45) [F1 right room] vs B=(9.8, 5.22, 4.20) [F2 above] under sealed doors -> separated by slab (NO)!
    question = (
        "Point A is at (x=9.8, y=5.2, z=1.45 m) on the ground floor and Point B is directly above it "
        "at (x=9.8, y=5.2, z=4.20 m) on the upper floor. Under sealed doors, is there a direct "
        "vertical opening connecting A and B without crossing a solid floor slab? Answer YES or NO."
    )
    markers = [(9.8, 5.22, 1.45, "A"), (9.8, 5.22, 4.20, "B")]

    modes = ["view_only", "cosr"] if args.mode == "both" else [args.mode]
    for m in modes:
        print(f"\n=== Running [{m}] with {args.model} on AC20-FZK-Haus ===")
        run_agent_episode(
            model=args.model,
            scene=scene,
            question=question,
            gold="NO",
            mode=m,
            max_steps=args.max_steps,
            markers=markers,
            run_name="fzk_vertical_slab",
        )


if __name__ == "__main__":
    main()
