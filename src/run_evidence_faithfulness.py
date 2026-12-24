"""Evidence Faithfulness Causal Ablation for `cosr_labeled` (qwen2.5vl:32b).

For every task in our 5-building benchmark (n = 24):
  - Full CoSR + Labeled Void : already saved (`patterns_5bldg_32b_merged.json`)
  - Ablated (Evidence Removed): feed ONLY the initial Step 0 exterior solid view
    (no intermediate Plan / Section / Void evidence!) to the EXACT same model.

Directly measures whether `cosr_labeled` actually reads its generated visual
evidence rather than hallucinating from the question text.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import OUTPUT_DIR, configure_matplotlib
from src.ollama_client import query_ollama_vlm

SYSTEM_PROMPT = (
    "You are an architectural spatial reasoning assistant. "
    "Answer the question using ONLY the provided image. "
    "Output ONLY 'YES' or 'NO' on the very first line, followed by one brief sentence."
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


def _bal_acc(recs: List[Dict]) -> float:
    ys = [r for r in recs if r["gold"] == "YES"]
    ns = [r for r in recs if r["gold"] == "NO"]
    tpr = sum(1 for r in ys if r["pred"] == "YES") / len(ys) * 100.0 if ys else 0.0
    tnr = sum(1 for r in ns if r["pred"] == "NO") / len(ns) * 100.0 if ns else 0.0
    return 0.5 * (tpr + tnr)


def main():
    model = "qwen2.5vl:32b"
    merged = json.loads((OUTPUT_DIR / "patterns_5bldg_32b_merged.json").read_text())
    full_recs = [r for r in merged if r["mode"] == "cosr_labeled"]

    print(f"Running Evidence Faithfulness ablation on {len(full_recs)} tasks ({model})...")
    abl_recs: List[Dict] = []
    for r in full_recs:
        step0_img = r["steps"][0]["image"]
        res = query_ollama_vlm(
            model=model,
            prompt=r["question"],
            image_paths=[step0_img],
            system=SYSTEM_PROMPT,
            temperature=0.0,
            num_predict=64,
        )
        pred = _extract_yesno(res["content"])
        ok = pred == r["gold"]
        abl_recs.append({
            "task_id": r["task_id"],
            "building": r.get("building", "?"),
            "gold": r["gold"],
            "full_pred": r["pred"],
            "full_correct": bool(r["correct"]),
            "pred": pred,
            "correct": ok,
            "elapsed_s": res["elapsed_s"],
            "response": res["content"],
        })
        print(f"  {r['task_id']:18s} | Full={r['pred']:3s}({'OK' if r['correct'] else 'XX'}) -> Step0Only={pred:3s}({'OK' if ok else 'XX'})", flush=True)

    full_bal = _bal_acc(full_recs)
    abl_bal = _bal_acc(abl_recs)
    full_raw = sum(1 for r in full_recs if r["correct"]) / len(full_recs) * 100.0
    abl_raw = sum(1 for r in abl_recs if r["correct"]) / len(abl_recs) * 100.0

    # Paired exact McNemar test
    full_only = sum(1 for r in abl_recs if r["full_correct"] and not r["correct"])
    abl_only = sum(1 for r in abl_recs if not r["full_correct"] and r["correct"])
    n_disc = full_only + abl_only
    p_val = float(binomtest(min(full_only, abl_only), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

    # Retention among tasks full got right
    n_full_ok = sum(1 for r in abl_recs if r["full_correct"])
    n_dropped = full_only
    drop_rate = n_dropped / n_full_ok * 100.0 if n_full_ok else 0.0

    summary = {
        "model": model,
        "n": len(full_recs),
        "full_bal_acc": round(full_bal, 2),
        "ablated_bal_acc": round(abl_bal, 2),
        "delta_bal_acc": round(abl_bal - full_bal, 2),
        "full_raw_acc": round(full_raw, 2),
        "ablated_raw_acc": round(abl_raw, 2),
        "full_only_wins": full_only,
        "ablated_only_wins": abl_only,
        "mcnemar_exact_p": round(p_val, 4),
        "n_full_correct": n_full_ok,
        "n_dropped_when_ablated": n_dropped,
        "drop_rate_pct": round(drop_rate, 1),
        "records": abl_recs,
    }
    out_json = OUTPUT_DIR / "faithfulness_ablation_32b.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n=== FAITHFULNESS SUMMARY ===")
    print(f"  Full CoSR+Labeled : BalAcc={full_bal:.1f}% (Raw {full_raw:.1f}%)")
    print(f"  Step-0 Only (Abl) : BalAcc={abl_bal:.1f}% (Raw {abl_raw:.1f}%)")
    print(f"  Delta             : {abl_bal - full_bal:+.1f}% | Drop among correct: {n_dropped}/{n_full_ok} ({drop_rate:.1f}%)")
    print(f"  Exact McNemar     : Full_only={full_only}, Abl_only={abl_only}, p={p_val:.4f}")

    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    labels = ["Step-0 Exterior Only\n(Evidence Removed)", "Full CoSR + Labeled Void\n(With Visual Chain)"]
    vals = [abl_bal, full_bal]
    colors = ["#94A3B8", "#457B9D"]
    bars = ax.bar(labels, vals, width=0.52, color=colors, edgecolor="#1F2937", lw=0.85)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.axhline(50.0, color="#DC2626", ls="--", lw=1.0, label="Chance (50%)")
    # Bracket annotation for delta & p-value
    y_br = max(vals) + 11.5
    ax.plot([0, 0, 1, 1], [y_br - 2.5, y_br, y_br, y_br - 2.5], color="#111827", lw=1.0)
    ax.text(0.5, y_br + 1.5, f"Δ = {full_bal - abl_bal:+.1f} pp  (McNemar p = {p_val:.4f})",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111827")
    ax.set_ylim(0, 102)
    ax.set_ylabel("Balanced Accuracy (%)")
    ax.set_title("Evidence Faithfulness Ablation (qwen2.5vl:32b, n = 24)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="y", ls="--", lw=0.5, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.legend(frameon=True, edgecolor="#CBD5E1", loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out_png = OUTPUT_DIR / "patterns_faithfulness_32b.png"
    fig.savefig(out_png, dpi=240)
    plt.close(fig)
    print(f"Saved faithfulness chart -> {out_png}")


if __name__ == "__main__":
    main()
