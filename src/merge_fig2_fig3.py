"""Merge fig2_traces.png and fig3_triptych.png into a single publication-grade Figure 2.

Both panels depict AC20-FZK-Haus, keeping the full manuscript to exactly 6 figures
suitable for Cell Press *Patterns*.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FIG_DIR = (
    Path(__file__).resolve().parent.parent
    / "submission_patterns"
    / "cell-press-latex-template"
    / "figures"
)


def _get_font(size: int):
    for p in [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def main():
    im_top = Image.open(FIG_DIR / "fig2_traces.png").convert("RGB")
    im_bot = Image.open(FIG_DIR / "fig3_triptych.png").convert("RGB")

    # Match both to target width 3600 px preserving exact aspect ratio
    W = 3600
    h_top = round(im_top.height * (W / im_top.width))
    h_bot = round(im_bot.height * (W / im_bot.width))
    im_top = im_top.resize((W, h_top), Image.Resampling.LANCZOS)
    im_bot = im_bot.resize((W, h_bot), Image.Resampling.LANCZOS)

    hdr_h = 84
    gap = 46
    H = hdr_h + h_top + gap + hdr_h + h_bot + 24

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _get_font(44)
    ink = (34, 38, 43)       # #22262B
    rule = (205, 211, 217)   # subtle Morandi hairline

    # Top section header + image
    draw.text((28, 22), "I. Autonomous multi-turn reasoning traces (AC20-FZK-Haus, vertical slab task)", fill=ink, font=font)
    canvas.paste(im_top, (0, hdr_h))

    # Divider rule
    y_div = hdr_h + h_top + gap // 2
    draw.line([(24, y_div), (W - 24, y_div)], fill=rule, width=3)

    # Bottom section header + image
    y_bot_hdr = hdr_h + h_top + gap
    draw.text((28, y_bot_hdr + 22), "II. Separating pure visual re-encoding from symbolic pre-computation (Y = 5.22 m)", fill=ink, font=font)
    canvas.paste(im_bot, (0, y_bot_hdr + hdr_h))

    out = FIG_DIR / "fig2_traces_triptych.png"
    canvas.save(out, dpi=(280, 280))
    print(f"Saved {out} ({W}x{H}, ratio={W/H:.2f})")


if __name__ == "__main__":
    main()
