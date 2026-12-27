#!/usr/bin/env python3
"""One picture with 15 frames of the film, spread evenly from first to last.

  python tools/sheet.py films/NAME [--preview]     writes out/sheet.png
"""
import argparse, json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("film", type=Path)
ap.add_argument("--preview", action="store_true")
a = ap.parse_args()

folder = a.film / "frames" / ("preview" if a.preview else "final")
frames = sorted(folder.glob("f_*.png"))
if not frames:
    sys.exit(f"No frames in {folder}")
info = json.loads((folder / "render.json").read_text())
fps = info["fps"]
if len(frames) < info["total"]:
    print(f"Warning: only {len(frames)} of {info['total']} frames are rendered; the sheet has gaps in time")

COLS, ROWS, WIDTH, GAP, LABEL = 5, 3, 640, 12, 30
count = min(COLS * ROWS, len(frames))
picks = [frames[round(k * (len(frames) - 1) / max(count - 1, 1))] for k in range(count)]
with Image.open(picks[0]) as im:
    height = round(WIDTH * im.height / im.width)

sheet = Image.new("RGB", (COLS * (WIDTH + GAP) + GAP, ROWS * (height + LABEL + GAP) + GAP), (24, 24, 24))
draw = ImageDraw.Draw(sheet)
font = ImageFont.load_default(18)
for k, p in enumerate(picks):
    x = GAP + (k % COLS) * (WIDTH + GAP)
    y = GAP + (k // COLS) * (height + LABEL + GAP)
    with Image.open(p) as im:
        sheet.paste(im.convert("RGB").resize((WIDTH, height), Image.LANCZOS), (x, y))
    i = int(p.stem.split("_")[1])
    draw.text((x, y + height + 5), f"{i / fps:.2f} s   frame {i}", fill=(200, 200, 200), font=font)

out = a.film / "out" / "sheet.png"
out.parent.mkdir(exist_ok=True)
sheet.save(out)
print(out)
