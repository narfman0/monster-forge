#!/usr/bin/env python3
"""Fast-build many recipes in parallel and tile their 3/4 look renders into one labelled contact sheet.

    python3 tools/build/contact.py <id> [<id> ...] [--table beasts|people|dragons] [--jobs 6] [--name NAME] [--no-build]

Writes out/srd-built/_contact/<name>.png (a grid of look/hero_fast_q.png, 5 across) and prints the failures.
Run long ones under systemd-run (Hermes terminals stop jobs after ~10 min).
"""
import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "out" / "srd-built"
VENV = Path.home() / ".cache" / "mf-venv" / "bin" / "python"


def table_ids(name):
    src = (ROOT / "tools" / "build" / f"{name}.py").read_text()
    return sorted({m for m in re.findall(r"^    \"([a-z-]+)\": (?:dict\(look=|_giant\()", src, re.M)})


def fast(mid):
    env = dict(os.environ, VIEWS="q")
    r = subprocess.run([str(ROOT / "tools" / "build" / "run.sh"), mid, "fast"], cwd=ROOT, env=env, capture_output=True, text=True)
    ok = (OUT / mid / "look" / "hero_fast_q.png").exists() and r.returncode == 0
    print(("ok " if ok else "FAILED ") + mid, flush=True)
    return mid, ok


def sheet(ids, name):
    code = f"""
from PIL import Image, ImageDraw
import math
ids = {ids!r}
W, H = 360, 480
cols = 5; rows = math.ceil(len(ids) / cols)
S = Image.new("RGB", (cols * W, rows * H), (40, 40, 44))
d = ImageDraw.Draw(S)
for i, m in enumerate(ids):
    p = "{OUT}/" + m + "/look/hero_fast_q.png"
    x, y = (i % cols) * W, (i // cols) * H
    try:
        im = Image.open(p).convert("RGB"); im.thumbnail((W, H - 24)); S.paste(im, (x + (W - im.width) // 2, y + 24))
    except Exception:
        d.text((x + 10, y + 200), "missing", fill=(255, 80, 80))
    d.text((x + 8, y + 6), m, fill=(255, 255, 255))
o = "{OUT}/_contact/{name}.png"
import os; os.makedirs(os.path.dirname(o), exist_ok=True); S.save(o); print("SHEET", o)
"""
    subprocess.run([str(VENV), "-c", code], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--table")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--name", default="contact")
    ap.add_argument("--no-build", action="store_true")
    a = ap.parse_args()
    ids = list(a.ids) + (table_ids(a.table) if a.table else [])
    if not a.no_build:
        with ThreadPoolExecutor(a.jobs) as ex:
            res = list(ex.map(fast, ids))
        bad = [m for m, ok in res if not ok]
        if bad:
            print("FAILED:", " ".join(bad))
    for k in range(0, len(ids), 20):                       # 20 per sheet: 5 x 4, readable
        sheet(ids[k:k + 20], f"{a.name}_{k // 20 + 1}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
