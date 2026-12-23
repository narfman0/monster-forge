"""Audit the Blender-built creatures against the goal: a textured game mesh within budget, a rig, animation clips.

    ~/.cache/mf-venv/bin/python tools/build/audit.py            # table of problems + totals
    ~/.cache/mf-venv/bin/python tools/build/audit.py --all      # every creature

Checks per creature in out/srd-built/<id>/:
  built     game.glb + game.json exist (export ran)
  budget    game.json tris <= the size budget x 1.05
  texture   textures_gen/base.png covers the UVs and isn't flat; AO isn't black where base is (an inside-out part bakes
            black AO and a black game mesh)
  rig       model_rigged.glb exists
  clips     anims/*.glb: at least idle and one of walk/run/swim/fly/hover, plus an attack (attack_melee or attack_special), hit, death; humanoids must
            carry the retargeted UAL clips (the forge falls back to A-pose procedural ones when the skin stretches)
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

MF = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(MF, "out", "srd-built")
PLAN = json.load(open(os.path.join(MF, "data", "build_plan.json")))["monsters"]
BUDGET = {"tiny": 12500, "small": 20000, "medium": 30000, "large": 37500, "huge": 50000, "gargantuan": 62500}
MOVE = {"walk", "run", "swim", "fly", "hover", "slither", "crawl", "burrow"}
STRETCH_MAX = 7.0          # skin stretch p99.9 per clip (tools/build/stretch.py); the forge's UAL gate is 7 (10 for death)


def check(mid):
    d = os.path.join(OUT, mid)
    p = []
    gj = os.path.join(d, "game.json")
    if not os.path.exists(gj) or not os.path.exists(os.path.join(d, "game.glb")):
        return ["not built"], {}
    g = json.load(open(gj))
    size = PLAN.get(mid, {}).get("size", "medium")
    if g.get("tris", 0) > BUDGET.get(size, 30000) * 1.05:
        p.append(f"tris {g['tris']} > {BUDGET.get(size)}")
    tx = os.path.join(d, "textures_gen")
    if not os.path.exists(os.path.join(tx, "base.png")):
        tx = os.path.join(d, "textures")
    try:
        b = np.asarray(Image.open(os.path.join(tx, "base.png")).convert("RGB").resize((256, 256))).astype(int)
        cov = b.max(2) > 3
        if cov.mean() < 0.15:
            p.append(f"base covers {cov.mean():.2f}")
        elif b[cov].std() < 4:
            p.append("base flat")
        ap = os.path.join(tx, "ao.png")
        if os.path.exists(ap):
            a = np.asarray(Image.open(ap).convert("L").resize((256, 256)))
            black = float((a[cov] < 25).mean())
            if black > 0.6:
                p.append(f"AO black {black:.2f} (inside-out part?)")
    except (OSError, ValueError) as e:
        p.append(f"textures: {e}")
    if not os.path.exists(os.path.join(d, "model_rigged.glb")):
        p.append("no rig")
    clips = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(d, "anims", "*.glb"))}
    need = {"idle", "hit", "death"}
    if not clips:
        p.append("no clips")
    else:
        miss = need - clips
        if not any(c.startswith("attack") for c in clips):      # attack_melee, or attack_special for a creature with
            miss.add("attack_melee")                             # no melee attack (shrieker, seahorse)
        if miss:
            p.append("missing " + ",".join(sorted(miss)))
        if not clips & MOVE:
            p.append("no locomotion clip")
    sj = os.path.join(d, "anims", "stretch.json")
    if clips and not (os.path.exists(sj) and os.path.getmtime(sj) >= os.path.getmtime(os.path.join(d, "model_rigged.glb"))):
        p.append("stretch unmeasured (tools/build/stretch.py)")
    elif clips:
        bad = {c: v["p999"] for c, v in json.load(open(sj)).items() if v["p999"] > (10.0 if c == "death" else STRETCH_MAX)}
        if bad:
            p.append("stretch " + ", ".join(f"{c} {v}" for c, v in sorted(bad.items())))
    if PLAN.get(mid, {}).get("body_plan") in ("biped", "winged_biped") and clips:     # UAL clips, not the A-pose fallback
        wj = os.path.join(d, "anims", "walk.json")
        if os.path.exists(wj) and '"ual_clip"' not in open(wj).read():
            uj = os.path.join(d, "anims_ual", "ual.json")
            why = json.load(open(uj)).get("clips", {}).get("walk", {}).get("why", []) if os.path.exists(uj) else []
            p.append("procedural walk (UAL rejected: " + ("; ".join(why) or "?") + ")")
    return p, {"tris": g.get("tris"), "clips": len(clips)}


def main():
    ids = sorted(PLAN)
    rows, done, built = [], 0, 0
    for mid in ids:
        probs, info = check(mid)
        if probs != ["not built"]:
            built += 1
            if not probs:
                done += 1
        if probs and (probs != ["not built"] or "--all" in sys.argv):
            rows.append((mid, probs))
    for mid, probs in rows:
        if probs != ["not built"] or "--all" in sys.argv:
            print(f"{mid:32s} {'; '.join(probs)}")
    print(f"\n{len(ids)} SRD creatures: {built} exported, {done} pass every check (textured, in budget, rigged, animated)")


if __name__ == "__main__":
    main()
