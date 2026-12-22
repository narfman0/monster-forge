#!/usr/bin/env python3
"""Hand a built creature's game.glb to the forge: import, QA, LODs, rig with its own skeleton, clips.

    python3 tools/build/promote.py <id> [<id> ...] [--stages import,lod,rig,anim]

Runs with any python3 that runs forge.py (the venv one for the stages that need numpy). Source: srd-built
(out/srd-built/<id>/, data/registry/srd-built.json, written by tools/build_plan.py). The glb goes in as an "external"
model (tools/ext_import.py, provider "built", no decimation), humanoids keep their own skeleton and get the shared
UAL clips (tools/ext_rig.py, then forge.py rig/anim); other plans go through forge.py rig/anim as usual.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))
import forge  # noqa: E402
import ext_import  # noqa: E402
import ext_rig  # noqa: E402
import sources  # noqa: E402

SOURCE = "srd-built"
HUMANOID_PLANS = {"biped", "winged_biped"}


def ext_entry(mid: str, mon: dict) -> dict:
    return {"provider": "built", "uid": mid, "title": f"{mid} (Blender build)", "author": "monster-forge tools/build",
            "license": "CC-BY-4.0", "tri_budget": 400000, "pose": "REST", "keep_props": True,
            "upright": False,                                   # built Z up, facing -Y then turned: never re-stand it
            "note": "built in Blender from tools/build/recipes/" + mid + ".py"}


def forge_stage(stage: str, mid: str) -> None:
    r = subprocess.run([sys.executable, str(TOOLS / "forge.py"), stage, mid, "--source", SOURCE, "--force"],
                       capture_output=True, text=True)
    sys.stdout.write("".join(l + "\n" for l in (r.stderr + r.stdout).splitlines() if mid in l or "rror" in l))
    if r.returncode:
        raise SystemExit(f"{mid}: {stage} failed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--stages", default="import,lod,rig,anim")
    a = ap.parse_args()
    stages = a.stages.split(",")
    subprocess.run([sys.executable, str(TOOLS / "build_plan.py")], check=True, capture_output=True)
    reg = forge.load_registry(SOURCE)
    for mid in a.ids:
        if mid not in reg:
            raise SystemExit(f"{mid}: not in the srd-built registry (no out/srd-built/{mid}/game.glb?)")
        mon = reg[mid]; ext = ext_entry(mid, mon)
        glb = forge.OUT_ROOT / SOURCE / mid / "game.glb"
        if "import" in stages:
            of = sources.overrides_dir(SOURCE) / f"{mid}.json"            # game.glb already faces +Y: no auto facing
            ov = json.loads(of.read_text()) if of.exists() else {}
            if ov.get("yaw") != 0:
                of.parent.mkdir(parents=True, exist_ok=True)
                of.write_text(json.dumps(dict(ov, yaw=0), indent=2) + "\n")
            ext_import.fetch_glb = lambda uid, glb=glb: glb       # the "download" is the local export
            ext_import.import_one(SOURCE, mon, ext, None)
        if "lod" in stages:
            forge_stage("lod", mid)
        if "rig" in stages:
            if mon["body_plan"] in HUMANOID_PLANS:
                ext_rig.run_one(SOURCE, mon, ext, map_only=False)
            else:                                                     # keep the built skeleton: it is the kept rig
                ext_rig.prep(SOURCE, mon, ext)                        # QA-framed skinned copy, rig/skintokens_rigged.glb
                d = forge.OUT_ROOT / SOURCE / mid
                shutil.copyfile(d / "rig" / "skintokens_rigged.glb", d / "rig" / "chosen.glb")
                forge_stage("rig", mid)
        if "anim" in stages:
            forge_stage("anim", mid)
            if mon["body_plan"] in HUMANOID_PLANS:                    # the UAL clips over the procedural ones
                forge_stage("promote", mid)
        man = forge.load_manifest(forge.OUT_ROOT / SOURCE / mid)
        print(mid, "promoted:", {k: bool(man.get(k)) for k in ("ext", "qa", "lod", "rig", "anim")}, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
