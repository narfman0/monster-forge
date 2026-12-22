#!/usr/bin/env python3
"""Build, export and promote many built creatures in parallel; one line per creature in out/srd-built/_batch.log.

    python3 tools/build/batch.py <id> [<id> ...] [--jobs 4] [--stages make,look,export,lookgame] [--no-promote]
    python3 tools/build/batch.py --wave 2 --jobs 6          # every recipe of a wave in data/build_plan.json

Each creature: tools/build/run.sh <id> <stages>, then tools/build/promote.py <id> (QA, LODs, rig, clips) under a clean
environment with the forge venv. A failure is logged and the batch goes on. Builds are mostly single-threaded numpy,
so several run side by side; memory peaks near 6 GB for a big furred creature.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
LOG = ROOT / "out" / "srd-built" / "_batch.log"
VENV = Path.home() / ".cache" / "mf-venv" / "bin" / "python"


def one(mid, stages, promote):
    t0 = time.time()
    env = {"HOME": str(Path.home()), "PATH": "/usr/bin:/bin"}
    r = subprocess.run([str(ROOT / "tools" / "build" / "run.sh"), mid, stages], capture_output=True, text=True, cwd=ROOT)
    ok = r.returncode == 0
    msg = (r.stdout + r.stderr).strip().splitlines()[-1:] if not ok else []
    if ok and promote:
        p = subprocess.run([str(VENV), str(ROOT / "tools" / "build" / "promote.py"), mid], capture_output=True, text=True, cwd=ROOT,
                           env=dict(env, PIL_PYTHON=str(VENV)))
        ok = p.returncode == 0
        msg = (p.stdout + p.stderr).strip().splitlines()[-1:]
    line = f"{time.strftime('%H:%M:%S')} {'OK' if ok else 'FAILED'} {mid} {round(time.time() - t0)}s {' '.join(msg)[:300]}"
    with open(LOG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--wave", type=int)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--stages", default="make,look,export,lookgame")
    ap.add_argument("--no-promote", action="store_true")
    a = ap.parse_args()
    ids = list(a.ids)
    if a.wave is not None:
        plan = json.loads((ROOT / "data" / "build_plan.json").read_text())["monsters"]
        ids += [k for k, v in plan.items() if v["wave"] == a.wave and (ROOT / "tools" / "build" / "recipes" / f"{k}.py").exists()]
    missing = [i for i in ids if not (ROOT / "tools" / "build" / "recipes" / f"{i}.py").exists()]
    if missing:
        sys.exit(f"no recipe for {missing}")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda i: one(i, a.stages, not a.no_promote), ids))
    print(f"done: {sum(res)} OK, {len(res) - sum(res)} FAILED of {len(res)}")
    return 0 if all(res) else 1


if __name__ == "__main__":
    sys.exit(main())
