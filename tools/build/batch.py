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


MIN_FREE_GB = 7.0           # a big furred creature peaks near 6 GB: start a job only when this much memory is free


def mem_free_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"):
            return int(l.split()[1]) / 1048576
    return 99.0


_gate = __import__("threading").Lock()


def one(mid, stages, promote):
    with _gate:                     # one job at a time waits for memory, so a burst of starts cannot all see the same free GB
        while mem_free_gb() < MIN_FREE_GB:
            time.sleep(20)
        time.sleep(15)              # let the previous job's Blender reach its working set before the next reading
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
        if ok:                      # skin stretch per clip (anims/stretch.json, read by audit.py); a failure here is not fatal
            subprocess.run([str(ROOT / "tools" / "build" / "bl.sh"), str(ROOT / "tools" / "build" / "stretch.py"), "--", mid],
                           capture_output=True, text=True, cwd=ROOT, env=env, timeout=1800)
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
    ap.add_argument("--stale-before", metavar="REV", help="add every built creature whose model_rigged.glb predates commit REV")
    ap.add_argument("--min-free", type=float, default=MIN_FREE_GB, help="GB of MemAvailable needed to start a job")
    ap.add_argument("--retry-failed", action="store_true", help="add every creature whose latest _batch.log line is FAILED")
    a = ap.parse_args()
    globals()["MIN_FREE_GB"] = a.min_free
    ids = list(a.ids)
    out = ROOT / "out" / "srd-built"
    if a.stale_before:
        t = int(subprocess.run(["git", "log", "-1", "--format=%ct", a.stale_before], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
        ids += sorted(p.parent.name for p in out.glob("*/model_rigged.glb") if p.stat().st_mtime < t)
    if a.retry_failed and LOG.exists():
        last = {}
        for l in LOG.read_text().splitlines():
            f = l.split()
            if len(f) > 2 and f[1] in ("OK", "FAILED"):
                last[f[2]] = f[1]
        ids += sorted(k for k, v in last.items() if v == "FAILED")
    ids = list(dict.fromkeys(ids))                      # dedupe, keep order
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
