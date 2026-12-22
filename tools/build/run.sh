#!/usr/bin/env bash
# Build, look at and export one built creature:  tools/build/run.sh <id> [stages]   stages: make,look,export,lookgame (default all)
set -e
cd "$(dirname "$0")/../.."
id="$1"; st="${2:-make,look,export,lookgame}"
L="out/srd-built/$id"; mkdir -p "$L"
run() { echo "== $1 $(date +%T)"; }
if [[ ",$st," == *",fast,"* ]]; then run fast; tools/build/bl.sh tools/build/make.py -- "$id" fast > "$L/make_fast.log" 2>&1 || { tail -20 "$L/make_fast.log"; exit 1; }; PX=${PX:-360} tools/build/bl.sh tools/build/look.py -- "$id" hero_fast > "$L/look_fast.log" 2>&1 || { tail -20 "$L/look_fast.log"; exit 1; }; fi
if [[ ",$st," == *",make,"* ]]; then run make; tools/build/bl.sh tools/build/make.py -- "$id" > "$L/make.log" 2>&1 || { tail -20 "$L/make.log"; exit 1; }; grep BUILT "$L/make.log"; fi
if [[ ",$st," == *",look,"* ]]; then run look; PX=${PX:-480} tools/build/bl.sh tools/build/look.py -- "$id" hero > "$L/look.log" 2>&1 || { tail -20 "$L/look.log"; exit 1; }; fi
if [[ ",$st," == *",export,"* ]]; then run export; tools/build/bl.sh tools/build/export_game.py -- "$id" > "$L/export.log" 2>&1 || { grep -v "^Fra:" "$L/export.log" | tail -30; exit 1; }; grep "EXPORT DONE" "$L/export.log" | cut -c1-400; fi
if [[ ",$st," == *",lookgame,"* ]]; then run lookgame; PX=${PX:-480} tools/build/bl.sh tools/build/look.py -- "$id" game > "$L/lookgame.log" 2>&1 || { tail -20 "$L/lookgame.log"; exit 1; }; fi
echo "== done $(date +%T)"
