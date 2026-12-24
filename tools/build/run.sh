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
# exports peak at 5-8 GB minutes after a job starts, so a start-time memory gate cannot stop parallel jobs meeting at the
# export: hold one of N machine-wide export slots (out/srd-built/_export_slots, default 3; flock, so batch.py, repromote.sh
# and probes all share it), then wait for EXPORT_MIN_FREE GB (default 7) before starting
exslot() {
  local n k; n=$(cat out/srd-built/_export_slots 2>/dev/null || echo 3)
  while :; do
    for ((k = 0; k < n; k++)); do
      exec 9>"out/srd-built/.export_slot_$k"
      if flock -n 9; then
        while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt "${EXPORT_MIN_FREE:-7}" ]; do sleep 20; done
        return 0
      fi
      exec 9>&-
    done
    sleep 15
  done
}
if [[ ",$st," == *",export,"* ]]; then run export; exslot; tools/build/bl.sh tools/build/export_game.py -- "$id" > "$L/export.log" 2>&1 || { grep -v "^Fra:" "$L/export.log" | tail -30; exit 1; }; exec 9>&-; grep "EXPORT DONE" "$L/export.log" | cut -c1-400; fi
if [[ ",$st," == *",lookgame,"* ]]; then run lookgame; PX=${PX:-480} tools/build/bl.sh tools/build/look.py -- "$id" game > "$L/lookgame.log" 2>&1 || { tail -20 "$L/lookgame.log"; exit 1; }; fi
echo "== done $(date +%T)"
