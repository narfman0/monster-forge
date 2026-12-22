#!/usr/bin/env bash
# Publish the game-ready Blender-built creatures into the srv asset server (http://srv.blastedstudios.com:49200).
# Run on srv after tools/sync_assets.py has pushed out/srd-built (sync_assets.py push --sources srd-built calls it).
#
#   deploy/srv/link_asset_server.sh [FORGE_OUT] [ASSET_COOKED]
#
# Hard links (the forge output and the asset server share /media/data), so it costs no disk. rsync replaces files on
# every push, so this re-links each time; a creature dir is rebuilt from scratch, which also drops stale files.
# Layout: assets/monster-forge-srd-built/<id>/{model.glb, model_lod1..3.glb, anims/<clip>.glb, thumb.png, info.json}
# model.glb is the skinned game mesh (model_rigged.glb); each anims/<clip>.glb carries the same skeleton.
set -euo pipefail
SRC="${1:-/media/data/other/monster-forge/out/srd-built}"
DST="${2:-/media/data/other/asset-server/cooked}/monster-forge-srd-built"
mkdir -p "$DST"
n=0
for d in "$SRC"/*/; do
    id=$(basename "$d")
    [ -f "$d/model_rigged.glb" ] || continue
    t="$DST/$id.tmp"
    rm -rf "$t"; mkdir -p "$t/anims"
    ln -f "$d/model_rigged.glb" "$t/model.glb"
    for k in 1 2 3; do [ -f "$d/model_rigged_lod$k.glb" ] && ln -f "$d/model_rigged_lod$k.glb" "$t/model_lod$k.glb"; done
    for c in "$d"/anims/*.glb; do [ -f "$c" ] && ln -f "$c" "$t/anims/"; done
    [ -f "$d/thumb.png" ] && ln -f "$d/thumb.png" "$t/thumb.png"
    clips=$(cd "$t/anims" && ls *.glb 2>/dev/null | sed 's/\.glb$//' | jq -R . | jq -sc .)
    printf '{"id":"%s","source":"srd-built","viewer":"http://forge.blastedstudios.com/viewer/?source=srd-built#%s","clips":%s}\n' \
        "$id" "$id" "$clips" > "$t/info.json"
    rm -rf "$DST/$id"; mv "$t" "$DST/$id"
    n=$((n + 1))
done
# drop creatures that no longer exist in the forge output
for d in "$DST"/*/; do [ -d "$SRC/$(basename "$d")" ] || rm -rf "$d"; done
# regenerate the asset index (the cooker only reindexes after a raw/ change)
docker exec asset-cooker sh -c 'COOKED_DIR=/cooked RAW_DIR=/raw OUTPUT=/cooked/index.json updateIndex.sh' >/dev/null
echo "asset server: $n creatures in $DST"
