#!/usr/bin/env bash
# Headless Blender for the Blender-built route:  tools/build/bl.sh tools/build/make.py -- goblin-warrior [fast]
#  - clean environment: otherwise Blender's Python resolves to whatever venv is active, has no numpy, glTF fails
#  - prefers a blender.org build (MF_BLENDER, else the newest ~/.cache/*/blender-*-linux-x64/blender: its own colour
#    config, OptiX on a GPU box); the distro package gets a colour config its older OpenColorIO can read, or every
#    sRGB texture renders pale
#  - only these variables reach the script: PX SPP DEVICE FAST VIEWS TEX MF_OUT BAKE_REACH (plus TMPDIR)
OFF="${MF_BLENDER:-$(ls -d "$HOME"/.cache/*/blender-*-linux-x64/blender 2>/dev/null | sort -V | tail -1)}"
#  - Blender's temp files (Cycles tile buffers, 0.2-0.5 GB each) go to disk, not the RAM-backed /tmp: a killed Blender
#    leaves its blender_* dir behind, and on tmpfs those piled up to 8.6 GB and caused more OOM kills
MFTMP="$HOME/.cache/mf-tmp"; mkdir -p "$MFTMP"; find "$MFTMP" -maxdepth 1 -name 'blender_*' -mmin +720 -exec rm -rf {} + 2>/dev/null
PASS=(HOME="$HOME" PATH=/usr/bin:/bin TMPDIR="$MFTMP" PX="$PX" SPP="$SPP" DEVICE="${DEVICE:-CPU}" FAST="$FAST" VIEWS="$VIEWS" TEX="$TEX" MF_OUT="$MF_OUT" BAKE_REACH="$BAKE_REACH")
if [ -n "$OFF" ] && [ -x "$OFF" ]; then exec env -i "${PASS[@]}" "$OFF" -b --factory-startup -P "$@"; fi
OC="$HOME/.cache/monster-forge-scratch/ocio"
if [ ! -f "$OC/config.ocio" ]; then
  src=$(ls -d /usr/share/blender/*/datafiles/colormanagement 2>/dev/null | sort -V | tail -1)
  mkdir -p "$OC" && cp -r "$src"/* "$OC/" && sed -i 's/^ocio_profile_version: 2.5/ocio_profile_version: 2.4/' "$OC/config.ocio"
fi
exec env -i "${PASS[@]}" OCIO="$OC/config.ocio" blender -b --factory-startup -P "$@" 2> >(grep -v "OpenColorIO Warning" >&2)
