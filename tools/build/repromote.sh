#!/bin/bash
# re-export (no re-make) and re-promote: run.sh export,lookgame then promote.py, one id at a time
cd /home/narfman0/workspace/monster-forge
for id in "$@"; do
  t0=$(date +%s)
  if tools/build/run.sh $id export,lookgame > out/srd-built/$id/reexport.log 2>&1 && \
     env -i HOME=$HOME PATH=/usr/bin:/bin PIL_PYTHON=$HOME/.cache/mf-venv/bin/python $HOME/.cache/mf-venv/bin/python tools/build/promote.py $id > out/srd-built/$id/repromote.log 2>&1; then
    echo "$(date +%H:%M:%S) OK $id $(( $(date +%s)-t0 ))s re-exported: $(tail -1 out/srd-built/$id/repromote.log)" >> out/srd-built/_batch.log
  else
    echo "$(date +%H:%M:%S) FAILED $id re-export $(tail -1 out/srd-built/$id/repromote.log 2>/dev/null)" >> out/srd-built/_batch.log
  fi
done
