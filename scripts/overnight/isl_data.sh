#!/usr/bin/env bash
# New ISL data, after overnight_all.sh finishes (one heavy job at a time):
# CISLR -> landmarks -> dictionary suggestions (measured one-shot on other signers).
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/Scripts/python
STATE=logs/overnight
LOG=$STATE/overnight.log
say() { echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }
step() {
  local name=$1; shift
  if [ -f "$STATE/$name.done" ]; then say "skip $name (done)"; return 0; fi
  say "start $name: $*"
  if "$@" > "$STATE/$name.log" 2>&1; then touch "$STATE/$name.done"; say "done  $name"
  else say "FAILED $name (see $STATE/$name.log)"; return 1; fi
}
before=${1:-0}
while [ "$(grep -c '=== overnight_all done ===' $LOG)" -le "$before" ]; do sleep 120; done
Z=data/datasets/cislr/CISLR_v1.5-a_videos/CISLR_v1.5-a_videos.zip
step cislr_extract $PY -I scripts/extract_video_dataset.py extract --zip $Z --kind cislr --name cislr --workers 6 || exit 1
step cislr_pack    $PY -I scripts/extract_video_dataset.py pack    --zip $Z --kind cislr --name cislr || exit 1
step isl_dictionary $PY scripts/build_isl_dictionary.py
say "isl_data finished"
