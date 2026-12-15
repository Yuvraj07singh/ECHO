#!/usr/bin/env bash
# iSign priority sentences -> landmarks, once the download and the other queued work are done.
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
until [ -f $STATE/dl_isign.done ] && grep -q "isl_data finished" $LOG; do sleep 120; done
Z="data/datasets/isign/iSign-videos_v1.1_part_*"
step isign_extract $PY -I scripts/extract_video_dataset.py extract --zip "$Z" --kind isign --name isign --workers 12 || exit 1
step isign_pack    $PY -I scripts/extract_video_dataset.py pack    --zip "$Z" --kind isign --name isign || exit 1
say "isign_track finished"
