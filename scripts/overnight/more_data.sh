#!/usr/bin/env bash
# More training data, unattended and resumable (steps leave .done files in logs/train3/).
#   Network, starts at once: the rest of Google ASL Fingerspelling (54 more training files, then
#     53 supplemental files; ~160 GB at about 1.8 MB/s), one file at a time, converted and deleted.
#   GPU, after phone_train.sh: ISL signs with CISLR's other signers -> compared on INCLUDE and CISLR;
#     the fingerspelling reader on the main set plus the fetched training files -> then plus the
#     supplemental files too.
# Nothing is installed here: results land in logs/train3/ for review.
# Start it detached so it survives Claude Code closing:
#   powershell -NoProfile -c "Start-Process -WindowStyle Hidden -FilePath 'C:\Program Files\Git\bin\bash.exe' -ArgumentList 'scripts/overnight/more_data.sh' -WorkingDirectory 'D:\ECHO'"
set -u
cd "$(dirname "$0")/../.." || exit 1
STATE=logs/train3
LOG=$STATE/queue.log
GPU=.venv-gpu/Scripts/python.exe
PY=.venv/Scripts/python.exe
mkdir -p "$STATE"
say() { echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }
rm -f "$STATE/awake.stop"
powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File scripts/overnight/keep_awake.ps1 \
  -StopFile "$STATE/awake.stop" &
trap 'touch "$STATE/awake.stop"' EXIT

step() {  # step NAME CMD... : run once; skip if already done
  local name=$1; shift
  [ -f "$STATE/$name.done" ] && { say "skip  $name (done)"; return 0; }
  say "start $name: $*"
  if "$@" >> "$STATE/$name.log" 2>&1; then
    touch "$STATE/$name.done"; say "done  $name"
  else
    say "FAILED $name (see $STATE/$name.log)"; return 1
  fi
}

retry() {  # retry NAME CMD... : a step that resumes after a crash, up to six times
  local attempt
  for attempt in 1 2 3 4 5 6; do
    step "$@" && return 0
    say "$1 stopped (attempt $attempt); resuming in 2 minutes"
    sleep 120
  done
  return 1
}

running() {  # running PROCESS TEXT : how many PROCESS.exe have TEXT in their command line?
  powershell -NoProfile -c "@(Get-CimInstance Win32_Process -Filter \"Name='$1.exe'\" | Where-Object { \$_.CommandLine -match '$2' }).Count" | tr -d '\r'
}

say "=== more_data ==="

# Network chain.  A failed fetch leaves what it finished; rerunning this script carries on.
(
  retry fs_fetch_train $PY -I scripts/prepare_fs_more.py fetch --source train
  retry fs_fetch_supplemental $PY -I scripts/prepare_fs_more.py fetch --source supplemental
) &
NET=$!

# GPU chain: one training at a time, after the phone models.
while [ "$(running bash phone_train)" != "0" ] || [ "$(running python train_sequence)" != "0" ]; do sleep 60; done

retry isl_cislr $GPU scripts/train_sequence.py --dataset include --language isl --epochs 80 --dim 256 --layers 4 \
  --workers 1 --extra data/datasets/include-openhands.npz --extra data/datasets/isl-prasadshet.npz --extra-new \
  --extra-known data/datasets/cislr.npz --init data/checkpoints/asl_signs.pt --phone 0.5 --resume \
  --out data/candidates/isl-cislr/isl_signs.onnx
step isl_cislr_include $PY scripts/evaluate_phone.py --dataset include --language isl models data/candidates/isl-cislr \
  --json $STATE/isl_cislr_include.json
step isl_cislr_cislr $PY scripts/evaluate_phone.py --dataset cislr --language isl models data/candidates/isl-cislr \
  --json $STATE/isl_cislr_cislr.json

spell() {  # spell NAME : pack what is fetched, train a spelling candidate on it
  step "$1_pack" $PY -I scripts/prepare_fs_more.py pack || return 1
  retry "$1" $GPU scripts/train_fingerspelling.py --epochs 60 --dim 256 --layers 6 --workers 2 --resume \
    --extra data/datasets/asl-fingerspelling-more.npz --out "data/candidates/$1/asl_spelling.onnx"
}

while [ ! -f "$STATE/fs_fetch_train.done" ] && kill -0 $NET 2>/dev/null; do sleep 120; done
[ -f "$STATE/fs_fetch_train.done" ] && spell spelling-more1

wait $NET
[ -f "$STATE/fs_fetch_supplemental.done" ] && spell spelling-more2
say "more_data finished"
