#!/usr/bin/env bash
# Sign models trained for phones, unattended and resumable (steps leave .done files in logs/train2/):
#   wait for a running training -> ISL phone candidate compared -> ASL fine-tuned for phones ->
#   ASL compared -> a bigger ASL model trained from the start for phones -> compared.
# Nothing is installed here: the comparisons are written to logs/train2/*.json for review.
# Start it detached so it survives Claude Code closing:
#   powershell -NoProfile -c "Start-Process -WindowStyle Hidden -FilePath 'C:\Program Files\Git\bin\bash.exe' -ArgumentList 'scripts/overnight/phone_train.sh' -WorkingDirectory 'D:\ECHO'"
set -u
cd "$(dirname "$0")/../.." || exit 1
STATE=logs/train2
LOG=$STATE/queue.log
GPU=.venv-gpu/Scripts/python.exe
PY=.venv/Scripts/python.exe
mkdir -p "$STATE"
say() { echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }
rm -f logs/overnight/awake.stop
powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File scripts/overnight/keep_awake.ps1 &
trap 'touch logs/overnight/awake.stop' EXIT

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

running() {  # how many python processes have this text in their command line?
  powershell -NoProfile -c "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match '$1' }).Count" | tr -d '\r'
}

say "=== phone_train ==="
while [ "$(running train_sequence)" != "0" ]; do sleep 60; done

step isl_phone_compare $PY scripts/evaluate_phone.py --dataset include --language isl models data/candidates/isl-phone \
  --json $STATE/isl_phone_compare.json

step asl_phone_ft $GPU scripts/train_sequence.py --dataset asl-big --language asl --epochs 30 --lr 6e-4 --dim 256 --layers 4 \
  --workers 2 --phone 0.5 --init data/checkpoints/asl_signs.pt --out data/candidates/asl-phone-ft/asl_signs.onnx
step asl_phone_ft_compare $PY scripts/evaluate_phone.py --dataset asl-big --language asl models data/candidates/asl-phone-ft \
  --limit 8000 --json $STATE/asl_phone_ft_compare.json

# Windows ran out of commit memory (error 1455) at epoch 16 and, with one worker, at epoch 8: the
# paging file could not grow on a nearly full C: drive.  The trainer now saves its state every
# epoch, so a crash costs one epoch: the step resumes, up to six times.
for attempt in 1 2 3 4 5 6; do
  step asl_phone_big $GPU scripts/train_sequence.py --dataset asl-big --language asl --epochs 60 --dim 320 --layers 5 \
    --workers 1 --phone 0.5 --resume --out data/candidates/asl-phone-big/asl_signs.onnx && break
  say "asl_phone_big stopped (attempt $attempt); resuming in 2 minutes"
  sleep 120
done
step asl_phone_big_compare $PY scripts/evaluate_phone.py --dataset asl-big --language asl models \
  data/candidates/asl-phone-big --limit 8000 --json $STATE/asl_phone_big_compare.json
say "phone_train finished"
