#!/usr/bin/env bash
# Echo's big retrain, unattended and resumable (each finished step leaves a .done file).
#
#   bash scripts/overnight/overnight_big.sh            # from d:/ECHO, in Git Bash
#
# 1. wait for the ASL Citizen landmark extraction to finish
# 2. WLASL (+ other word-level video sets) -> landmarks -> packed
# 3. one big ASL set (PopSign + ASL Citizen + WLASL + fingerspelling windows)
# 4. ASL sign model, then the ASL fluent reader, on it (GPU) — old models backed up first
# 5. ISL: INCLUDE re-tracked with today's MediaPipe (face too) + new ISL signers, retrain
# 6. evaluations, tests
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/Scripts/python
GPU=.venv-gpu/Scripts/python
[ -x "$GPU" ] || GPU=$PY
STATE=logs/overnight
mkdir -p "$STATE"
LOG=$STATE/overnight.log
say() { echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }

step() {  # step NAME command...
  local name=$1; shift
  if [ -f "$STATE/$name.done" ]; then say "skip $name (done)"; return 0; fi
  say "start $name: $*"
  if "$@" > "$STATE/$name.log" 2>&1; then
    touch "$STATE/$name.done"; say "done  $name"
  else
    say "FAILED $name (see $STATE/$name.log)"; return 1
  fi
}

running() {  # is a python process with this text in its command line running?
  powershell -NoProfile -c "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match '$1' }).Count" | tr -d '\r'
}

say "=== overnight run ==="
while [ "$(running extract_asl_citizen)" != "0" ]; do sleep 120; done
say "ASL Citizen extraction finished: $(ls data/research/asl-citizen-frames | wc -l) videos"

if [ -f data/datasets/wlasl/wlasl-processed.zip ]; then
  step wlasl_extract $PY -I scripts/extract_video_dataset.py extract --zip data/datasets/wlasl/wlasl-processed.zip --kind wlasl --name wlasl --workers 9
  step wlasl_pack    $PY -I scripts/extract_video_dataset.py pack    --zip data/datasets/wlasl/wlasl-processed.zip --kind wlasl --name wlasl
fi

step asl_big_build $PY -I scripts/build_asl_big.py || exit 1

BACKUP=data/old_models/$(date +%F)-before-big
if [ ! -d "$BACKUP" ]; then mkdir -p "$BACKUP" && cp models/asl_* models/isl_* "$BACKUP"/ && say "models backed up to $BACKUP"; fi

step asl_signs      $GPU scripts/train_sequence.py --dataset asl-big --language asl --epochs 50 --dim 256 --layers 4 --workers 2 || exit 1
step asl_continuous $GPU scripts/train_continuous.py --dataset asl-big --language asl --epochs 50 --dim 256 --layers 6 --workers 10 --per-epoch 24000 || exit 1
step asl_eval_fluent $PY scripts/evaluate_continuous.py --dataset asl-big --language asl --min-confidence 0.5 0.7 --sentences 300 --save
step asl_eval_names  $PY scripts/evaluate_fluent_names.py --streams 150
step asl_demos       $PY scripts/build_sign_demos.py --dataset asl-big --language asl

bash scripts/overnight/overnight_isl.sh

step tests $PY -m pytest -q
say "=== all done ==="
