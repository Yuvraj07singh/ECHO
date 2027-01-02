#!/usr/bin/env bash
# More training data, unattended and resumable (steps leave .done files in logs/train3/).
#   Network, starts at once: the rest of Google ASL Fingerspelling (54 more training files, then
#     53 supplemental files; ~160 GB), one file at a time, converted and deleted.
#   GPU, one training at a time, most useful first:
#     1. ISL signs with CISLR's other signers (~1 hour)
#     2. the spelling reader once the training files are in, again once the supplemental ones are
#     3. the bigger ASL phone model (scripts/overnight/phone_train.sh) fills every wait for data;
#        it pauses for the others and resumes from its last finished epoch.
#   Each candidate goes live only if it beats the live model on the same held-out tests
#   (scripts/install_if_better.py); then the site is rebuilt and published (Hugging Face static
#   Space and the Render server).  Decisions land in logs/train3/RESULTS.md.
# Start it detached so it survives Claude Code closing:
#   powershell -NoProfile -c "Start-Process -WindowStyle Hidden -FilePath 'C:\Program Files\Git\bin\bash.exe' -ArgumentList 'scripts/overnight/more_data.sh' -WorkingDirectory 'D:\ECHO'"
set -u
cd "$(dirname "$0")/../.." || exit 1
STATE=logs/train3
LOG=$STATE/queue.log
GPU=.venv-gpu/Scripts/python.exe
PY=.venv/Scripts/python.exe
SPACE=yuvraj167/echo
ASL_DONE=logs/train2/asl_phone_big.done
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

decide() {  # install_if_better: 0 = installed (site needs publishing), 3 = live model kept
  "$@"; local r=$?
  [ $r -eq 0 ] && touch "$STATE/publish.pending"
  [ $r -eq 0 ] || [ $r -eq 3 ]
}

online() { curl -s -o /dev/null -m 15 https://huggingface.co; }

publish() {  # rebuild and publish both sites if a model was installed; if it fails (no network),
  # publish.pending stays, so the next call tries again
  [ -f "$STATE/publish.pending" ] || return 0
  online || { say "no network: publishing later"; return 1; }
  say "publishing the new models"
  if $PY scripts/build_static.py --publish $SPACE >> "$STATE/publish.log" 2>&1; then
    say "static site published"
  else
    say "FAILED static publish (see $STATE/publish.log)"; return 1
  fi
  if $PY scripts/build_space.py >> "$STATE/publish.log" 2>&1 && (
    cd deploy/render && git add -A && { git diff --cached --quiet || git \
      -c user.name="Yuvraj Singh Kaushik" -c user.email="79641278+Yuvraj07singh@users.noreply.github.com" \
      commit -q -m "Update the recognition models"; } && git push -q origin HEAD:deploy
  ) >> "$STATE/publish.log" 2>&1; then
    say "server build pushed (Render redeploys in a few minutes)"
  else
    say "FAILED server build push (see $STATE/publish.log)"; return 1
  fi
  rm -f "$STATE/publish.pending"
}

running() {  # running PROCESS TEXT : how many PROCESS.exe have TEXT in their command line?
  powershell -NoProfile -c "@(Get-CimInstance Win32_Process -Filter \"Name='$1.exe'\" | Where-Object { \$_.CommandLine -match '$2' }).Count" | tr -d '\r'
}

free_mb() {
  powershell -NoProfile -c "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r'
}

stop_asl() {
  powershell -NoProfile -c "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'asl-phone-big' } | ForEach-Object { taskkill /T /F /PID \$_.ProcessId }" > /dev/null 2>&1
}

asl_until() {  # asl_until FILE : train the bigger ASL model until FILE appears (0 = finished, 1 = paused, 2 = crashed)
  [ -f "$ASL_DONE" ] && return 0
  [ -n "$1" ] && [ -f "$1" ] && return 1
  local workers=1  # a second loader worker is faster but needs ~1.5 GB more memory
  [ "$(free_mb)" -ge 6000 ] && [ "${2:-0}" -eq 0 ] && workers=2
  say "asl_phone_big: training until ${1:-it finishes} ($workers loader workers)"
  $GPU scripts/train_sequence.py --dataset asl-big --language asl --epochs 60 --dim 320 --layers 5 --workers $workers \
    --phone 0.5 --resume --out data/candidates/asl-phone-big/asl_signs.onnx >> logs/train2/asl_phone_big.log 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    if [ -n "$1" ] && [ -f "$1" ]; then
      say "asl_phone_big: pausing (resumes from its last finished epoch)"
      stop_asl; wait $pid 2>/dev/null; sleep 10; return 1
    fi
    sleep 60
  done
  if wait $pid; then touch "$ASL_DONE"; say "asl_phone_big: finished"; return 0; fi
  say "asl_phone_big: stopped with an error"; return 2
}

asl_fill() {  # asl_fill FILE : asl_until, resuming after crashes; then compare and maybe install
  local r n=0
  while :; do
    asl_until "$1" $n; r=$?
    [ $r -ne 2 ] && break
    n=$((n + 1)); [ $n -ge 6 ] && return 1
    sleep 120
  done
  if [ -f "$ASL_DONE" ]; then
    step asl_big_compare $PY scripts/evaluate_phone.py --dataset asl-big --language asl models \
      data/candidates/asl-phone-big --limit 8000 --json $STATE/asl_big_compare.json &&
    step asl_big_install decide $PY scripts/install_if_better.py signs --language asl \
      --candidate data/candidates/asl-phone-big --gain $STATE/asl_big_compare.json
    publish
  fi
  return 0
}

spell() {  # spell NAME EPOCHS [DIM] : pack what is fetched, train a spelling candidate, maybe install it
  step "$1_pack" $PY -I scripts/prepare_fs_more.py pack || return 1
  retry "$1" $GPU scripts/train_fingerspelling.py --epochs "$2" --dim "${3:-256}" --layers 6 --workers 3 --resume \
    --extra data/datasets/asl-fingerspelling-more.npz --out "data/candidates/$1/asl_spelling.onnx" || return 1
  step "$1_install" decide $PY scripts/install_if_better.py spelling --candidate "data/candidates/$1"
  publish
}

isl_big() {  # a bigger ISL sign model that starts from the bigger ASL one
  [ -f data/candidates/asl-phone-big/asl_signs.pt ] || return 0
  retry isl_big $GPU scripts/train_sequence.py --dataset include --language isl --epochs 80 --dim 320 --layers 5 \
    --workers 1 --extra data/datasets/include-openhands.npz --extra data/datasets/isl-prasadshet.npz --extra-new \
    --extra-known data/datasets/cislr.npz $([ -f $STATE/isl_signs_data.done ] && echo --extra-known \
    data/datasets/isl-dictionaries.npz) --extra-repeat 4 --init data/candidates/asl-phone-big/asl_signs.pt --phone 0.5 --resume \
    --out data/candidates/isl-big/isl_signs.onnx &&
  step isl_big_include $PY scripts/evaluate_phone.py --dataset include --language isl models data/candidates/isl-big \
    --json $STATE/isl_big_include.json &&
  step isl_big_cislr $PY scripts/evaluate_phone.py --dataset cislr --language isl models data/candidates/isl-big \
    --json $STATE/isl_big_cislr.json &&
  step isl_big_install decide $PY scripts/install_if_better.py signs --language isl --candidate data/candidates/isl-big \
    --keep $STATE/isl_big_include.json --gain $STATE/isl_big_cislr.json
  publish
}

say "=== more_data ==="

# Network chain.  A failed fetch leaves what it finished; rerunning this script carries on.
(
  retry fs_fetch_train $PY -I scripts/prepare_fs_more.py fetch --source train
  retry fs_fetch_supplemental $PY -I scripts/prepare_fs_more.py fetch --source supplemental
) &
NET=$!
net_wait() {  # wait until FILE exists or the network chain has ended
  while [ ! -f "$1" ] && kill -0 $NET 2>/dev/null; do publish; sleep 300; done
}

# More ISL from open dictionaries and a real-spelling set (scripts/fetch_isl_more.py downloads them):
# tracked on the processor while the graphics card trains.  The letter reader trains there too.
track() {  # track ZIP_NAME [TEST_SHARE]
  while [ ! -f "data/datasets/isl-more/$1.zip" ]; do sleep 30; done
  retry "track_$1" $PY -I scripts/extract_video_dataset.py extract --zip "data/datasets/isl-more/$1.zip" \
    --kind folders --name "$1" --workers 3 --test-share "${2:-0}" &&
  step "pack_$1" $PY -I scripts/extract_video_dataset.py pack --zip "data/datasets/isl-more/$1.zip" \
    --kind folders --name "$1" --test-share "${2:-0}"
}
(
  track isl-gov && track isl-bridge 0.5 && step isl_signs_data $PY scripts/prepare_isl_more.py signs
  track isl-spelling && step isl_letters_data $PY scripts/prepare_isl_more.py letters &&
    mkdir -p data/candidates/isl-letters-real &&
    step isl_letters $GPU scripts/train_isl_letters.py --data data/datasets/isl-alphabet-real.npz \
      --out data/candidates/isl-letters-real/isl_letters.npz &&
    step isl_letters_install decide $PY scripts/install_if_better.py letters --candidate data/candidates/isl-letters-real
  touch "$STATE/isl_more.ended"
) &

# Nothing else may be training (the old phone_train.sh queue is replaced by this one).
while [ "$(running bash phone_train)" != "0" ] || [ "$(running python train_)" != "0" ]; do sleep 60; done

# 1. ISL with CISLR's signers.
retry isl_cislr $GPU scripts/train_sequence.py --dataset include --language isl --epochs 80 --dim 256 --layers 4 \
  --workers 1 --extra data/datasets/include-openhands.npz --extra data/datasets/isl-prasadshet.npz --extra-new \
  --extra-known data/datasets/cislr.npz --init data/checkpoints/asl_signs.pt --phone 0.5 --resume \
  --out data/candidates/isl-cislr/isl_signs.onnx &&
step isl_cislr_include $PY scripts/evaluate_phone.py --dataset include --language isl models data/candidates/isl-cislr \
  --json $STATE/isl_cislr_include.json &&
step isl_cislr_cislr $PY scripts/evaluate_phone.py --dataset cislr --language isl models data/candidates/isl-cislr \
  --json $STATE/isl_cislr_cislr.json &&
step isl_cislr_install decide $PY scripts/install_if_better.py signs --language isl --candidate data/candidates/isl-cislr \
  --keep $STATE/isl_cislr_include.json --gain $STATE/isl_cislr_cislr.json
publish

# 2. The bigger ASL model while the training files download, then the spelling reader on them.
#    With a start time (more_data.sh 19:30) the reader first trains on what has arrived by then, and
#    while the download is held up (no network) bigger ISL and spelling models get their turn.
if [ ! -f "$STATE/spelling-now.start" ]; then
  ( wait_s=0
    [ -n "${1:-}" ] && wait_s=$(( $(date -d "$1" +%s) - $(date +%s) ))
    [ $wait_s -gt 0 ] && sleep $wait_s
    touch "$STATE/spelling-now.start" ) &
  sleep 2
fi
asl_fill "$STATE/spelling-now.start"
while [ ! -f "$STATE/spelling-now.start" ]; do sleep 60; done
[ -f "$STATE/fs_fetch_train.done" ] || spell spelling-now 40
rm -f "$STATE/isl_signs_go"
( while [ ! -f "$STATE/isl_signs_data.done" ] && [ ! -f "$STATE/isl_more.ended" ]; do sleep 20; done
  touch "$STATE/isl_signs_go" ) &
if [ ! -f "$STATE/isl_dict.done" ]; then
  asl_fill "$STATE/isl_signs_go"
  while [ ! -f "$STATE/isl_signs_go" ]; do sleep 20; done
fi
if [ -f "$STATE/isl_signs_data.done" ]; then
  retry isl_dict $GPU scripts/train_sequence.py --dataset include --language isl --epochs 60 --dim 256 --layers 4 \
    --workers 1 --extra data/datasets/include-openhands.npz --extra data/datasets/isl-prasadshet.npz --extra-new \
    --extra-known data/datasets/cislr.npz --extra-known data/datasets/isl-dictionaries.npz --extra-repeat 4 \
    --init data/checkpoints/asl_signs.pt --phone 0.5 --resume --out data/candidates/isl-dict/isl_signs.onnx &&
  step isl_dict_include $PY scripts/evaluate_phone.py --dataset include --language isl models data/candidates/isl-dict \
    --json $STATE/isl_dict_include.json &&
  step isl_dict_cislr $PY scripts/evaluate_phone.py --dataset cislr --language isl models data/candidates/isl-dict \
    --json $STATE/isl_dict_cislr.json &&
  step isl_dict_new $PY scripts/evaluate_phone.py --dataset isl-dictionaries --language isl models \
    data/candidates/isl-dict --json $STATE/isl_dict_new.json &&
  step isl_dict_install decide $PY scripts/install_if_better.py signs --language isl --candidate data/candidates/isl-dict \
    --keep $STATE/isl_dict_include.json --gain $STATE/isl_dict_cislr.json --report $STATE/isl_dict_new.json
  publish
fi
asl_fill "$STATE/fs_fetch_train.done"
[ -f "$STATE/fs_fetch_train.done" ] || spell spelling-big 40 320
net_wait "$STATE/fs_fetch_train.done"
[ -f "$STATE/fs_fetch_train.done" ] && spell spelling-more1 40

# 3. The same while the supplemental files download.
asl_fill "$STATE/fs_fetch_supplemental.done"
isl_big  # needs the finished ASL model; otherwise it gets its turn below
net_wait "$STATE/fs_fetch_supplemental.done"
[ -f "$STATE/fs_fetch_supplemental.done" ] && spell spelling-more2 30

# 4. Whatever is left of the ASL model.
asl_fill ""
isl_big
spell spelling-big 40 320  # and a bigger spelling reader on everything fetched

# 5. Anything that could not be published while the network was down: every 10 minutes for a day.
for _ in $(seq 144); do publish && break; sleep 600; done
say "more_data finished"
