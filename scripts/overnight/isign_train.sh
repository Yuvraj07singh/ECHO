#!/usr/bin/env bash
# After iSign tracking: ISL fluent readers that also learn from iSign's real sentences (weak labels),
# judged on ISL-CSLTR's held-out real signers (compare_isl_readers.py); installed only if better.
set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT_W=$(pwd -W | tr / '\\')  # this folder as a Windows path, for PowerShell
PY=.venv/Scripts/python
GPU=.venv-gpu/Scripts/python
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
until grep -q "isign_track finished" $LOG && grep -q "=== overnight_all done ===" $LOG; do sleep 120; done
INIT=""
grep -q '"dataset": "asl-big"' models/asl_continuous.json 2>/dev/null && [ -f data/checkpoints/asl_continuous.pt ] \
  && INIT="--init data/checkpoints/asl_continuous.pt"
COMMON="--dataset include --language isl --epochs 50 --workers 8 --dim 256 --layers 6 --real data/datasets/isl-csltr.npz --real-rate 0.35 --weak data/datasets/isign.npz $INIT"
# The two variants share the GPU at the same time when memory allows (same training, ~1 h sooner);
# otherwise one after the other.
avail_mb() { powershell -NoProfile -c "[int](Get-Counter '\\Memory\\Available MBytes').CounterSamples[0].CookedValue" | tr -d '\r'; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '\r '; }
step isl_reader_isign30 $GPU scripts/train_continuous.py $COMMON --weak-rate 0.3 --out data/candidates/isl-isign30/isl_continuous.onnx &
P30=$!
sleep 240
A=$(avail_mb); G=$(gpu_free_mb)
if kill -0 $P30 2>/dev/null && [ "${A:-0}" -gt 4000 ] && [ "${G:-0}" -gt 2000 ]; then
  say "isign50 runs alongside isign30 (free RAM ${A} MB, free GPU ${G} MB)"
else
  say "isign50 waits for isign30 (free RAM ${A} MB, free GPU ${G} MB)"; wait $P30
fi
step isl_reader_isign50 $GPU scripts/train_continuous.py $COMMON --weak-rate 0.5 --out data/candidates/isl-isign50/isl_continuous.onnx
wait $P30
step isl_reader_compare_isign $PY scripts/compare_isl_readers.py data/candidates/isl-isign30 data/candidates/isl-isign50
# load the result in the server
if curl -s -m 5 -o /dev/null http://127.0.0.1:8000/api/health; then
  powershell -NoProfile -c "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'run_server' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
  sleep 5
fi
powershell -NoProfile -c "\$env:ECHO_RECORD_SESSIONS='1'; Start-Process -WindowStyle Hidden -WorkingDirectory '$ROOT_W' -FilePath '$ROOT_W\.venv\Scripts\python.exe' -ArgumentList 'scripts\run_server.py','--port','8000' -RedirectStandardOutput '$ROOT_W\logs\server.log' -RedirectStandardError '$ROOT_W\logs\server.err.log'"
touch $STATE/awake.stop  # let the laptop sleep again
say "isign_train finished (server restarted)"
