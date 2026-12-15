#!/usr/bin/env bash
# Everything, unattended and resumable (steps leave .done files in logs/overnight/):
#   ISL fluent reader -> server restart (new ISL models) -> new ISL data/pretraining (scripts/overnight/isl_next.sh,
#   when present) -> ASL Citizen tracking -> big ASL retrain -> tests.
# Start it detached so it survives Claude Code closing:  see logs/overnight/README in overnight.log
set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT_W=$(pwd -W | tr / '\\')  # this folder as a Windows path, for PowerShell
STATE=logs/overnight
LOG=$STATE/overnight.log
say() { echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }
rm -f $STATE/awake.stop
powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File scripts/overnight/keep_awake.ps1 &
trap 'touch $STATE/awake.stop' EXIT

server() {
  if curl -s -m 5 -o /dev/null http://127.0.0.1:8000/api/health; then
    say "stopping the server to load new models"
    powershell -NoProfile -c "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'run_server' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
    sleep 5
  fi
  powershell -NoProfile -c "\$env:ECHO_RECORD_SESSIONS='1'; Start-Process -WindowStyle Hidden -WorkingDirectory '$ROOT_W' -FilePath '$ROOT_W\.venv\Scripts\python.exe' -ArgumentList 'scripts\run_server.py','--port','8000' -RedirectStandardOutput '$ROOT_W\logs\server.log' -RedirectStandardError '$ROOT_W\logs\server.err.log'"
  for i in $(seq 60); do curl -s -m 2 -o /dev/null http://127.0.0.1:8000/api/health && { say "server up (new models loaded)"; return; }; sleep 2; done
  say "server did not come up (see logs/server.err.log)"
}

say "=== overnight_all ==="
bash scripts/overnight/overnight_isl.sh
server
[ -f scripts/overnight/isl_next.sh ] && { bash scripts/overnight/isl_next.sh; server; }

if [ ! -f $STATE/asl_citizen_extract.done ]; then
  say "resuming ASL Citizen tracking ($(ls data/research/asl-citizen-frames | wc -l) done so far)"
  if .venv/Scripts/python -I scripts/extract_asl_citizen.py extract --zip data/datasets/asl-citizen/ASL_Citizen.zip --workers 8 >> logs/extract_asl_citizen.log 2>&1; then
    touch $STATE/asl_citizen_extract.done
  fi
fi
bash scripts/overnight/overnight_big.sh
server
[ -f scripts/overnight/isl_next.sh ] && { bash scripts/overnight/isl_next.sh; server; }
say "=== overnight_all done ==="
