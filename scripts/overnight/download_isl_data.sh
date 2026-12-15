#!/usr/bin/env bash
# Downloads iSign (videos + csv; CC BY-NC-SA) and CISLR (videos + csv) from Hugging Face (gated; needs `hf auth login`).
# Resumes partial files; retries when the connection drops. Each dataset in its own folder (untrusted data).
cd "$(dirname "$0")/../.." || exit 1
HF=.venv/Scripts/hf
export HF_HUB_DISABLE_XET=1  # Xet transfers failed with CAS errors on this connection; plain HTTP resumes reliably
LOG=logs/overnight/overnight.log
get() {  # get NAME REPO DIR PATTERNS...
  local name=$1 repo=$2 dir=$3; shift 3
  local inc=(); for pat in "$@"; do inc+=(--include "$pat"); done
  [ -f logs/overnight/$name.done ] && return 0
  for t in $(seq 1 200); do
    echo "$(date '+%F %T')  download $name try $t" >> $LOG
    $HF download "$repo" --repo-type dataset --local-dir "$dir" "${inc[@]}" >> logs/overnight/$name.log 2>&1 &
    local pid=$! last=-1 still=0 now
    # watchdog: the connection to Hugging Face drops often and hf can hang; restart when nothing grew for 5 min
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      now=$(du -sb "$dir" 2>/dev/null | cut -f1)
      if [ "$now" = "$last" ]; then still=$((still + 1)); else still=0; last=$now; fi
      if [ $still -ge 5 ]; then
        echo "$(date '+%F %T')  download $name stalled; restarting" >> $LOG
        powershell -NoProfile -c "Get-CimInstance Win32_Process -Filter \"Name='hf.exe'\" | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
        break
      fi
    done
    if wait $pid; then
      touch logs/overnight/$name.done; echo "$(date '+%F %T')  done  download $name" >> $LOG; return 0
    fi
    sleep 20
  done
  echo "$(date '+%F %T')  FAILED download $name" >> $LOG; return 1
}
get dl_cislr Exploration-Lab/CISLR data/datasets/cislr "*.csv" "CISLR_v1.5-a_videos/*"
get dl_isign Exploration-Lab/iSign data/datasets/isign "*.csv" "iSign-videos_v1.1_part_*"
