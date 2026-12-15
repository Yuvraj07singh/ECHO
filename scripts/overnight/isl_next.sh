#!/usr/bin/env bash
# ISL, stronger: reader variants judged on REAL sentences from held-out signers (compare_isl_readers.py);
# after the big ASL retrain, ISL models that start from the big ASL models (many more signers).
# Called by overnight_all.sh (twice: before and after the ASL run); finished steps are skipped.
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/Scripts/python
GPU=.venv-gpu/Scripts/python
[ -x "$GPU" ] || GPU=$PY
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
COMMON="--dataset include --language isl --epochs 50 --workers 10 --real data/datasets/isl-csltr.npz"

# 0. The Dec 8 reader run (older code) saved its checkpoint over the live one. Keep the live checkpoint
#    matching the live model: if that candidate was not installed, put the backed-up checkpoint back.
if [ ! -f $STATE/isl_ckpt_sync.done ]; then
  if cmp -s data/candidates/isl/isl_continuous.onnx models/isl_continuous.onnx; then
    say "Dec 8 ISL reader was installed; its checkpoint is the live one"
  else
    cp -p data/old_models/2026-12-09-live-ckpt/isl_continuous.pt data/checkpoints/isl_continuous.pt
    say "Dec 8 ISL reader not installed; live checkpoint restored"
  fi
  touch $STATE/isl_ckpt_sync.done
fi

# 1. Reader variants, today's data
step isl_reader_aslinit $GPU scripts/train_continuous.py $COMMON --real-rate 0.4 --dim 256 --layers 6 \
  --init data/old_models/2026-12-09-live-ckpt/asl_continuous.pt --out data/candidates/isl-aslinit/isl_continuous.onnx
step isl_reader_morereal $GPU scripts/train_continuous.py $COMMON --real-rate 0.6 \
  --out data/candidates/isl-morereal/isl_continuous.onnx
step isl_reader_compare1 $PY scripts/compare_isl_readers.py data/candidates/isl-aslinit data/candidates/isl-morereal

# 2. After the big ASL retrain (2,300 signs, ~100+ signers): start ISL from it
if grep -q '"dataset": "asl-big"' models/asl_continuous.json 2>/dev/null && [ -f data/checkpoints/asl_continuous.pt ]; then
  step isl_reader_biginit $GPU scripts/train_continuous.py $COMMON --real-rate 0.5 --dim 256 --layers 6 \
    --init data/checkpoints/asl_continuous.pt --out data/candidates/isl-biginit/isl_continuous.onnx
  step isl_reader_compare2 $PY scripts/compare_isl_readers.py data/candidates/isl-biginit
fi
if grep -q '"dataset": "asl-big"' models/asl_signs.json 2>/dev/null && [ -f data/checkpoints/asl_signs.pt ]; then
  step isl_signs_biginit $GPU scripts/train_sequence.py --dataset include --language isl --epochs 80 --dim 256 --layers 4 \
    --workers 2 --extra data/datasets/include-openhands.npz --extra data/datasets/isl-prasadshet.npz --extra-new \
    --init data/checkpoints/asl_signs.pt --out data/candidates/isl-biginit/isl_signs.onnx
  step isl_signs_compare2 $PY - <<'EOF'
import json, shutil, time
import numpy as np
from pathlib import Path
from echo.pipeline.sequence import SequenceModel, clip_features
d = np.load("data/datasets/include.npz")
te = np.where(d["split"] == "test")[0]
def acc(folder):
    m = SequenceModel.load(folder, "isl")
    idx = {w: i for i, w in enumerate(m.labels)}
    ok = n = 0
    for i in te:
        lab = str(d["labels"][i])
        f = clip_features(d["frames"][d["offsets"][i]:d["offsets"][i + 1]].astype(np.float32), float(d["aspect"][i]), use_face=m.use_face)
        if f is None or lab not in idx:
            continue
        n += 1
        ok += int(m.predict_proba(f).argmax() == idx[lab])
    return ok / max(1, n)
live, cand = acc("models"), acc("data/candidates/isl-biginit")
print(f"INCLUDE test: live {live:.4f}  candidate (from big ASL) {cand:.4f}")
if cand > live:
    b = Path(f"data/old_models/{time.strftime('%Y-%m-%d-%H%M')}-before-isl-signs-biginit"); b.mkdir(parents=True, exist_ok=True)
    for s in (".onnx", ".json"):
        shutil.copy2(f"models/isl_signs{s}", b / f"isl_signs{s}")
        shutil.copy2(f"data/candidates/isl-biginit/isl_signs{s}", f"models/isl_signs{s}")
    if Path("data/checkpoints/isl_signs.pt").exists():
        shutil.copy2("data/checkpoints/isl_signs.pt", b / "isl_signs.pt")
    shutil.copy2("data/candidates/isl-biginit/isl_signs.pt", "data/checkpoints/isl_signs.pt")
    print("installed the ISL sign model started from big ASL")
EOF
fi
say "isl_next finished"
