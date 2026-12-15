#!/usr/bin/env bash
# ISL part of the big retrain (called by overnight_big.sh; can run alone).
# New models go to data/candidates/isl/ first and replace the live ones only
# if they do better on the same held-out tests.
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/Scripts/python
GPU=.venv-gpu/Scripts/python
[ -x "$GPU" ] || GPU=$PY
STATE=logs/overnight
mkdir -p "$STATE" data/candidates/isl
LOG=$STATE/overnight.log
say() { echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }
step() {
  local name=$1; shift
  if [ -f "$STATE/$name.done" ]; then say "skip $name (done)"; return 0; fi
  say "start $name: $*"
  if "$@" > "$STATE/$name.log" 2>&1; then touch "$STATE/$name.done"; say "done  $name"
  else say "FAILED $name (see $STATE/$name.log)"; return 1; fi
}

# 1. new ISL signers (word videos) -> landmarks
Z=$(ls data/datasets/isl-prasadshet/*.zip 2>/dev/null | head -1)
EXTRA="--extra data/datasets/include-openhands.npz"
if [ -n "$Z" ]; then
  step isl_prasadshet_extract $PY -I scripts/extract_video_dataset.py extract --zip "$Z" --kind folders --name isl-prasadshet --workers 9
  step isl_prasadshet_pack    $PY -I scripts/extract_video_dataset.py pack    --zip "$Z" --kind folders --name isl-prasadshet
  [ -f data/datasets/isl-prasadshet.npz ] && EXTRA="$EXTRA --extra data/datasets/isl-prasadshet.npz"
fi

# 2. ISL sign model: INCLUDE (today's tracker, with face) + the old tracking of the same videos + new signers
step isl_signs_candidate $GPU scripts/train_sequence.py --dataset include --language isl --epochs 80 --dim 192 --layers 3 \
  --workers 3 $EXTRA --extra-new --out data/candidates/isl/isl_signs.onnx || exit 1
# Install if better than the live model on the same test clips (INCLUDE test, today's tracker).
step isl_signs_compare $PY - <<'EOF'
import json, sys, shutil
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
live, cand = acc("models"), acc("data/candidates/isl")
print(f"INCLUDE test (today's tracker): live {live:.4f}  candidate {cand:.4f}")
if cand > live:
    for s in (".onnx", ".json"):
        shutil.copy2(f"data/candidates/isl/isl_signs{s}", f"models/isl_signs{s}")
    print("installed the new ISL sign model")
EOF

# 3. ISL fluent reader (stitched INCLUDE sentences + real ISL-CSLTR sentences), installed if it reads
#    real sentences from held-out signers better.
step isl_continuous_candidate $GPU scripts/train_continuous.py --dataset include --language isl --epochs 50 --workers 2 \
  --real data/datasets/isl-csltr.npz --real-rate 0.4 --out data/candidates/isl/isl_continuous.onnx || exit 1
step isl_continuous_compare bash -c '
  cp models/isl_signs.* data/candidates/isl/ 2>/dev/null
  live=$('"$PY"' scripts/evaluate_real_sentences.py --split test_known_sentences test_new_sentences --min-confidence 0.7 --no-baseline | grep -o "\"known_words_caught\": [0-9.]*" | head -1 | grep -o "[0-9.]*$")
  cand=$('"$PY"' scripts/evaluate_real_sentences.py --models data/candidates/isl --split test_known_sentences test_new_sentences --min-confidence 0.7 --no-baseline | grep -o "\"known_words_caught\": [0-9.]*" | head -1 | grep -o "[0-9.]*$")
  echo "real ISL sentences, held-out signers, words caught: live $live  candidate $cand"
  if '"$PY"' -c "import sys; sys.exit(0 if float(\"$cand\") > float(\"$live\") else 1)"; then
    cp data/candidates/isl/isl_continuous.onnx data/candidates/isl/isl_continuous.json models/ && echo "installed the new ISL fluent reader"
  fi'
step isl_demos $PY scripts/build_sign_demos.py --dataset include --language isl
step isl_eval_spelling $PY scripts/evaluate_isl_spelling.py --letters data/candidates/isl_letters_no_kartik.npz --source kartik2112 --streams 120
