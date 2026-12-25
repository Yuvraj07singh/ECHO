#!/usr/bin/env python
"""Pick one real example of every sign for Echo's sign dictionary.

For each sign the trained model knows, take the held-out (test) clip that the
model recognises most confidently and store its hand, arm and face points.
The dictionary page replays these as an animated skeleton, so people can see
how a real signer makes the sign.  The source datasets are CC BY 4.0, which
allows this with credit (shown on the page).

    python scripts/build_sign_demos.py --dataset include --language isl
    python scripts/build_sign_demos.py --dataset asl-signs --language asl

Writes ``models/<language>_sign_demos.npz``: for each sign, ``<sign>`` =
float16 (T, 63, 2) points (21 left hand, 21 right hand, 11 pose, 10 face) in
isotropic image units (x, y * height/width), zeros where not tracked.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from echo.pipeline.sequence import SequenceModel, active_span, clip_features  # noqa: E402

MAX_FRAMES = 48


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["include", "asl-signs", "asl-big"])
    ap.add_argument("--language", required=True, choices=["asl", "isl"])
    args = ap.parse_args()

    model = SequenceModel.load("models", args.language)
    if model is None:
        raise SystemExit(f"models/{args.language}_signs.onnx not found: train it first")
    d = np.load(f"data/datasets/{args.dataset}.npz")
    frames = d["frames"] if "frames" in d.files else np.load(f"data/datasets/{args.dataset}.frames.npy", mmap_mode="r")
    offsets, labels, split, aspect = d["offsets"], d["labels"], d["split"], d["aspect"]
    idx = {n: i for i, n in enumerate(model.labels)}

    def score(i: int) -> float:
        """Model's probability for the clip's true sign (-1 if it gets it wrong)."""
        clip = frames[offsets[i] : offsets[i + 1]].astype(np.float32)
        feats = clip_features(clip, float(aspect[i]), use_face=model.use_face)
        if feats is None:
            return -1.0
        p = model.predict_proba(feats)
        want = idx[str(labels[i])]
        return float(p[want]) if int(p.argmax()) == want else -1.0

    # Best correctly-recognised clip per sign: held-out clips first (the model
    # never saw them), then training clips for signs with none.
    best: dict[str, tuple[float, int]] = {}
    for pool in ("test", "train"):
        for i in np.where(split == pool)[0]:
            lab = str(labels[i])
            if lab not in idx or (pool == "train" and lab in best):
                continue
            sc = score(int(i))
            if sc > 0 and sc > best.get(lab, (-1.0, -1))[0]:
                best[lab] = (sc, int(i))

    out: dict[str, np.ndarray] = {}
    for lab, (_, i) in sorted(best.items()):
        clip = frames[offsets[i] : offsets[i + 1]].astype(np.float32)
        span = active_span(clip, pad=3) or (0, len(clip))
        clip = clip[span[0] : span[1]]
        if len(clip) > MAX_FRAMES:
            clip = clip[np.linspace(0, len(clip) - 1, MAX_FRAMES).round().astype(int)]
        pts = clip.reshape(len(clip), 63, 3)[:, :, :2].copy()
        pts[:, :, 1] *= float(aspect[i])
        out[lab] = pts.astype(np.float16)
    target = Path("models") / f"{args.language}_sign_demos.npz"
    # written entry by entry: a sign may be called "file", which np.savez_compressed(**out) cannot take
    import io
    import zipfile

    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, arr in out.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(arr), allow_pickle=False)
            zf.writestr(f"{name}.npy", buf.getvalue())
    meta_path = Path("models") / f"{args.language}_signs.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["demo_signs"] = sorted(out)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    missing = sorted(set(model.labels) - set(out))
    print(f"Saved {len(out)} sign demos to {target} ({target.stat().st_size / 1e6:.1f} MB)")
    if missing:
        print(f"No correctly-recognised example for {len(missing)} signs: {', '.join(missing[:20])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
