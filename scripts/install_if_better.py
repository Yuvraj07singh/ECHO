#!/usr/bin/env python
"""Install a candidate model only if it beats the live one on the same held-out tests.

    # sign models: the evaluate_phone.py results decide
    python scripts/install_if_better.py signs --language isl --candidate data/candidates/isl-cislr \\
        --keep logs/train3/isl_cislr_include.json --gain logs/train3/isl_cislr_cislr.json
    # the fingerspelling reader: scored here, with and without its language model
    python scripts/install_if_better.py spelling --candidate data/candidates/spelling-more1

Rules.  ``--keep FILE``: no condition (as filmed, new person, phone, phone + person) may fall
more than 0.5 points (1.5 when a ``--gain`` test rises by at least 5: real new signers outweigh
studio clips that are nearly all right already).  ``--gain FILE``: no condition may fall, and the
average must rise by at least 0.5 points.  Spelling: letters right with the language model must
rise by at least one point on the same unseen-signer test phrases, and letters right without it
may not fall.

On install the live files go to ``data/old_models/<date>-before-<candidate>/``, metadata the
candidate lacks (demo signs, licence notes) is carried over, and the test suite runs; if it
fails, the old files come back.  Each decision is appended to ``--log``.  Exit code: 0 =
installed, 3 = kept the live model, 1 = error.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODELS = ROOT / "models"
CONDITIONS = ("as filmed", "new person", "phone", "phone + person")


def note(log: Path, text: str) -> None:
    print(text, flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')}  {text}\n")


def sign_verdict(candidate: Path, keep: list[str], gain: list[str]) -> tuple[bool, list[str]]:
    ok, why, big_gain = True, [], False
    for kind, files in (("gain", gain), ("keep", keep)):
        for f in files:
            res = json.loads(Path(f).read_text(encoding="utf-8"))
            models = res["models"]
            live = models.get("models")
            cand = next((v for k, v in models.items() if Path(k).resolve() == candidate.resolve()), None)
            if live is None or cand is None:
                return False, [f"{f}: live or candidate result missing"]
            diffs = {c: cand[c] - live[c] for c in CONDITIONS}
            mean = sum(diffs.values()) / len(diffs)
            big_gain |= kind == "gain" and mean >= 0.05
            floor = 0.0 if kind == "gain" else -0.015 if big_gain else -0.005
            passed = min(diffs.values()) >= floor and (kind == "keep" or mean >= 0.005)
            ok &= passed
            why.append(
                f"{res['dataset']} ({res['clips']:,} clips, {kind}): "
                + ", ".join(f"{c} {live[c]:.3f}->{cand[c]:.3f}" for c in CONDITIONS)
                + ("" if passed else "  FAILS")
            )
    return ok, why


def spelling_scores(folder: Path, limit: int) -> dict:
    from echo.pipeline.spelling import SpellingModel

    def cer(a: str, b: str) -> float:
        a, b = a.lower(), b.lower()
        d = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            p, d[0] = d[0], i
            for j, cb in enumerate(b, 1):
                p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
        return d[len(b)] / max(1, len(b))

    m = SpellingModel.load(folder, "asl")
    d = np.load(ROOT / "data/datasets/asl-fingerspelling.npz")
    frames = np.load(ROOT / "data/datasets/asl-fingerspelling.frames.npy", mmap_mode="r")
    offsets, labels, split, aspect = d["offsets"], d["labels"], d["split"], d["aspect"]
    te = np.where(split == "test")[0]
    pick = np.sort(np.random.default_rng(1).choice(te, min(limit, len(te)), replace=False))
    lm, raw, exact = [], [], 0
    for i in pick:
        clip = np.asarray(frames[offsets[i] : offsets[i + 1]], dtype=np.float32)
        truth = str(labels[i])
        a = m.read(clip, float(aspect[i]))
        b = m.read(clip, float(aspect[i]), use_lm=False)
        tl, tr = (a[0] if a else ""), (b[0] if b else "")
        lm.append(1 - cer(tl, truth))
        raw.append(1 - cer(tr, truth))
        exact += tl.lower() == truth.lower()
    return {"letters_lm": float(np.mean(lm)), "letters_raw": float(np.mean(raw)), "exact": exact / len(pick)}


def letter_scores(path: Path) -> tuple[float, float]:
    """(accuracy on an unseen signer's real spelling, mean accuracy on held-out photo sets)."""
    from echo.pipeline.letters import LettersModel, mirror, two_hand_features

    m = LettersModel(path.with_suffix(".npz"))
    d = np.load(ROOT / "data/datasets/isl-letters-test.npz")

    def scores(p, pr):
        x = (two_hand_features(p, pr) - m.mean) / m.std
        for i, (w, b) in enumerate(m.layers):
            x = x @ w + b
            if i < len(m.layers) - 1:
                x = np.maximum(x, 0)
        x = np.exp(x - x.max(1, keepdims=True))
        return x / x.sum(1, keepdims=True)

    prob = scores(d["points"], d["present"]) + scores(*mirror(d["points"], d["present"]))
    right = float((np.array(m.labels)[prob.argmax(1)] == d["label"]).mean())
    held = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["test_on_people_never_seen"]
    return right, float(np.mean([r["accuracy"] for s, r in held.items() if s != "islfs"]))


def install(files: list[tuple[Path, Path]], tag: str, carry: Path | None, log: Path, run_tests: bool) -> bool:
    backup = ROOT / "data/old_models" / f"{time.strftime('%Y-%m-%d')}-before-{tag}"
    backup.mkdir(parents=True, exist_ok=True)
    saved = []
    for _src, dst in files:
        if dst.exists():
            shutil.copy2(dst, backup / dst.name)
            saved.append(dst)
    old_meta = json.loads((backup / carry.name).read_text(encoding="utf-8")) if carry else {}
    for src, dst in files:
        shutil.copy2(src, dst)
    if carry:
        meta = json.loads(carry.read_text(encoding="utf-8"))
        for k, v in old_meta.items():
            meta.setdefault(k, v)  # e.g. demo_signs, non_commercial_reason
        carry.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if run_tests:
        tests = [sys.executable, "-m", "pytest", "-q", "-p", "no:warnings"]
        t = subprocess.run(tests, cwd=ROOT, capture_output=True, text=True)
        if t.returncode == 1:  # a browser test can run out of time while the laptop trains: ask those again
            t = subprocess.run([*tests, "--last-failed"], cwd=ROOT, capture_output=True, text=True)
        if t.returncode != 0:
            for dst in saved:
                shutil.copy2(backup / dst.name, dst)
            tail = "\n".join((t.stdout or t.stderr).strip().splitlines()[-5:])
            note(log, f"{tag}: tests FAILED after install, old model restored.\n{tail}")
            return False
    note(log, f"{tag}: INSTALLED (old files in {backup.relative_to(ROOT)})")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["signs", "spelling", "letters"])
    ap.add_argument("--candidate", required=True, help="folder with the candidate model")
    ap.add_argument("--language", choices=["asl", "isl"], default="asl")
    ap.add_argument("--keep", action="append", default=[], help="evaluate_phone.py json: may not fall")
    ap.add_argument("--gain", action="append", default=[], help="evaluate_phone.py json: must rise")
    ap.add_argument("--report", action="append", default=[], help="evaluate_phone.py json: noted, not judged")
    ap.add_argument("--limit", type=int, default=800, help="spelling test phrases to score")
    ap.add_argument("--log", default="logs/train3/RESULTS.md")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only print the decision")
    args = ap.parse_args()
    cand, log = Path(args.candidate), ROOT / args.log
    tag = cand.name

    if args.kind == "signs":
        name = f"{args.language}_signs"
        if not (cand / f"{name}.onnx").exists():
            note(log, f"{tag}: no {name}.onnx, nothing to install")
            return 1
        ok, why = sign_verdict(cand, args.keep, args.gain)
        extra = sign_verdict(cand, args.report, [])[1]
        for w in why + [w.replace("keep)", "for information)").replace("  FAILS", "") for w in extra]:
            note(log, f"{tag}: {w}")
        if not ok:
            note(log, f"{tag}: kept the live {name} model")
            return 3
        if args.dry_run:
            print("would install")
            return 0
        files = [(cand / f"{name}.onnx", MODELS / f"{name}.onnx"), (cand / f"{name}.json", MODELS / f"{name}.json")]
        if (cand / f"{name}.pt").exists():
            files.append((cand / f"{name}.pt", ROOT / "data/checkpoints" / f"{name}.pt"))
        return 0 if install(files, tag, MODELS / f"{name}.json", log, not args.no_tests) else 1

    if args.kind == "letters":
        live, new = letter_scores(MODELS / "isl_letters"), letter_scores(cand / "isl_letters")
        note(
            log,
            f"{tag}: ISL letters in real spelling by an unseen signer {live[0]:.3f}->{new[0]:.3f}, "
            f"photo sets of unseen people {live[1]:.3f}->{new[1]:.3f}",
        )
        if not (new[0] >= live[0] + 0.02 and new[1] >= live[1] - 0.01):
            note(log, f"{tag}: kept the live ISL letter reader")
            return 3
        if args.dry_run:
            print("would install")
            return 0
        files = [(cand / f, MODELS / f) for f in ("isl_letters.npz", "isl_letters.json")]
        return 0 if install(files, tag, None, log, not args.no_tests) else 1

    if not (cand / "asl_spelling.onnx").exists():
        note(log, f"{tag}: no asl_spelling.onnx, nothing to install")
        return 1
    lm = MODELS / "asl_spelling_lm.json"
    if lm.exists():
        shutil.copy2(lm, cand / lm.name)  # score both readers the way Echo uses them
    live, new = spelling_scores(MODELS, args.limit), spelling_scores(cand, args.limit)
    note(
        log,
        f"{tag}: spelling on {args.limit} unseen-signer phrases: letters with LM "
        f"{live['letters_lm']:.4f}->{new['letters_lm']:.4f}, without {live['letters_raw']:.4f}->"
        f"{new['letters_raw']:.4f}, whole phrases {live['exact']:.3f}->{new['exact']:.3f}",
    )
    if not (new["letters_lm"] >= live["letters_lm"] + 0.01 and new["letters_raw"] >= live["letters_raw"]):
        note(log, f"{tag}: kept the live spelling reader")
        return 3
    if args.dry_run:
        print("would install")
        return 0
    files = [(cand / f, MODELS / f) for f in ("asl_spelling.onnx", "asl_spelling.json")]
    return 0 if install(files, tag, MODELS / "asl_spelling.json", log, not args.no_tests) else 1


if __name__ == "__main__":
    sys.exit(main())
