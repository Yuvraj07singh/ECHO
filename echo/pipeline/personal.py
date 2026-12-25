"""
echo.pipeline.personal — a person's own versions of signs
==========================================================

Everyone signs a little differently: hand size, speed, where the hand sits,
regional variants.  A person can record a sign a few times (``/teach`` →
``data/custom``) and Echo will recognise *their* version from then on, for
words it already knows and for brand-new words.

Each recorded sign is cut into single signs the same way the live stream is,
turned into the sign model's "fingerprint" (embedding), and kept in memory.
A live clip whose fingerprint is very close to one of the person's own
examples — and clearly closer to it than to any other taught word — is named
after it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from echo.pipeline.sequence import SignSegmenter, active_span, clip_features

logger = logging.getLogger(__name__)

__all__ = ["PersonalSigns", "PersonalMatch", "SessionSigns", "clean_label", "cut_signs", "model_key"]

# How alike two fingerprints must be (cosine similarity) — calibrated with
# scripts/calibrate_personal.py on held-out signers.
MATCH_SIMILARITY = 0.80
MATCH_MARGIN = 0.04
MIN_EXAMPLES = 2


@dataclass
class PersonalMatch:
    label: str
    similarity: float
    margin: float  # over the next-best *different* taught word
    examples: int


def cut_signs(frames: np.ndarray, aspect: float, fps: float = 30.0) -> list[np.ndarray]:
    """Cut a recording into single signs, as the live stream would."""
    seg = SignSegmenter()
    clips, t = [], 0.0
    empty = np.zeros(frames.shape[1], dtype=np.float32)
    for f in list(frames) + [empty] * (SignSegmenter.END_ABSENT + 1):
        t += 1.0 / fps
        c = seg.feed(f, t, aspect)
        if c is not None:
            clips.append(c)
    if not clips:  # a slow or still sign: use the whole stretch with hands up
        span = active_span(frames)
        if span and span[1] - span[0] >= 8:
            clips.append(frames[span[0] : span[1]])
    return clips


class PersonalSigns:
    """Fingerprints of a person's recorded signs, per sign language."""

    def __init__(self, custom_dir: str | Path = "data/custom") -> None:
        self.custom_dir = Path(custom_dir)
        self._labels: dict[str, list[str]] = {}
        self._emb: dict[str, np.ndarray] = {}

    @property
    def counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for lang, labels in self._labels.items():
            for lab in labels:
                out.setdefault(lang, {}).setdefault(lab, 0)
                out[lang][lab] += 1
        return out

    def load(self, models: dict, aspect_default: float = 0.75) -> int:
        """(Re)build fingerprints from ``data/custom`` with the given sign models."""
        labels: dict[str, list[str]] = {}
        embs: dict[str, list[np.ndarray]] = {}
        if self.custom_dir.exists():
            for meta_path in sorted(self.custom_dir.glob("*.json")):
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if meta.get("kind") == "sentence":
                        continue  # whole sentences teach the fluent reader, not single signs
                    label = str(meta.get("label", "")).strip()
                    lang = str(meta.get("language", "asl")).strip().lower() or "asl"
                    model = models.get(lang)
                    npy = self.custom_dir / Path(str(meta.get("npy_file", ""))).name
                    if not label or model is None or not getattr(model, "has_embedding", False) or not npy.exists():
                        continue
                    quality = meta.get("quality")
                    if isinstance(quality, dict) and quality.get("ok") is False:
                        continue  # failed the automatic checks (echo.data.quality)
                    frames = np.load(npy).astype(np.float32)
                    if frames.ndim != 2 or frames.shape[1] != 189:
                        continue
                    aspect = float(meta.get("video_aspect") or aspect_default)
                    feats = [clip_features(c, aspect, use_face=model.use_face) for c in cut_signs(frames, aspect)]
                    feats = [f for f in feats if f is not None]
                    if not feats:
                        continue
                    _, e = model.predict(np.stack(feats))
                    for row in e:
                        labels.setdefault(lang, []).append(label)
                        embs.setdefault(lang, []).append(row)
                except Exception:
                    logger.debug("Skipping personal recording %s", meta_path, exc_info=True)
        # A word needs a few examples before it is trusted.
        kept_labels: dict[str, list[str]] = {}
        kept_emb: dict[str, np.ndarray] = {}
        for lang, labs in labels.items():
            counts = {lab: labs.count(lab) for lab in set(labs)}
            keep = [i for i, lab in enumerate(labs) if counts[lab] >= MIN_EXAMPLES]
            if keep:
                kept_labels[lang] = [labs[i] for i in keep]
                kept_emb[lang] = np.stack([embs[lang][i] for i in keep]).astype(np.float32)
        self._labels, self._emb = kept_labels, kept_emb  # swap for concurrent readers
        total = sum(len(v) for v in kept_labels.values())
        if total:
            logger.info("Personal signs: %s", self.counts)
        return total

    def match(
        self,
        language: str,
        embedding: np.ndarray | None,
        similarity: float = MATCH_SIMILARITY,
        margin: float = MATCH_MARGIN,
    ) -> PersonalMatch | None:
        """The taught word this clip is (or None)."""
        if embedding is None:
            return None
        emb, labs = self._emb.get(language), self._labels.get(language)
        if emb is None or not labs:
            return None
        sims = emb @ np.asarray(embedding, dtype=np.float32)
        best: dict[str, float] = {}
        n: dict[str, int] = {}
        for lab, s in zip(labs, sims.tolist()):
            n[lab] = n.get(lab, 0) + 1
            if s > best.get(lab, -1.0):
                best[lab] = s
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top = ranked[0]
        runner = ranked[1][1] if len(ranked) > 1 else -1.0
        if top < similarity or top - runner < margin:
            return None
        return PersonalMatch(top_label, float(top), float(top - runner), n[top_label])


# ---------------------------------------------------------------------------
# Signs taught in one browser session ("Teach Echo" on a public server)
# ---------------------------------------------------------------------------
EMBED_DIM = 256


def clean_label(value: object) -> str:
    """A taught word as shown to people: letters (any script, with its vowel signs), digits,
    spaces, ' and -; at most 30 characters."""
    label = " ".join(str(value or "").split())

    def ok(ch: str) -> bool:
        return unicodedata.category(ch)[0] in "LMN" or ch in " '-"

    if not label or len(label) > 30 or unicodedata.category(label[0])[0] not in "LN" or not all(map(ok, label)):
        raise ValueError("use letters, numbers, spaces or dashes (up to 30)")
    return label


def model_key(model: object) -> str:
    """Which sign model made a fingerprint: fingerprints from another model don't compare."""
    key = getattr(model, "_echo_model_key", None)
    if key is None:
        meta = getattr(model, "meta", {}) or {}
        key = hashlib.sha1(json.dumps(meta, sort_keys=True, default=str).encode()).hexdigest()[:12]
        try:
            model._echo_model_key = key
        except AttributeError:
            pass
    return key


class SessionSigns(PersonalSigns):
    """One visitor's taught signs, held in memory for their connection only.

    The browser keeps the fingerprints (never video or landmarks) and sends
    them again when it reconnects, so nothing is stored on the server.
    """

    MAX_WORDS = 40
    MAX_EXAMPLES = 6

    def __init__(self) -> None:
        super().__init__(custom_dir="")
        self._labels = {}
        self._emb = {}

    def add(self, language: str, label: str, embeddings: np.ndarray) -> int:
        """Add examples of *label* (newest kept, at most MAX_EXAMPLES); returns how many it now has."""
        e = np.asarray(embeddings, dtype=np.float32).reshape(-1, EMBED_DIM)
        if not len(e) or not np.isfinite(e).all():
            raise ValueError("bad fingerprint")
        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)
        labels = list(self._labels.get(language, []))
        emb = self._emb.get(language, np.zeros((0, EMBED_DIM), np.float32))
        if label not in labels and len(set(labels)) >= self.MAX_WORDS:
            raise ValueError(f"at most {self.MAX_WORDS} taught signs")
        others = [i for i, lab in enumerate(labels) if lab != label]
        mine = np.concatenate([emb[[i for i, lab in enumerate(labels) if lab == label]], e])[-self.MAX_EXAMPLES :]
        self._labels = {**self._labels, language: [labels[i] for i in others] + [label] * len(mine)}
        self._emb = {**self._emb, language: np.concatenate([emb[others], mine]).astype(np.float32)}
        return len(mine)

    def remove(self, language: str, label: str) -> None:
        labels = self._labels.get(language, [])
        rows = [i for i, lab in enumerate(labels) if lab != label]
        if len(rows) == len(labels):
            return
        emb = self._emb.get(language)
        self._labels = {**self._labels, language: [labels[i] for i in rows]}
        self._emb = {**self._emb, language: emb[rows] if rows else np.zeros((0, EMBED_DIM), np.float32)}

    def match(
        self,
        language: str,
        embedding: np.ndarray | None,
        similarity: float = MATCH_SIMILARITY,
        margin: float = MATCH_MARGIN,
        known: Collection[str] | None = None,
    ) -> PersonalMatch | None:
        """Words the sign model already knows (``known``) count after one correction;
        new words need MIN_EXAMPLES takes."""
        labels = self._labels.get(language, [])
        counts = {lab: labels.count(lab) for lab in set(labels)}
        need = {lab: 1 if known is not None and lab in known else MIN_EXAMPLES for lab in counts}
        rows = [i for i, lab in enumerate(labels) if counts[lab] >= need[lab]]
        if not rows:
            return None
        saved = self._labels, self._emb
        self._labels = {language: [labels[i] for i in rows]}
        self._emb = {language: self._emb[language][rows]}
        try:
            return super().match(language, embedding, similarity, margin)
        finally:
            self._labels, self._emb = saved
