"""
echo.data.community — Community sign dataset
=============================================

Signers contribute recordings of a sign (hand/body *landmarks only*, never
video).  Each recording is two files with the same stem::

    <stem>.npy    float32 array (frames, 189)
    <stem>.json   metadata (label, language, consent, optional credit, ...)

Recordings live in one of two folders:

* ``approved`` — the folder the recognizer learns from (``paths.custom_data_dir``)
* ``pending``  — waiting for review (only used when review is required)

Approved recordings can be downloaded by anyone as an open dataset.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
import unicodedata
import zipfile
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "CONSENT_VERSION",
    "DATASET_LICENSE",
    "CommunityStore",
    "RateLimiter",
    "normalise_contributor",
]

CONSENT_VERSION = "2026-12"
DATASET_LICENSE = "CC BY 4.0"
DATASET_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"

_CONTRIBUTOR_PUNCT = frozenset(" .-_'")
_PREVIEW_FRAMES = 16


def normalise_contributor(value: object) -> str | None:
    """Validate an optional display name used to credit a contributor.

    Empty → ``None`` (anonymous).  Otherwise 1–40 letters/digits (any
    script) plus space, ``.``, ``-``, ``_`` and apostrophe.
    """
    text = unicodedata.normalize("NFC", str(value or "").strip())
    if not text:
        return None
    text = " ".join(text.split())
    if len(text) > 40 or not all(
        ch in _CONTRIBUTOR_PUNCT or unicodedata.category(ch)[0] in {"L", "M", "N"} for ch in text
    ):
        raise ValueError("name must be up to 40 letters, digits, spaces or . - _ '")
    return text


class RateLimiter:
    """Sliding-window limiter keyed by client (e.g. IP address)."""

    def __init__(self, max_events: int, window_seconds: float) -> None:
        self.max_events = max_events
        self.window = window_seconds
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._events.setdefault(key, deque())
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.max_events:
                return False
            q.append(now)
            if len(self._events) > 10_000:  # bound memory: forget callers with nothing in the window
                for k in [k for k, v in self._events.items() if not v or now - v[-1] > self.window]:
                    del self._events[k]
                while len(self._events) > 10_000:  # still too many (many fresh addresses): oldest first
                    del self._events[next(iter(self._events))]
            return True


class CommunityStore:
    """Approved + pending community recordings on disk."""

    def __init__(self, approved_dir: str | Path, pending_dir: str | Path) -> None:
        self.approved_dir = Path(approved_dir)
        self.pending_dir = Path(pending_dir)
        self._lock = threading.Lock()
        self._stats_cache: tuple[float, dict[str, Any]] | None = None

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def _dir(self, status: str) -> Path:
        if status == "approved":
            return self.approved_dir
        if status == "pending":
            return self.pending_dir
        raise ValueError("status must be 'approved' or 'pending'")

    def list(self, status: str = "approved") -> list[dict[str, Any]]:
        """Metadata for every recording in *status*, newest first."""
        folder = self._dir(status)
        items: list[dict[str, Any]] = []
        if not folder.exists():
            return items
        for meta_path in folder.glob("*.json"):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(meta, dict) or not meta.get("label"):
                continue
            meta.setdefault("id", meta_path.stem)
            meta["status"] = status
            items.append(meta)
        items.sort(key=lambda m: str(m.get("timestamp", "")), reverse=True)
        return items

    def _find(self, status: str, sample_id: str) -> Path | None:
        """Locate ``<id>.json`` by comparing stems — never joins user input into a path."""
        folder = self._dir(status)
        if not folder.exists() or not isinstance(sample_id, str) or not sample_id:
            return None
        for meta_path in folder.glob("*.json"):
            if meta_path.stem == sample_id:
                return meta_path
        return None

    def preview(self, status: str, sample_id: str) -> dict[str, Any] | None:
        """A few frames of 2-D hand points for reviewing a recording."""
        meta_path = self._find(status, sample_id)
        if meta_path is None:
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        npy_path = meta_path.with_suffix(".npy")
        if not npy_path.exists():
            return None
        seq = np.load(npy_path)
        if seq.ndim != 2 or seq.shape[1] < 126:
            return None
        idx = np.linspace(0, len(seq) - 1, num=min(_PREVIEW_FRAMES, len(seq))).round().astype(int)
        frames = [
            [[round(float(x), 4), round(float(y), 4)] for x, y, _ in seq[i, :126].reshape(42, 3)]
            for i in idx
        ]
        return {"id": sample_id, "label": meta.get("label"), "frames": frames}

    # ------------------------------------------------------------------
    # Review
    # ------------------------------------------------------------------

    def approve(self, sample_id: str) -> dict[str, Any] | None:
        with self._lock:
            meta_path = self._find("pending", sample_id)
            if meta_path is None:
                return None
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            npy_src = meta_path.with_suffix(".npy")
            self.approved_dir.mkdir(parents=True, exist_ok=True)
            meta["status"] = "approved"
            meta["reviewed_at"] = datetime.now(timezone.utc).isoformat()
            if npy_src.exists():
                os.replace(npy_src, self.approved_dir / npy_src.name)
            (self.approved_dir / meta_path.name).write_text(
                json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            meta_path.unlink(missing_ok=True)
            self._stats_cache = None
            return meta

    def reject(self, sample_id: str, status: str = "pending") -> bool:
        with self._lock:
            meta_path = self._find(status, sample_id)
            if meta_path is None:
                return False
            meta_path.with_suffix(".npy").unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            self._stats_cache = None
            return True

    def pending_count(self) -> int:
        if not self.pending_dir.exists():
            return 0
        return sum(1 for _ in self.pending_dir.glob("*.json"))

    def invalidate(self) -> None:
        self._stats_cache = None

    # ------------------------------------------------------------------
    # Public stats & dataset
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        cached = self._stats_cache
        if cached and time.monotonic() - cached[0] < 10:
            return cached[1]
        # Only recordings the signer agreed to share count as the open dataset;
        # private signs taught on a personal install stay out of it.
        approved = [m for m in self.list("approved")
                    if m.get("shared") is True and m.get("kind") != "sentence"]
        languages: dict[str, dict[str, Any]] = {}
        contributors: set[str] = set()
        for meta in approved:
            lang = str(meta.get("language", "asl")).lower()
            entry = languages.setdefault(lang, {"recordings": 0, "signs": {}})
            entry["recordings"] += 1
            label = str(meta["label"])
            entry["signs"][label] = entry["signs"].get(label, 0) + 1
            if meta.get("contributor"):
                contributors.add(str(meta["contributor"]))
        result = {
            "languages": {
                lang: {
                    "recordings": v["recordings"],
                    "sign_count": len(v["signs"]),
                    "signs": sorted(
                        ({"label": k, "recordings": n} for k, n in v["signs"].items()),
                        key=lambda d: (-d["recordings"], d["label"]),
                    ),
                }
                for lang, v in languages.items()
            },
            "total_recordings": len(approved),
            "contributors": sorted(contributors, key=str.casefold),
            "pending": self.pending_count(),
            "license": DATASET_LICENSE,
            "license_url": DATASET_LICENSE_URL,
        }
        self._stats_cache = (time.monotonic(), result)
        return result

    def build_export_zip(self, language: str | None = None, reviewed: bool = True) -> io.BytesIO:
        """Zip of approved recordings (optionally one language) with docs."""
        approved = [
            m for m in self.list("approved")
            if m.get("shared") is True
            and (language is None or str(m.get("language", "asl")).lower() == language)
        ]
        buf = io.BytesIO()
        credited: set[str] = set()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            index_lines = []
            for meta in approved:
                npy = self.approved_dir / Path(str(meta.get("npy_file", ""))).name
                if not npy.is_file():
                    continue
                lang = str(meta.get("language", "asl")).lower()
                arc = f"samples/{lang}/{npy.name}"
                zf.write(npy, arcname=arc)
                if meta.get("contributor"):
                    credited.add(str(meta["contributor"]))
                index_lines.append(json.dumps({
                    "id": meta.get("id"),
                    "file": arc,
                    "label": meta.get("label"),
                    "language": lang,
                    "num_frames": meta.get("num_frames"),
                    "feature_dim": meta.get("feature_dim"),
                    "fps_estimate": meta.get("fps_estimate"),
                    "recorded_at": meta.get("timestamp"),
                    "contributor": meta.get("contributor"),
                }, ensure_ascii=False))
            zf.writestr("metadata.jsonl", "\n".join(index_lines) + ("\n" if index_lines else ""))
            zf.writestr("README.md", _dataset_readme(len(index_lines), language, sorted(credited, key=str.casefold), reviewed))
        buf.seek(0)
        return buf


def _dataset_readme(count: int, language: str | None, credited: list[str], reviewed: bool) -> str:
    scope = {"asl": "American Sign Language", "isl": "Indian Sign Language"}.get(language or "", "ASL and ISL")
    review = " and every recording was reviewed\nbefore publication" if reviewed else ""
    credits = "\n".join(f"- {name}" for name in credited) or "- (contributors chose not to be named)"
    return f"""# Echo community sign dataset — {scope}

{count} recordings of signs, contributed by signers through Echo.

## What's inside

- `samples/<language>/<id>.npy` — float32 array, shape `(frames, 189)`.
  Each frame is MediaPipe Holistic landmarks (normalised image x, y, z):
  - `0:63`    left hand, 21 points
  - `63:126`  right hand, 21 points
  - `126:159` upper body, 11 pose points (indices 0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16)
  - `159:189` face, 10 points (indices 1, 33, 61, 199, 263, 291, 4, 13, 14, 78)
  Missing parts are zeros.  Left/right are the signer's own hands.
- `metadata.jsonl` — one line per recording: label, language, frame count,
  recording time, and the contributor's name if they chose to be credited.

No video, images or audio were ever stored.  Every contributor agreed to
share their recording under this licence{review}.

## Licence

{DATASET_LICENSE} — {DATASET_LICENSE_URL}
Credit: "Echo community sign dataset" and the contributors below.

## Contributors

{credits}
"""
