#!/usr/bin/env python
"""Fetch three more open sources of Indian Sign Language videos (Hugging Face, no sign-up).

* ``gov``        ISLRTC's Indian Sign Language Dictionary (Government of India, data.gov.in), from
                 the re-encoded copy silentone0725/Indian_Sign_Language_Data.gov_Rencoded (MIT).
                 Only the words Echo's ISL sign model knows.
* ``bridgeconn`` BridgeConn Sign Dictionary ISL, 3,077 words (CC BY-SA 4.0).  Every word is kept:
                 known ones for the sign model, the rest for a bigger vocabulary later.
* ``spelling``   ISL-Fingerspelling (WSLP 2025): 1,308 spelled words from real signing, every
                 letter timed (CC BY-NC 4.0: NON-COMMERCIAL).

Writes ``data/datasets/isl-more/<name>.zip`` (one folder per word, stored uncompressed) for
``extract_video_dataset.py --kind folders``.  Downloaded files are untrusted: run with -I.

    python -I scripts/fetch_isl_more.py gov bridgeconn spelling
"""

from __future__ import annotations

import io
import json
import re
import shutil
import sys
import tarfile
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/datasets/isl-more"
GOV = "silentone0725/Indian_Sign_Language_Data.gov_Rencoded"
BRIDGE = "bridgeconn/sign-dictionary-isl"
SPELL = "kirandevraj/ISL-Fingerspelling"

# Dictionary entries that mean the same as an Echo word but are filed under another name.
SAME = {
    "animals": "animal", "big": "big_large", "large": "big_large", "birds": "bird", "brinjal_eggplant": "brinjal",
    "eggplant": "brinjal", "mobile_phone": "cell_phone", "clean_tidy": "clean", "clothes": "clothing",
    "crowd_horde_mass_throng": "crowd", "cry_weep": "cry", "cry_sob": "cry", "curve": "curved",
    "death_deceased": "death", "house_home": "house", "home": "house", "male_masculine": "male",
    "pants_trousers": "pant", "pants": "pant", "trousers": "pant", "parents": "parent", "small": "small_little",
    "little": "small_little", "road": "street_or_road", "street": "street_or_road", "shop": "store_or_shop",
    "store": "store_or_shop", "landline_telephone_phoneline": "telephone", "week_one_week": "week",
    "woman_female": "woman", "writer_author": "writer", "wrong_incorrect": "wrong", "ok": "alright",
    "airplane": "plane", "aeroplane": "plane", "cycle": "bicycle", "tshirt": "t_shirt", "sports": "sport",
    "railway_station": "train_station", "thanks": "thank_you", "fedup_bored": "fedup", "me": "i", "i_me": "i",
    "color": "colour", "gray": "grey", "tortoise": "turtle", "photo": "photograph", "mathematics": "maths",
}  # fmt: skip


def word(name: str) -> str | None:
    """'Adult_(Sign_2) (1)' -> 'adult'; None when the brackets name another meaning, e.g. 'Ball_(Cricket)'."""
    name = re.sub(r"[-_ ]+english\s*$", "", name.lower())
    for inside in re.findall(r"\((.*?)\)", name):
        if not re.fullmatch(r"\s*(sign[_ ]*)?\d+\s*", inside):
            return None
    name = re.sub(r"\(.*?\)", "", name)
    name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    return SAME.get(name, name) or None


def known_words() -> set[str]:
    return set(json.loads((ROOT / "models/isl_signs.json").read_text(encoding="utf-8"))["labels"])


def download(repo: str, name: str, to: Path) -> Path:
    """One file, trying again through network drops for up to a day."""
    from huggingface_hub import hf_hub_download

    for attempt in range(1440):
        try:
            return Path(hf_hub_download(repo, name, repo_type="dataset", local_dir=to))
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code in (401, 403, 404) or attempt == 1439:
                raise
            print(f"  {name}: {type(e).__name__}, trying again in a minute", flush=True)
            time.sleep(60)
    raise AssertionError


def finish(part: Path, name: str, words: Counter) -> None:
    part.replace(OUT / f"{name}.zip")
    print(f"{name}: {sum(words.values()):,} videos, {len(words):,} words", flush=True)


def gov() -> None:
    from huggingface_hub import HfApi

    known, words, tmp = known_words(), Counter(), OUT / "gov-dl"
    files = [s.rfilename for s in HfApi().dataset_info(GOV).siblings if s.rfilename.endswith(".mp4")]
    todo = [(f, w) for f in files if (w := word(Path(f).stem)) in known]
    with zipfile.ZipFile(OUT / "isl-gov.part", "w") as z, ThreadPoolExecutor(6) as pool:
        for n, ((_f, w), got) in enumerate(zip(todo, pool.map(lambda t: download(GOV, t[0], tmp), todo)), 1):
            z.write(got, f"{w}/gov_{n:04d}.mp4")
            words[w] += 1
            if n % 50 == 0:
                print(f"  gov {n}/{len(todo)}", flush=True)
    finish(OUT / "isl-gov.part", "isl-gov", words)
    shutil.rmtree(tmp)


class RemoteFile(io.RawIOBase):
    """A file on the Hub read piece by piece, so a tar's clips can be picked without its other data."""

    def __init__(self, repo: str, name: str, block: int = 4096) -> None:
        from huggingface_hub import get_hf_file_metadata, hf_hub_url

        self.url = hf_hub_url(repo, name, repo_type="dataset")
        self.size = get_hf_file_metadata(self.url).size
        self.pos, self.block, self.start, self.buf = 0, block, 0, b""
        self.web = self._session()
        self.direct = ""

    @staticmethod
    def _session():
        import requests

        return requests.Session()

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def fetch(self, start: int, n: int) -> bytes:
        end = min(start + n, self.size)
        for _ in range(1440):
            try:
                r = self.web.get(self.direct or self.url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=60)
                if r.status_code == 206 and len(r.content) == end - start:
                    self.direct = r.url  # the signed address, so later pieces skip the redirect
                    return r.content
                self.direct = ""  # the signed address ran out
                time.sleep(2)
            except OSError:  # includes requests' errors: no network, try again in a minute
                self.direct = ""
                time.sleep(60)
        raise RuntimeError(f"could not read {self.url}")

    def read(self, n: int = -1) -> bytes:
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.start <= self.pos and self.pos + n <= self.start + len(self.buf)):
            self.start, self.buf = self.pos, self.fetch(self.pos, max(n, self.block))
        at = self.pos - self.start
        self.pos += n
        return self.buf[at : at + n]


def bridge_word(meta: dict) -> str | None:
    """The word a BridgeConn clip shows; 'causes 1' and 'causes 2' are two ways to sign one word."""
    text = (meta.get("transcript") or {}).get("text") or ""
    return word(re.sub(r"\s+\d+\s*$", "", text))


def bridge_index(shard: int) -> list[dict]:
    """Where each word's video sits inside one of BridgeConn's tar files."""
    saved = OUT / f"bridge-{shard}.json"
    if saved.exists():
        return json.loads(saved.read_text(encoding="utf-8"))
    clips: dict[str, dict] = {}
    with tarfile.open(fileobj=RemoteFile(BRIDGE, f"shard_{shard:05d}-train.tar"), mode="r:") as t:
        for m in t:
            stem, _, ext = m.name.partition(".")
            if m.isfile() and ext == "mp4":
                clips.setdefault(stem, {}).update(shard=shard, start=m.offset_data, size=m.size)
            elif m.isfile() and ext == "json":
                clips.setdefault(stem, {})["word"] = bridge_word(json.loads(t.extractfile(m).read()))
    found = [c for c in clips.values() if c.get("word") and "start" in c]
    if not found:
        raise RuntimeError(f"no words found in BridgeConn file {shard}: has its layout changed?")
    saved.write_text(json.dumps(found), encoding="utf-8")
    print(f"  bridgeconn file {shard}: {len(found)} words", flush=True)
    return found


def bridgeconn() -> None:
    known = known_words()
    with ThreadPoolExecutor(7) as pool:
        clips = [c for found in pool.map(bridge_index, range(1, 8)) for c in found]
    remote = threading.local()

    def video(c: dict) -> bytes:
        files = remote.__dict__.setdefault("files", {})
        if c["shard"] not in files:
            files[c["shard"]] = RemoteFile(BRIDGE, f"shard_{c['shard']:05d}-train.tar")
        return files[c["shard"]].fetch(c["start"], c["size"])

    for name, mine in (
        ("isl-bridge", [c for c in clips if c["word"] in known]),
        ("isl-bridge-other", [c for c in clips if c["word"] not in known]),
    ):
        if (OUT / f"{name}.zip").exists():
            continue
        print(f"  {name}: {len(mine):,} videos, {sum(c['size'] for c in mine) / 1e9:.2f} GB", flush=True)
        words: Counter = Counter()
        with zipfile.ZipFile(OUT / f"{name}.part", "w") as z, ThreadPoolExecutor(4) as pool:
            for n in range(0, len(mine), 40):  # in groups, so only a few videos wait in memory
                for c, data in zip(mine[n : n + 40], pool.map(video, mine[n : n + 40])):
                    z.writestr(f"{c['word']}/bridge_{c['shard']}{c['start']}.mp4", data)
                    words[c["word"]] += 1
        finish(OUT / f"{name}.part", name, words)


def spelling() -> None:
    import csv

    tmp = OUT / "spelling"
    for f in ("letter_annotations.csv", "signer_split.csv"):
        download(SPELL, f, tmp)
    with open(tmp / "signer_split.csv", encoding="utf-8", newline="") as f:
        uids = [r["uid"] for r in csv.DictReader(f)]
    words: Counter = Counter()
    with zipfile.ZipFile(OUT / "isl-spelling.part", "w") as z, ThreadPoolExecutor(6) as pool:
        got = pool.map(lambda uid: download(SPELL, f"videos/{uid}.mp4", tmp), uids)
        for n, (uid, p) in enumerate(zip(uids, got), 1):
            z.write(p, f"spelled/{uid}.mp4")
            p.unlink()
            words["spelled"] += 1
            if n % 200 == 0:
                print(f"  spelling {n}/{len(uids)}", flush=True)
    finish(OUT / "isl-spelling.part", "isl-spelling", words)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    zips = {"gov": "isl-gov", "bridgeconn": "isl-bridge-other", "spelling": "isl-spelling"}
    for source in sys.argv[1:]:
        if (OUT / f"{zips[source]}.zip").exists():
            print(f"{source}: already fetched")
        else:
            {"gov": gov, "bridgeconn": bridgeconn, "spelling": spelling}[source]()
