"""Download + cache ARRL W1AW code-practice MP3s and matching text files.

The ARRL publishes paired <date>.mp3 / <date>.txt files per speed. This module
scrapes the index page for a given speed, downloads N pairs, and caches them
under ``data/arrl/<wpm>/``.

Network calls are made lazily; nothing is downloaded at import time.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin

import requests

_INDEX_URLS: dict[int, str] = {
    5:  "http://www.arrl.org/5-wpm-code-archive",
    15: "http://www.arrl.org/15-wpm-code-archive",
    20: "http://www.arrl.org/20-wpm-code-archive",
    25: "http://www.arrl.org/25-wpm-code-archive",
    30: "http://www.arrl.org/30-wpm-code-archive",
    35: "http://www.arrl.org/35-wpm-code-archive",
    40: "http://www.arrl.org/40-wpm-code-archive",
}

_HREF_RE = re.compile(r'href=["\']([^"\']+\.(?:mp3|txt))["\']', re.IGNORECASE)


@dataclass
class ArrlPair:
    wpm: int
    stem: str            # e.g. "2024-03-15"
    audio_path: Path
    text_path: Path

    def reference_text(self) -> str:
        return self.text_path.read_text(encoding="utf-8", errors="replace")


def _scrape_index(wpm: int, session: requests.Session) -> list[tuple[str, str]]:
    if wpm not in _INDEX_URLS:
        raise ValueError(f"Unsupported WPM {wpm}")
    resp = session.get(_INDEX_URLS[wpm], timeout=30)
    resp.raise_for_status()
    hrefs = _HREF_RE.findall(resp.text)
    # Group by stem (filename without extension).
    pairs: dict[str, dict[str, str]] = {}
    for href in hrefs:
        full = urljoin(resp.url, href)
        stem, ext = os.path.splitext(os.path.basename(href))
        ext = ext.lower().lstrip(".")
        pairs.setdefault(stem, {})[ext] = full
    complete = [(stem, p) for stem, p in pairs.items() if "mp3" in p and "txt" in p]
    complete.sort(key=lambda kv: kv[0], reverse=True)  # newest first by filename
    return [(stem, urls) for stem, urls in complete]


def _download(url: str, dest: Path, session: requests.Session) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with session.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 15):
                if chunk:
                    fh.write(chunk)
        tmp.replace(dest)


def fetch(wpm: int, count: int, cache_dir: str | os.PathLike = "data/arrl") -> list[ArrlPair]:
    """Download ``count`` (mp3, txt) pairs for ``wpm`` and return their paths."""
    cache = Path(cache_dir) / str(wpm)
    session = requests.Session()
    session.headers["User-Agent"] = "morse-llm-experiment/0.1"
    pairs = _scrape_index(wpm, session)[:count]
    out: list[ArrlPair] = []
    for stem, urls in pairs:
        audio = cache / f"{stem}.mp3"
        text = cache / f"{stem}.txt"
        _download(urls["mp3"], audio, session)
        _download(urls["txt"], text, session)
        out.append(ArrlPair(wpm=wpm, stem=stem, audio_path=audio, text_path=text))
    return out


def load_cached(wpm: int, cache_dir: str | os.PathLike = "data/arrl") -> list[ArrlPair]:
    """Return already-downloaded pairs without hitting the network."""
    cache = Path(cache_dir) / str(wpm)
    if not cache.exists():
        return []
    pairs: list[ArrlPair] = []
    for mp3 in sorted(cache.glob("*.mp3")):
        txt = mp3.with_suffix(".txt")
        if txt.exists():
            pairs.append(ArrlPair(wpm=wpm, stem=mp3.stem, audio_path=mp3, text_path=txt))
    return pairs
