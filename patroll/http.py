"""Shared HTTP client: caching, rate-limiting, retries.

Every fetch goes through `get()` so we get consistent caching to data/cache/ and
polite request pacing. Parsing layers stay pure — they only see cached text.
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Optional

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

log = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 "
    "patroll-pipeline/0.1 (research)"
)

_last_request_at: dict[str, float] = {}
_MIN_INTERVAL_SEC = 1.5   # Per-host polite delay


def _cache_path(url: str) -> Path:
    h = hashlib.sha256(url.encode()).hexdigest()[:24]
    return CACHE_DIR / f"{h}.html"


def _host_throttle(url: str) -> None:
    host = url.split("/")[2] if "://" in url else url
    now = time.time()
    last = _last_request_at.get(host, 0)
    delta = now - last
    if delta < _MIN_INTERVAL_SEC:
        time.sleep(_MIN_INTERVAL_SEC - delta)
    _last_request_at[host] = time.time()


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=20),
    retry=retry_if_exception_type((requests.RequestException,)),
    reraise=True,
)
def _fetch(url: str, headers: Optional[dict] = None, timeout: int = 30) -> str:
    _host_throttle(url)
    h = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}
    if headers:
        h.update(headers)
    log.info("GET %s", url)
    r = requests.get(url, headers=h, timeout=timeout)
    r.raise_for_status()
    return r.text


def get(url: str, *, force: bool = False, headers: Optional[dict] = None) -> str:
    """Return page text, using on-disk cache unless `force=True`."""
    cache = _cache_path(url)
    if cache.exists() and not force:
        return cache.read_text(encoding="utf-8")
    text = _fetch(url, headers=headers)
    cache.write_text(text, encoding="utf-8")
    return text


def cache_path_for(url: str) -> str:
    return str(_cache_path(url))
