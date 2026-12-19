"""On-disk cache for VLM chat-completions calls.

Nearly all of a run's time is spent waiting on the VLM (one call at a time, every
rerun asking the same questions about the same images again).  This answers a
request from disk when the exact same request (endpoint host, model, messages
including images, max_tokens, temperature) was answered before.  It changes nothing
on a first run: every call still goes to the configured image/VLM API.

* Only HTTP 200 answers with non-empty content are stored.
* A thread that sends the same request twice is retrying (it did not like the
  answer), so the second time goes to the API and replaces the stored answer.
  A different thread's earlier request (a parallel prefetch) does not count, so
  the main loop gets the prefetched answer.
* Directory: SCENEWEAVE_VLM_CACHE_DIR (main.py sets it to <run>/vlm_cache when
  unset).  SCENEWEAVE_VLM_CACHE=0 turns the cache off.

Patches requests.post once, like _vlm_instrument; import it after that module.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from urllib.parse import urlparse

import requests

_local = threading.local()
_stats = {"hit": 0, "miss": 0}
_stats_lock = threading.Lock()


def _key(url: str, payload: dict) -> str:
    body = {k: payload.get(k) for k in ("model", "messages", "max_tokens", "temperature",
                                        "top_p", "response_format", "tools")}
    body["_host"] = urlparse(url).netloc
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def _dir() -> Path | None:
    if os.environ.get("SCENEWEAVE_VLM_CACHE", "1") == "0":
        return None
    d = os.environ.get("SCENEWEAVE_VLM_CACHE_DIR")
    return Path(d) if d else None


def _response(url: str, content: bytes) -> requests.Response:
    r = requests.models.Response()
    r.status_code = 200
    r._content = content
    r.headers["Content-Type"] = "application/json"
    r.encoding = "utf-8"
    r.url = url
    r.from_vlm_cache = True
    return r


def _ok(r) -> bool:
    try:
        if getattr(r, "status_code", 0) != 200:
            return False
        c = r.json()["choices"][0]["message"].get("content")
        return bool(c and str(c).strip())
    except Exception:
        return False


def stats() -> dict:
    return dict(_stats)


if not getattr(requests, "_vlm_cache_patched", False):
    _orig_post = requests.post

    def _patched(url, *args, **kwargs):
        d = _dir()
        payload = kwargs.get("json")
        if d is None or not isinstance(url, str) or "chat/completions" not in url \
                or not isinstance(payload, dict):
            return _orig_post(url, *args, **kwargs)
        k = _key(url, payload)
        f = d / k[:2] / f"{k}.json"
        seen = getattr(_local, "seen", None)
        if seen is None:
            seen = _local.seen = set()
        retry = k in seen
        seen.add(k)
        if not retry and f.exists():
            try:
                r = _response(url, f.read_bytes())
                with _stats_lock:
                    _stats["hit"] += 1
                return r
            except Exception:
                pass
        r = _orig_post(url, *args, **kwargs)
        with _stats_lock:
            _stats["miss"] += 1
        if _ok(r):
            try:
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_bytes(r.content)
                os.replace(tmp, f)
            except Exception:
                pass
        return r

    requests.post = _patched
    requests._vlm_cache_patched = True
