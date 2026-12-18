"""Indoor / outdoor scene mode (12-18).

Outdoor mode (a parking lot, street, courtyard) keeps only a ground plane: no walls,
no ceiling, and metric scale comes from the relative sizes of objects in the image,
not from room dimensions.  Every outdoor change in the pipeline is gated on
is_outdoor(), so indoor scenes run exactly the code they ran before.

SCENEWEAVE_SCENE_MODE = auto (default) | indoor | outdoor.
auto asks the VLM once per scene and caches the answer in <out>/scene_mode.json.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path

_CACHE: dict[str, str] = {}

_PROMPT = """Is this photo taken INDOORS (inside a room with walls and a ceiling around the
camera: living room, bathroom, office, study, shop interior, ...) or OUTDOORS (open sky
above the camera: street, parking lot, courtyard, garden, park, plaza, ...)?
A room seen through a window is still indoors; a building facade seen from the street
is outdoors.
Answer raw JSON: {"mode": "indoor" | "outdoor", "reason": "<short>"}"""


def _out_dir() -> Path | None:
    d = os.environ.get("SCENEWEAVE_OUTPUT_DIR")
    return Path(d) if d else None


def mode(output_dir: str | Path | None = None, ref_image: str | Path | None = None) -> str:
    forced = os.environ.get("SCENEWEAVE_SCENE_MODE", "auto").strip().lower()
    if forced in ("indoor", "outdoor"):
        return forced
    out = Path(output_dir) if output_dir else _out_dir()
    if out is None:          # a run started before outdoor mode existed: stay indoor
        return "indoor"
    key = str(out)
    if key in _CACHE:
        return _CACHE[key]
    cache = out / "scene_mode.json" if out else None
    if cache is not None and cache.exists():
        m = json.loads(cache.read_text()).get("mode", "indoor")
        _CACHE[key] = m
        return m
    if _out_dir() is None:   # started by an older main.py (no mode decided): indoor
        return "indoor"
    ref = ref_image or os.environ.get("SCENEWEAVE_REF_IMAGE")
    m, reason = "indoor", "no image / VLM — default indoor"
    if ref and Path(ref).exists():
        try:
            from PIL import Image
            from object_placement.vlm_backend import vlm_post
            img = Image.open(ref).convert("RGB"); img.thumbnail((768, 768))
            buf = io.BytesIO(); img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            payload = {"model": "qwen3", "max_tokens": 120,
                       "chat_template_kwargs": {"enable_thinking": False},
                       "messages": [{"role": "user", "content": [
                           {"type": "text", "text": _PROMPT},
                           {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]}
            r = vlm_post(payload, timeout=120); r.raise_for_status()
            raw = r.json()["choices"][0]["message"]["content"]
            j = json.loads(re.search(r"\{[\s\S]*\}", raw).group())
            if str(j.get("mode", "")).lower().startswith("out"):
                m = "outdoor"
            reason = j.get("reason", "")
        except Exception as e:
            reason = f"VLM failed ({e}) — default indoor"
    print(f"[scene_mode] {m} — {reason}")
    if cache is not None:
        cache.write_text(json.dumps({"mode": m, "reason": reason}, indent=2))
    _CACHE[key] = m
    return m


def is_outdoor(output_dir: str | Path | None = None, ref_image: str | Path | None = None) -> bool:
    return mode(output_dir, ref_image) == "outdoor"
