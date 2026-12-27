"""Opt-in "process only these segments" switch for targeted re-runs.

A stage normally works on every segment of its domain.  When objects are added
to a finished scene afterwards (the check_missing recovery), only the NEW
segments may be processed: redoing the others would re-ask the VLM about them
and could change objects that were already right.

    SCENEWEAVE_ONLY_SEGMENTS="furniture:9,10;wall:3"

restricts the furniture stages to segments 9 and 10 and the wall-mounted
stages to segment 3; a domain that is not named is not restricted.  A domain
named with no indices ("decoration:") is restricted to NOTHING (its per-object
work is skipped, scene-level steps such as a re-bake still run).  A bare list
("9,10") applies to every domain.  Unset (the default) changes nothing.

Domain names: furniture, wall (= wall_mounted), ceiling, decoration
(= decorations).
"""
from __future__ import annotations

import contextlib
import json
import os
import re
from pathlib import Path

ENV = "SCENEWEAVE_ONLY_SEGMENTS"

_ALIAS = {"wall_mounted": "wall", "walls": "wall", "decorations": "decoration",
          "decor": "decoration"}


def canon(domain: str) -> str:
    d = str(domain or "").strip().lower()
    return _ALIAS.get(d, d)


def _ints(text: str) -> set[int]:
    out: set[int] = set()
    for tok in text.replace(" ", "").split(","):
        if tok:
            out.add(int(tok))
    return out


def parse(spec: str | None) -> "dict[str, set[int]] | set[int] | None":
    """None (no restriction), a set (every domain) or {domain: set}."""
    if spec is None or not str(spec).strip():
        return None
    spec = str(spec).strip()
    if ":" not in spec:
        return _ints(spec)
    out: dict[str, set[int]] = {}
    for part in spec.split(";"):
        if not part.strip():
            continue
        dom, _, idxs = part.partition(":")
        out[canon(dom)] = _ints(idxs)
    return out


def selected(domain: str) -> "set[int] | None":
    """Indices of `domain` to process, or None when the domain is not restricted."""
    p = parse(os.environ.get(ENV))
    if p is None:
        return None
    if isinstance(p, set):
        return set(p)
    d = canon(domain)
    return set(p[d]) if d in p else None


def keep(domain: str, idx) -> bool:
    sel = selected(domain)
    if sel is None:
        return True
    try:
        return int(idx) in sel
    except (TypeError, ValueError):
        return False


def index_in_name(name: str) -> "int | None":
    """Segment index in a per-object file name: inpaint_09_rug.glb, decor_03_vase → 9, 3."""
    m = re.match(r"^[A-Za-z]+_(\d+)(?:_|$)", Path(str(name)).name)
    return int(m.group(1)) if m else None


def format_spec(by_domain: "dict[str, list[int] | set[int]]") -> str:
    return ";".join(f"{canon(d)}:{','.join(str(i) for i in sorted(v))}"
                    for d, v in by_domain.items())


@contextlib.contextmanager
def scoped(by_domain: "dict[str, list[int] | set[int]]"):
    """Set the restriction for the duration of a block, then restore the old value."""
    old = os.environ.get(ENV)
    os.environ[ENV] = format_spec(by_domain)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = old


def merge_sidecar(path: Path, new: dict) -> dict:
    """With a restriction active a stage computed only some objects: keep the
    other objects' entries already in its sidecar JSON instead of dropping them."""
    merged: dict = {}
    try:
        if Path(path).exists():
            old = json.loads(Path(path).read_text())
            if isinstance(old, dict):
                merged.update(old)
    except Exception:
        pass
    merged.update(new)
    return merged
