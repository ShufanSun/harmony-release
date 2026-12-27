"""What kind of thing an object is, decided by the VLM instead of fixed word lists.

Placement rules depend on properties of an object, not on its name: a sofa, a
banquette and a chaise all seat people side by side; a rug, a doormat and a
yoga mat all lie flat on the floor.  Rules written as lists of names
(``if obj_type in ("sofa", "couch", "loveseat")``) silently miss every
synonym and every object nobody listed.  Here each rule asks for a TRAIT, and
the VLM answers what the traits of a given label are, once per label.

    from object_placement.object_traits import trait, typical_size_m
    if trait(obj_type, "multi_seat"): ...
    w, d, h = typical_size_m(obj_type)

Answers are cached per run in ``<output dir>/object_traits.json`` (the output
dir comes from ``SCENEWEAVE_OUTPUT_DIR``), so a label costs one VLM call per
scene and a resumed run asks nothing.  ``prefetch(labels)`` asks for many
labels in one call.  ``SCENEWEAVE_TRAITS_FILE`` points to a fixed answer file
instead (tests, offline replays).

When the VLM cannot be reached, labels found in the bundled reference answers
(``data/object_traits_reference.json``, written the same way for common room
objects) use those, with a warning; any other label reads False for every trait
and None for its size.  Nothing from a failed call is cached, so the next call
asks the VLM again.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

# name -> the question the VLM answers for a label (true / false).
TRAITS: dict[str, str] = {
    "seating":            "people sit on it (any seat: sofa, chair, stool, bench, ottoman used as a seat)",
    "multi_seat":         "it seats two or more people side by side (sofa, loveseat, sectional, bench, banquette)",
    "bed":                "it is a bed or other sleeping surface (incl. daybed, mattress)",
    "removable_pillows":  "it is seating that usually carries loose decorative throw pillows that are not part of it",
    "upholstered":        "it is usually covered in fabric or leather upholstery",
    "table":              "its main use is a flat top surface: any table or desk",
    "low_table":          "it is a low table set in front of or beside seating (coffee table, side table, end table)",
    "small_side_table":   "it is a small table that stands beside other furniture (side table, end table, nightstand)",
    "chairs_tuck_under":  "chairs are normally pushed in under it (desk, dining table, work table)",
    "storage_box":        "it is box-shaped storage furniture (cabinet, dresser, bookcase, sideboard, wardrobe, TV stand)",
    "against_wall":       "it normally stands with its back flush against a wall (sofa, bed headboard, bookcase, dresser)",
    "rectangular_top":    "its footprint or top is normally rectangular rather than round or irregular",
    "no_clear_front":     "it looks about the same from every side, so it has no front to orient (plant, vase, round stool)",
    "floor_covering":     "it lies flat on the floor (rug, carpet, mat)",
    "wall_opening":       "it is an opening in a wall (window, door, doorway, archway)",
    "flat_on_wall":       "it is a flat, thin thing on or in a wall plane (window, door, painting, framed photo, mirror, poster)",
    "framed_art":         "it is a framed picture, painting, photo, poster or mirror hung on a wall",
    "wall_mounted":       "it is normally attached to a wall rather than standing on the floor or a surface",
    "ceiling_mounted":    "it normally hangs from or is fixed to the ceiling (chandelier, pendant lamp, ceiling fan)",
    "window_covering":    "it covers a window (curtain, blind, shutter)",
    "screen":             "it is a screen or input device that faces its user (TV, monitor, laptop, keyboard)",
    "light_source":       "it is mainly a light source (any lamp, lantern, candle, sconce)",
    "soft_textile":       "it is a soft textile item that rests on furniture (pillow, cushion, throw, blanket)",
    "small_decor":        "it is a small item placed on furniture or shelves (book, vase, cup, tray, plant pot, clock)",
    "floor_furniture":    "it is a piece of furniture that stands on the floor",
    "holds_items":        "small items are commonly placed on top of it",
    "plant":              "it is a plant or tree, real or artificial (incl. a potted plant)",
    "mirror":             "it is a mirror (a reflective glass surface)",
    "glazed":             "it is mainly a pane of glass that lets daylight in (window, skylight, glass door)",
    "reaches_floor":      "on a wall it normally runs down to the floor (door, floor-length curtain), unlike a window",
    "matching_set":       "several identical copies of it are often used together in one room (dining chairs, bar stools, matching sofas)",
    "l_shaped":           "it is L-shaped or seats people facing two directions (sectional or corner sofa)",
    "drapes_over":        "it is a loose textile draped over furniture rather than a rigid object (throw, blanket)",
    "furniture_part":     "it is normally a built-in part of a larger piece of furniture rather than a separate object (seat cushion, back cushion)",
    "built_in":           "it is built into the room's structure rather than movable (fireplace, built-in shelving, radiator)",
    "has_arms":           "it is a seat with armrests",
    "backless_seat":      "it is a seat without a backrest (stool, ottoman, pouf, bench)",
    "open_shelving":      "it is open shelving with no doors in front (bookcase, shelf unit)",
    "open_vessel":        "it is a large open-topped fixture that people or things go INTO rather than onto (bathtub, shower tray, hot tub)",
    "scene_surface":      "it is part of the surroundings rather than an object: the ground or a ground surface (road, pavement, lawn, parking lot), the sky, or a wall, floor or ceiling",
    "building":           "it is a whole building or a building facade (house, tower, storefront, church)",
}

_SIZE_KEY = "typical_size_m"     # [width, depth, height] in metres, or null

_REFERENCE = Path(__file__).with_name("data") / "object_traits_reference.json"
_reference: dict[str, dict] | None = None

_lock = threading.Lock()
_failed: set[str] = set()      # labels a VLM call already failed on, in this process
_cache: dict[str, dict] = {}
_loaded_from: str | None = None
_warned = False


def norm(label: str) -> str:
    """Canonical key for a label: lower case, words joined by '_'."""
    return re.sub(r"[^a-z0-9]+", "_", str(label or "").lower()).strip("_")


def _cache_path() -> Path | None:
    fixed = os.environ.get("SCENEWEAVE_TRAITS_FILE")
    if fixed:
        return Path(fixed)
    out = os.environ.get("SCENEWEAVE_OUTPUT_DIR")
    return Path(out) / "object_traits.json" if out else None


def _load() -> None:
    global _loaded_from
    p = _cache_path()
    key = str(p) if p else None
    if key == _loaded_from:
        return
    _cache.clear()
    if p and p.exists():
        try:
            _cache.update({norm(k): v for k, v in json.loads(p.read_text()).items()})
        except Exception as e:
            print(f"[traits] could not read {p}: {e}")
    _loaded_from = key


def _save() -> None:
    p = _cache_path()
    if not p or os.environ.get("SCENEWEAVE_TRAITS_FILE"):
        return                                   # a fixed answer file is read-only
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(p.read_text()) if p.exists() else {}
        old.update(_cache)                       # another process may have added labels
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(old, indent=1, sort_keys=True))
        tmp.replace(p)
    except Exception as e:
        print(f"[traits] could not write {p}: {e}")


def _stale(rec) -> bool:
    """A cached answer written before a trait was added to TRAITS lacks that
    trait.  Such a label is asked again (once) and only the missing traits are
    filled in, so the answers a run already acted on never change mid-run."""
    return isinstance(rec, dict) and any(k not in rec for k in TRAITS)


def _prompt(labels: list[str]) -> str:
    lines = "\n".join(f'  "{k}": {q}' for k, q in TRAITS.items())
    return (
        "For each object label below, as it would appear in a photo of a room or an outdoor "
        "scene, say which "
        "of these properties are true of that kind of object in general:\n"
        f"{lines}\n"
        f'Also give "{_SIZE_KEY}": its typical [width, depth, height] in metres '
        "(width = its longest horizontal side as seen from its front; null if it varies too much).\n\n"
        "Labels:\n" + "\n".join(f"- {l}" for l in labels) + "\n\n"
        "Answer with ONLY a JSON object mapping each label, exactly as written, to an object "
        f'with every property name above as true/false plus "{_SIZE_KEY}".'
    )


def _ask(labels: list[str]) -> dict[str, dict]:
    from object_placement.vlm_backend import vlm_post
    payload = {
        "model": "qwen3",
        "messages": [{"role": "user", "content": [{"type": "text", "text": _prompt(labels)}]}],
        "max_tokens": 400 + 450 * len(labels),
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = vlm_post(payload, timeout=180)
    r.raise_for_status()
    raw = r.json()["choices"][0]["message"]["content"] or ""
    raw = re.sub(r"```[a-z]*\n?", "", raw).strip("` \n")
    m = re.search(r"\{[\s\S]*\}", raw)
    data = json.loads(m.group(0)) if m else {}
    out = {}
    for lab, v in data.items():
        if not isinstance(v, dict):
            continue
        rec = {k: bool(v.get(k, False)) for k in TRAITS}
        sz = v.get(_SIZE_KEY)
        rec[_SIZE_KEY] = ([float(x) for x in sz[:3]]
                          if isinstance(sz, (list, tuple)) and len(sz) >= 3
                          and all(isinstance(x, (int, float)) for x in sz[:3]) else None)
        out[norm(lab)] = rec
    return out


def prefetch(labels) -> None:
    """Ask the VLM about every label not yet known, in one call."""
    global _warned
    with _lock:
        _load()
        todo = sorted({k for k in (norm(l) for l in labels)
                       if k and (k not in _cache or _stale(_cache[k]))} - _failed)
        if not todo or os.environ.get("SCENEWEAVE_TRAITS_FILE"):
            return
        try:
            got = _ask([t.replace("_", " ") for t in todo])
        except Exception as e:
            _failed.update(todo)               # don't wait on a dead VLM again for these
            if not _warned:
                print(f"[traits] VLM unavailable ({e}) — using the bundled reference "
                      f"answers for common objects; other labels read as unknown")
                _warned = True
            return
        for k, rec in got.items():
            # a re-asked stale label keeps its earlier answers; the new answer
            # only adds the traits it lacked
            old = _cache.get(k)
            _cache[k] = {**rec, **old} if isinstance(old, dict) else rec
        missing = [t for t in todo if t not in got]
        if missing:
            print(f"[traits] VLM gave no answer for {missing}")
        _save()


def _offline(k: str) -> dict:
    """The bundled reference answer for label key `k` (used only without a VLM)."""
    global _reference
    if _reference is None:
        try:
            _reference = {norm(a): v for a, v in json.loads(_REFERENCE.read_text()).items()}
        except Exception:
            _reference = {}
    return _reference.get(k, {})


def traits(label: str) -> dict:
    """Every trait of `label` (asks the VLM once if the label is new)."""
    k = norm(label)
    if not k:
        return {}
    with _lock:
        _load()
        hit = _cache.get(k)
    fixed = bool(os.environ.get("SCENEWEAVE_TRAITS_FILE"))
    if (hit is None or (_stale(hit) and not fixed)) and k not in _failed:
        prefetch([k])
        with _lock:
            hit = _cache.get(k)
    if hit is None and not fixed:
        hit = _offline(k)                  # VLM unreachable: reference answers, if any
    elif _stale(hit) and not fixed:
        # an old cached answer the VLM could not complete: the reference answer
        # fills the traits it lacks (a trait in neither reads False)
        hit = {**_offline(k), **hit}
    return hit or {}


def trait(label: str, name: str) -> bool:
    """True when the VLM says `label` has trait `name` (one of TRAITS)."""
    if name not in TRAITS:
        raise KeyError(f"unknown trait {name!r}; known: {sorted(TRAITS)}")
    return bool(traits(label).get(name, False))


def label_from_filename(name: str) -> str:
    """Object label from a pipeline file name, e.g. 'inpaint_03_dining_chair.glb' -> 'dining_chair'."""
    stem = Path(str(name)).name.split(".")[0].lower()
    stem = re.sub(r"^(?:[a-z]+_)*?\d+_", "", stem)              # leading 'inpaint_03_' / 'segment_03_'
    return re.sub(r"_(?:crop|mask|canvas|rect|raw\w*|wm\w*)$", "", stem)


def any_trait(label: str, *names: str) -> bool:
    return any(trait(label, n) for n in names)


def stays_with_support(item: str, support: str | None) -> bool:
    """Whether an item resting on a piece of furniture is modelled as PART of
    that piece (meshed with it) rather than as a separate object of its own.

    One rule for both sides of the hand-off, so they cannot disagree: the
    segmentation merges such an item into its support's mask instead of
    emitting it as a decoration, and the furniture edit keeps it in the
    support's reference.  Every other item on the piece is a separate
    decoration placed by the decoration stage, so it must be cut out of the
    support's reference -- otherwise it is baked into the furniture mesh AND
    placed again on top of it.

    Soft textiles (pillows, cushions, throws) on a seat or bed stay: they are
    part of how that piece looks, and a seat meshed without them has a hole.
    """
    if not item or not support:
        return False
    return trait(item, "soft_textile") and any_trait(support, "seating", "bed")


def typical_size_m(label: str):
    """(width, depth, height) in metres for a typical `label`, or None."""
    sz = traits(label).get(_SIZE_KEY)
    return tuple(sz) if sz else None
