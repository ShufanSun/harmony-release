"""Per-object attributes judged by the VLM from the photo.

The segmentation classifier gives every kept box a fixed-vocabulary `kind` and a
few yes/no properties (see `PROMPT_FIELDS`), stored as `attrs` on the box, the
segment_results.json entry and the placement dict.  Downstream code asks these
helpers instead of matching the free-text type name against a hand-written word
list, so an object is not dropped from a rule because the VLM called it
"freestanding_bathtub" or "wooden_dining_chair" instead of a listed word.

Each helper takes the fallback word list the call site used before: it is used
only when the object carries no VLM attribute (an older run, a VLM call that
failed, an object added later without one).
"""
from __future__ import annotations

KINDS = ("chair", "sofa", "bed", "table", "desk", "counter", "storage", "shelf",
         "appliance", "bath_fixture", "lamp", "plant", "rug", "screen", "small_item",
         "vehicle", "wall_item", "other")

FLAGS = ("on_floor", "against_wall", "square_to_room", "round", "holds_items",
         "has_front", "low")

# Text appended to the classifier prompt (the JSON keys must match KINDS / FLAGS).
PROMPT_FIELDS = """  kind:  one of chair, sofa, bed, table, desk, counter, storage, shelf, appliance,
         bath_fixture, lamp, plant, rug, screen, small_item, vehicle, wall_item, other
         (chair = any single seat incl. armchair/stool/bench; storage = cabinet,
         dresser, wardrobe, nightstand, sideboard; shelf = open shelving/bookcase;
         bath_fixture = bathtub, toilet, sink, vanity, shower; screen = TV/monitor)
  on_floor:       true if it stands on the floor/ground itself
  against_wall:   true if its back or side touches a wall in the photo
  square_to_room: true if its edges (or seat/front) run parallel to the walls,
                  false if it is turned at an angle to them
  round:          true if its footprint is round/oval (no long axis)
  holds_items:    true if things can rest on its top (table, desk, counter, cabinet)
  has_front:      true if it has a clear front side (seat, doors, screen, headboard)
  low:            true if its top is below knee height (coffee table, ottoman, rug)
Judge every field from the photo, not from the name."""


def attrs(obj) -> dict:
    a = obj.get("attrs") if isinstance(obj, dict) else None
    return a if isinstance(a, dict) else {}


def clean(raw) -> dict:
    """Validate a VLM reply's attribute fields into an attrs dict (unknown values dropped)."""
    out = {}
    if not isinstance(raw, dict):
        return out
    k = str(raw.get("kind") or "").strip().lower().replace(" ", "_")
    if k in KINDS:
        out["kind"] = k
    for f in FLAGS:
        v = raw.get(f)
        if isinstance(v, str):
            v = {"true": True, "yes": True, "false": False, "no": False}.get(v.strip().lower())
        if isinstance(v, bool):
            out[f] = v
    return out


def _type(obj) -> str:
    if isinstance(obj, str):
        return obj.lower()
    return str(obj.get("type") or obj.get("phrase") or obj.get("label") or "").lower()


def kind_in(obj, kinds, fallback_words=(), skip_words=()) -> bool:
    """True if the object's VLM kind is one of `kinds`; without a kind, the old
    substring test on the type name (`fallback_words`, minus `skip_words`)."""
    k = attrs(obj).get("kind") if not isinstance(obj, str) else None
    if k:
        return k in kinds
    t = _type(obj)
    return any(w in t for w in fallback_words) and not any(w in t for w in skip_words)


def flag(obj, name, fallback=None):
    """The VLM's yes/no for `name`, else `fallback` (a bool, or a callable on the object)."""
    v = attrs(obj).get(name) if not isinstance(obj, str) else None
    if isinstance(v, bool):
        return v
    return fallback(obj) if callable(fallback) else fallback
