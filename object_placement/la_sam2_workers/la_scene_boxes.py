#!/usr/bin/env python
"""
la_scene_boxes.py — unified scene segmentation, stage 1 (run in `eagle-embodied`).

The per-domain path (la_emit_boxes.py --domain wall|furniture|decoration, plus
Grounded-SAM for the ceiling) detects each hierarchy level in a separate pass
with its own vocabulary.  That costs one detector pass and one discovery call
per level plus one VLM verify call per box, and an object can land in the wrong
level, or in two: a TV is asked for as wall-mounted AND found on the cabinet, a
floor plant is re-found as a decoration, a framed photo on a side table is
grounded as a "painting".

This script detects EVERYTHING in one scene pass and only then assigns each
object to a level:

  1. inventory   one VLM call lists every visible object with its level
                 (wall_mounted | ceiling | furniture | decoration) and support
  2. detect      LocateAnything over the union vocabulary (base lists of every
                 level + the inventory), plus the furniture tile pass
  3. dedup       across ALL levels at once (same physical object under several
                 names → one box, every name kept as an alt label)
  4. classify    VLM calls over numbered boxes (≤ 20 per image) decide keep/drop,
                 name and level per box — replaces the per-box verify calls
  5. supports    each decoration is tied to the furniture box its base rests on
                 (geometry, same rules as la_emit_boxes); a "decoration" with no
                 support, or that duplicates a furniture box, is reassigned/dropped

Writes scene_boxes.json:
  {"image", "image_size", "inventory", "absent",
   "boxes": [{"index", "label", "type", "level", "box_px", "verdict",
              "support"}]}           # support = index of the furniture box (decoration)
which sam2_scene.py turns into the four per-level segment_results.json contracts.

    python la_scene_boxes.py --image IMG --out scene_boxes.json [--no-verify]
"""
import argparse
import base64
import io
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import la_pipeline_segment as L                       # noqa: E402
# la_pipeline_segment puts Eagle's Embodied/ first on sys.path, and that folder
# carries an older la_emit_boxes.py — load THIS folder's copy by path.
import importlib.util as _ilu                          # noqa: E402
_spec = _ilu.spec_from_file_location(
    "_hr_la_emit_boxes", os.path.join(os.path.dirname(os.path.abspath(__file__)), "la_emit_boxes.py"))
_E = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_E)
_tile_pass, _dedup_groups, _base_overlap, _iou = _E._tile_pass, _E._dedup_groups, _E._base_overlap, _E._iou
from object_placement.object_traits import any_trait, prefetch, stays_with_support, trait  # noqa: E402  (repo root put on sys.path by la_pipeline_segment)

LEVELS = ("wall_mounted", "ceiling", "furniture", "decoration")

_CEIL_TYPES = ["pendant light", "ceiling lamp", "chandelier", "ceiling fan"]
_DECOR_TYPES = ["monitor", "laptop", "table lamp", "books", "pillow", "vase",
                "plant", "tray", "bowl", "cup", "candle", "picture frame",
                "basket", "bottle", "box", "sculpture"]
_STRUCTURAL = {"wall", "walls", "ceiling", "floor", "room"}

# Outdoor mode (set by segmentation_la_sam2.run_scene from scene_mode): no
# walls or ceiling — everything stands on the ground ("furniture") or rests on
# something that does ("decoration").
OUTDOOR = os.environ.get("SCENEWEAVE_SCENE_OUTDOOR") == "1"
_OUTDOOR_TYPES = ["car", "truck", "van", "bus", "motorcycle", "bicycle", "tree",
                  "bush", "street lamp", "lamp post", "kiosk", "booth", "bench",
                  "sign", "bollard", "trash bin", "planter", "fence", "barrier",
                  "traffic cone", "fountain", "statue", "umbrella", "table", "chair",
                  "building"]


def _is_surroundings(label) -> bool:
    """Outdoor: the sky or a ground surface (road, pavement, lawn ...) is the
    scene's surroundings, not an object to detect -- decided by the label's
    `scene_surface` trait, so any name for the ground works.  Indoor scenes keep
    their own fixed room-structure words (_STRUCTURAL) and never ask this."""
    return OUTDOOR and trait(str(label).lower().strip(), "scene_surface")


def _is_building(label) -> bool:
    """Outdoor: buildings are their own "background" level -- one facade each,
    built at its measured depth and textured from the photo (main.py
    outdoor_backdrop stage).  Decided by the label's `building` trait, so a
    "bakery", "garage" or "town hall" is a building too.  Never true indoors."""
    return OUTDOOR and trait(str(label).lower().strip(), "building")


if OUTDOOR:
    LEVELS = LEVELS + ("background",)

# canonical ceiling type keys used by the ceiling stages
_CEIL_CANON = [("chandelier", "chandelier"), ("fan", "ceiling_fan"),
               ("track", "track_light"), ("spot", "track_light"),
               ("pendant", "pendant_light"), ("hanging", "pendant_light")]


def _ceil_type(label):
    low = label.lower()
    for key, canon in _CEIL_CANON:
        if key in low:
            return canon
    return "ceiling_lamp"


_INVENTORY = """You are parsing an indoor photo into a scene hierarchy for 3D reconstruction.
List EVERY distinct physical object you can see (each instance separately), and
assign each to exactly one level:
  "wall_mounted": attached to a wall: window, door, curtain, painting, mirror,
                  wall clock, wall lamp/sconce, wall shelf, wall-mounted TV, radiator, AC unit
  "ceiling":      hanging from or mounted on the ceiling: pendant light, chandelier,
                  ceiling lamp, ceiling fan, track light
  "furniture":    standing on the FLOOR: sofa, chair, table, cabinet, bed, bookcase,
                  floor lamp, floor plant, rug, TV stand ...
  "decoration":   small items resting ON a piece of furniture: TV standing on a cabinet,
                  table lamp, vase, books, pillows, photo frames, bowls, plants in small pots ...
Rules: a TV standing on furniture is a decoration of that furniture; one mounted on
the wall is wall_mounted. A potted plant on the floor is furniture; on a table it
is a decoration. Do not list walls, floor, ceiling or architecture.
Use short noun phrases (1-3 words). For a decoration, "on" names the furniture it rests on.
Respond with ONLY a JSON array, e.g.
[{"name": "sofa", "level": "furniture"},
 {"name": "table lamp", "level": "decoration", "on": "side table"}]"""

_INVENTORY_OUT = """You are parsing an OUTDOOR photo into a scene hierarchy for 3D reconstruction.
List EVERY distinct physical object you can see (each instance separately: every car,
every tree), and assign each to exactly one level:
  "furniture":  stands on the GROUND: car, van, truck, bicycle, tree, bush, street lamp,
                kiosk / booth, bench, sign on a pole, bollard, trash bin, planter, fence ...
  "decoration": small items resting ON one of those objects (a pot on a bench, a box
                on a car roof), with "on" naming that object.
  "background": each distinct BUILDING (one entry per building / facade block).
Do not list the sky or the road / parking surface.
Use short noun phrases (1-3 words).
Respond with ONLY a JSON array, e.g.
[{"name": "white sedan", "level": "furniture"}, {"name": "tree", "level": "furniture"}]"""

_CLASSIFY_OUT = """This OUTDOOR photo has numbered boxes drawn on it. Each box is a candidate
object proposed by a detector, with the detector's label(s):
{listing}

Objects already listed for this scene (for context): {inventory}

For EACH numbered box decide:
  keep:  true only if the box tightly frames ONE real physical object that is
         clearly visible, or ONE whole building (false for: a single window or part
         of a building, sky, road surface, a group of several objects, a part of an
         object, or a duplicate of another numbered box)
  name:  the best short name for that object (may differ from the label)
  level: "furniture" (stands on the ground), "decoration" (rests on another object)
         or "background" (a whole building)
Respond with ONLY a JSON array with one entry per box:
[{{"i": 0, "keep": true, "name": "car", "level": "furniture"}}, ...]"""

_CLASSIFY = """This indoor photo has numbered boxes drawn on it. Each box is a candidate
object proposed by a detector, with the detector's label(s):
{listing}

Objects already listed for this scene (for context): {inventory}

For EACH numbered box decide:
  keep:  true only if the box tightly frames ONE real physical object that is
         clearly visible (false for: empty wall/floor, a group of several objects,
         a part of an object, or a duplicate of another numbered box)
  name:  the best short name for that object (may differ from the label)
  level: "wall_mounted" (attached to a wall), "ceiling" (hangs from/mounted on the
         ceiling), "furniture" (stands on the floor) or "decoration" (rests on a
         piece of furniture)
Respond with ONLY a JSON array with one entry per box:
[{{"i": 0, "keep": true, "name": "sofa", "level": "furniture"}}, ...]"""


def _b64(img):
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _vlm_json(text, img, max_tokens=1500, timeout=180):
    """One VLM call returning parsed JSON (list/dict) or None."""
    try:
        from object_placement.vlm_backend import vlm_post
    except Exception as e:
        print(f"[scene-boxes] no VLM backend ({type(e).__name__})")
        return None
    payload = {"model": "qwen3", "max_tokens": max_tokens,
               "messages": [{"role": "user", "content": [
                   {"type": "text", "text": text},
                   {"type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{_b64(img)}"}}]}]}
    try:
        r = vlm_post(payload, timeout=timeout)
        r.raise_for_status()
        raw = L._strip_thinking(r.json()["choices"][0]["message"]["content"])
        m = re.search(r"\[[\s\S]*\]", raw)
        return json.loads(m.group()) if m else None
    except Exception as e:
        print(f"[scene-boxes] VLM call failed: {type(e).__name__}: {e}")
        return None


def _level_of(label, inv_levels):
    """Prior level of a detector label: inventory first, then the base lists."""
    low = label.lower().strip()
    if OUTDOOR:
        if _is_building(low):
            return "background"
        return "decoration" if inv_levels.get(low) == "decoration" else "furniture"
    if low in inv_levels:
        return inv_levels[low]
    if trait(low, "ceiling_mounted"):
        return "ceiling"
    if any_trait(low, "wall_mounted", "wall_opening", "flat_on_wall", "window_covering"):
        return "wall_mounted"
    if any_trait(low, "floor_furniture", "floor_covering"):
        return "furniture"
    return "decoration"


def _draw_numbered(img, boxes, idxs):
    vis = img.convert("RGB").copy(); d = ImageDraw.Draw(vis)
    lw = max(3, int(0.004 * max(vis.size)))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(16, int(0.022 * max(vis.size))))
    except Exception:
        font = ImageFont.load_default()
    cols = [(255, 40, 40), (40, 140, 255), (40, 200, 80), (255, 170, 0),
            (190, 80, 255), (0, 200, 200), (255, 80, 170), (150, 150, 40)]
    for k, i in enumerate(idxs):
        x1, y1, x2, y2 = boxes[i]["box_px"]; c = cols[k % len(cols)]
        d.rectangle([x1, y1, x2, y2], outline=c, width=lw)
        t = str(i); tb = d.textbbox((x1 + lw, y1 + lw), t, font=font)
        d.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2], fill=c)
        d.text((x1 + lw, y1 + lw), t, fill=(0, 0, 0), font=font)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="nvidia/LocateAnything-3B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-side", type=int, default=int(os.environ.get("SCENEWEAVE_LA_MAX_SIDE", "1536")))
    ap.add_argument("--chunk", type=int, default=20, help="boxes per classify call")
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB"); w, h = img.size
    det_img = img
    if args.max_side and max(w, h) > args.max_side:
        s = args.max_side / max(w, h)
        det_img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)

    # ── 1. inventory ─────────────────────────────────────────────────────────
    inventory = [] if args.no_verify else (_vlm_json(_INVENTORY_OUT if OUTDOOR else _INVENTORY,
                                                     img, 2000) or [])
    if OUTDOOR:
        print("[scene-boxes] OUTDOOR scene: ground objects only (no wall / ceiling levels)")
        # one VLM call for the traits of every name used below (building / surroundings)
        prefetch(list(_OUTDOOR_TYPES) + [str(it.get("name", "")) for it in inventory
                                         if isinstance(it, dict)])
        for it in inventory:
            if isinstance(it, dict) and it.get("level") in ("wall_mounted", "ceiling"):
                it["level"] = "furniture"
            if isinstance(it, dict) and _is_building(it.get("name", "")):
                it["level"] = "background"
    inventory = [it for it in inventory if isinstance(it, dict) and it.get("name")
                 and it.get("level") in LEVELS]
    inv_levels = {}
    for it in inventory:
        inv_levels.setdefault(str(it["name"]).lower().strip(), it["level"])
    print(f"[scene-boxes] inventory: {len(inventory)} objects "
          f"{[(it['name'], it['level']) for it in inventory]}")

    # ── 2. detect over the union vocabulary ──────────────────────────────────
    vocab, seen = [], set()
    _base = (_OUTDOOR_TYPES if OUTDOOR else
             list(L._WALL_TYPES) + list(L._FURN_TYPES) + _CEIL_TYPES + _DECOR_TYPES)
    for t in (_base + [str(it["name"]) for it in inventory]):
        tl = t.lower().strip()
        if tl and tl not in seen and tl not in _STRUCTURAL and not _is_surroundings(tl) \
                and len(tl) <= 30:
            seen.add(tl); vocab.append(tl)
    worker = L.LocateAnythingWorker(args.model, device=args.device)
    boxes, absent = [], []
    # LA takes a list of short phrases; very long lists degrade grounding, so
    # query in groups (still one scene pass: every group sees the whole image).
    _G = int(os.environ.get("SCENEWEAVE_SCENE_VOCAB_GROUP", "16"))
    for g0 in range(0, len(vocab), _G):
        grp = vocab[g0:g0 + _G]
        ans = worker.detect(det_img, grp, generation_mode="hybrid",
                            temperature=args.temperature, verbose=False)["answer"]
        b, a = L._parse_labeled_boxes(ans, w, h)
        boxes += b; absent += a
        print(f"[scene-boxes] detect group {g0 // _G}: {len(b)} boxes  ({grp})")
    # Re-ask, one at a time, every type the detector skipped silently (neither a box
    # nor an explicit "absent").  With a long list LocateAnything answers only some
    # types: a rug ("carpet"/"rug" were in the list) could come back
    # with no box and no absent, and the rug was lost; the desk lost its bookcase the
    # same way.  A single-type query is cheap and grounds far more reliably.
    if os.environ.get("SCENEWEAVE_LA_REQUERY", "1") == "1":
        def _n(x):
            return re.sub(r"[^a-z]", "", str(x).lower())
        _boxed = {_n(bb.get("label", "")) for bb in boxes}
        _answered = _boxed | {_n(a_) for a_ in absent}
        _miss = [t for t in vocab if _n(t) not in _answered]
        # An item the VLM inventory SAW but the grouped query called "absent" is a
        # detector miss, not an absence: e.g. a rug that was listed
        # by the inventory and came back absent.  Re-ask it alone, with synonyms.
        _SYNS = {"rug": ["carpet", "area rug"], "carpet": ["rug"], "curtain": ["drape"],
                 "tv": ["television"], "plant": ["potted plant"]}
        for it in inventory:
            nm = str(it.get("name", "")).lower().strip()
            if nm and _n(nm) not in _boxed:
                for t in [nm] + _SYNS.get(nm, []):
                    if t not in _miss:
                        _miss.append(t)
        _got = 0
        for t in _miss:
            ans = worker.detect(det_img, [t], generation_mode="hybrid",
                                temperature=args.temperature, verbose=False)["answer"]
            b, a = L._parse_labeled_boxes(ans, w, h)
            for bb in b:
                bb["label"] = t
            boxes += b; _got += len(b)
            if b:
                _boxed.add(_n(t))
                absent[:] = [x for x in absent if _n(x) != _n(t)]
            else:
                absent += a
            if b:
                print(f"[scene-boxes] re-ask {t!r}: {len(b)} box(es)")
        print(f"[scene-boxes] re-asked {len(_miss)} silently skipped types → {_got} more boxes")
    # ── 2b. inventory items the detector never boxed: let the VLM draw the box ──
    # LocateAnything sometimes cannot ground a large floor-covering object at all
    # (e.g. a rug: no box for "rug", "carpet" or "area rug" while
    # the inventory lists it).  The VLM that listed it gives its box; SAM2 refines.
    if not args.no_verify and os.environ.get("SCENEWEAVE_INV_VLM_BOX", "1") == "1":
        def _nn(x):
            return re.sub(r"[^a-z]", "", str(x).lower())
        _have = {_nn(bb.get("label", "")) for bb in boxes}
        _cnt = {}
        for it in inventory:
            _cnt[_nn(it["name"])] = _cnt.get(_nn(it["name"]), 0) + 1
        _want = []
        for it in inventory:
            nm = str(it["name"]).lower().strip()
            if _nn(nm) not in _have and nm not in [x for x, _ in _want] and nm not in _STRUCTURAL:
                _want.append((nm, it["level"]))
        if _want:
            res = _vlm_json(
                "This room photo is %d x %d pixels. Give a tight bounding box, in pixels, for "
                "each of these objects that is really visible in the photo: %s.\n"
                "Respond with ONLY a JSON array: [{\"name\": \"...\", \"box\": [x1, y1, x2, y2]}]; "
                "leave out an object you cannot see." % (w, h, ", ".join(n for n, _ in _want)),
                img, 1200) or []
            _lv = dict(_want)
            for r in res:
                if not isinstance(r, dict):
                    continue
                nm = str(r.get("name", "")).lower().strip(); bx = r.get("box")
                if nm in _lv and isinstance(bx, list) and len(bx) == 4:
                    x1, y1, x2, y2 = [int(max(0, v)) for v in bx]
                    x2, y2 = min(x2, w), min(y2, h)
                    if x2 - x1 > 4 and y2 - y1 > 4:
                        boxes.append({"label": nm, "box_px": [x1, y1, x2, y2], "_vlm_box": True})   # the classifier may still drop it
                        print(f"[scene-boxes] VLM box for undetected {nm!r} ({_lv[nm]}): {[x1, y1, x2, y2]}")
    # ── 2c. objects the end-of-run check found missing (closed loop) ────────────
    # SCENEWEAVE_MISSING_HINTS names a missing_report.json from the previous pass:
    # each item is re-asked alone (with synonyms); if the detector still finds
    # nothing, the checker's own box is used.  Hinted boxes survive the classifier.
    _hp = os.environ.get("SCENEWEAVE_MISSING_HINTS", "")
    if _hp and os.path.exists(_hp):
        _DOM = {"wall": "wall_mounted", "wall_mounted": "wall_mounted", "furniture": "furniture", "decoration": "decoration",
                "decorations": "decoration", "ceiling": "ceiling"}
        _SY = {"rug": ["carpet", "area rug"], "carpet": ["rug"], "curtain": ["drape"],
               "tv": ["television"], "wall lamp": ["pendant light", "lamp"]}
        for m in (json.load(open(_hp)).get("missing") or []):
            t = str(m.get("type", "")).lower().strip()
            if not t:
                continue
            lvl = _DOM.get(str(m.get("domain", "")).lower())
            desc = str(m.get("description", "")).lower()
            if "ceiling" in desc and ("pendant" in desc or "hanging" in desc):
                t, lvl = "pendant light", "ceiling"
            if lvl in LEVELS:
                inv_levels[t] = lvl
            got = []
            for q in [t] + _SY.get(t, []):
                ans = worker.detect(det_img, [q], generation_mode="hybrid",
                                    temperature=args.temperature, verbose=False)["answer"]
                got, _a = L._parse_labeled_boxes(ans, w, h)
                if got:
                    break
            hb = m.get("box_px")
            if hb and len(hb) == 4:
                # prefer the detector box that overlaps the checker's box; else the checker's
                def _iou_h(a, b):
                    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - ix*iy
                    return ix * iy / max(u, 1)
                got = sorted(got, key=lambda bb: -_iou_h(bb["box_px"], hb))[:1]
                if not got or _iou_h(got[0]["box_px"], hb) < 0.1:
                    got = [{"label": t, "box_px": [int(v) for v in hb]}]
            for bb in got:
                bb["label"] = t; bb["_hint"] = True
            boxes += got
            print(f"[scene-boxes] missing-hint {t!r} ({lvl}): {len(got)} box(es) {[bb['box_px'] for bb in got]}")
    prefetch(list(vocab) + [b["label"] for b in boxes])    # one VLM call for every label's traits
    furn_vocab = [t for t in vocab if _level_of(t, inv_levels) == "furniture"]
    if os.environ.get("SCENEWEAVE_LA_TILES", "1") == "1" and furn_vocab:
        # tile pass works on furniture boxes only; keep the other levels aside
        others = [b for b in boxes if _level_of(b["label"], inv_levels) != "furniture"]
        furn = [b for b in boxes if _level_of(b["label"], inv_levels) == "furniture"]
        boxes = others + _tile_pass(worker, img, furn_vocab, furn, args.temperature)

    # malformed / structural / frame-swallowing boxes
    kept = []
    for b in boxes:
        lab = (b.get("label") or "").lower().strip()
        x1, y1, x2, y2 = b["box_px"]
        frac = (x2 - x1) * (y2 - y1) / float(max(w * h, 1))
        if not lab or "<" in lab or not re.search(r"[a-z]{3}", lab) or lab in _STRUCTURAL:
            continue
        if frac > 0.6 and not any_trait(lab, "floor_covering", "bed", "multi_seat") \
                and not _is_building(lab):
            print(f"   drop oversize {lab!r} ({frac:.0%} of frame)"); continue
        kept.append(b)
    boxes = kept

    # ── 3. dedup across all levels ───────────────────────────────────────────
    n0 = len(boxes)
    boxes = _dedup_groups(boxes, iou_thr=0.7)
    print(f"[scene-boxes] {n0} raw boxes → {len(boxes)} after cross-level dedup")

    # ── 4. classify ──────────────────────────────────────────────────────────
    for b in boxes:
        b["level"] = _level_of(b["label"], inv_levels)
        b["verdict"] = "SKIP"
    if not args.no_verify and boxes:
        inv_txt = ", ".join(f"{it['name']} ({it['level']})" for it in inventory) or "—"
        idx = list(range(len(boxes)))
        for c0 in range(0, len(idx), args.chunk):
            part = idx[c0:c0 + args.chunk]
            listing = "\n".join(f"  {i}: {' / '.join(boxes[i]['alt_labels'])}" for i in part)
            res = _vlm_json((_CLASSIFY_OUT if OUTDOOR else _CLASSIFY).format(
                                listing=listing, inventory=inv_txt),
                            _draw_numbered(img, boxes, part), 2500) or []
            got = {int(r["i"]): r for r in res if isinstance(r, dict) and "i" in r
                   and str(r["i"]).lstrip("-").isdigit()}
            if OUTDOOR:   # one trait call for the classifier's new names (building test below)
                prefetch([str(r["name"]).lower().strip() for r in got.values() if r.get("name")])
            for i in part:
                r = got.get(i)
                if r is None:
                    boxes[i]["verdict"] = "UNVERIFIED"; continue
                boxes[i]["verdict"] = "YES" if r.get("keep", True) else "NO"
                if r.get("name"):
                    boxes[i]["label"] = str(r["name"]).lower().strip()
                if r.get("level") in LEVELS:
                    boxes[i]["level"] = r["level"]
                if OUTDOOR and boxes[i]["level"] in ("wall_mounted", "ceiling"):
                    boxes[i]["level"] = "furniture"
                if _is_building(boxes[i]["label"]):
                    boxes[i]["level"] = "background"
    for b in boxes:
        print(f"   {b['label']:22s} {b['level']:13s} {b['verdict']:10s} "
              f"{'keep' if b['verdict'] != 'NO' else 'DROP'}  labels={b['alt_labels']}")
    boxes = [b for b in boxes if b["verdict"] != "NO" or b.get("_hint")]

    # ── 4a. pillows / cushions / throws on a sofa, bed or chair are part of it ──
    # (easier to make them part of the furniture than separate objects;
    # dropping their boxes lets the seat's SAM2 mask keep those pixels)
    def _inside(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy / max(1, (a[2] - a[0]) * (a[3] - a[1]))
    _drop = set()
    for i, b in enumerate(boxes):
        # same rule as sam2_scene._merge_into_seat and the furniture edit's
        # reference masking (object_traits.stays_with_support)
        if trait(b["label"], "soft_textile"):
            for j, c in enumerate(boxes):
                if j != i and stays_with_support(b["label"], c["label"]) and _inside(b["box_px"], c["box_px"]) > 0.6:
                    _drop.add(i); print(f"   {b['label']!r} is part of {c['label']!r} — merged"); break
    boxes = [b for i, b in enumerate(boxes) if i not in _drop]

    # ── 4b. small objects standing on a furniture top are decorations ────────
    # (the classifier sometimes calls every bottle on a desk "furniture")
    def _area(bb): return max(1, bb[2] - bb[0]) * max(1, bb[3] - bb[1])
    furn_ids = [i for i, b in enumerate(boxes) if b["level"] == "furniture"]
    big_ratio = float(os.environ.get("SCENEWEAVE_SCENE_DEMOTE_RATIO", "6"))
    for i in furn_ids:
        bi = boxes[i]["box_px"]
        for j in furn_ids:
            lj = boxes[j]["label"]
            if j == i or _area(boxes[j]["box_px"]) < big_ratio * _area(bi):
                continue
            if any_trait(lj, "floor_covering", "bed", "multi_seat", "open_vessel"):
                # things stand ON a rug, in front of a sofa or bed, or in/beside a
                # tub-like fixture: their boxes overlap its box without resting on top
                continue
            if bi[3] > 0.9 * h:
                break                         # reaches the bottom of the frame: on the floor
            if _base_overlap(bi, boxes[j]["box_px"]) >= 0.5 and bi[3] < boxes[j]["box_px"][3] - 0.1 * (boxes[j]["box_px"][3] - boxes[j]["box_px"][1]):
                print(f"   {boxes[i]['label']:22s} sits on {boxes[j]['label']} → decoration")
                boxes[i]["level"] = "decoration"; break

    # ── 5. decoration supports (geometry) ────────────────────────────────────
    furn_ids = [i for i, b in enumerate(boxes) if b["level"] == "furniture"]
    ov_min = float(os.environ.get("SCENEWEAVE_DECO_OV_MIN", "0.15"))
    for b in boxes:
        b["support"] = None
        if b["level"] != "decoration":
            continue
        best, best_ov = None, 0.0
        for j in furn_ids:
            ov = _base_overlap(b["box_px"], boxes[j]["box_px"])
            fx = boxes[j]["box_px"]; bx = b["box_px"]
            hcov = max(0, min(bx[2], fx[2]) - max(bx[0], fx[0])) / max(1, bx[2] - bx[0])
            tol = 0.25 * max(1, fx[3] - fx[1])
            if ov < ov_min and hcov >= 0.6 and (fx[1] - tol) <= bx[3] <= fx[3]:
                ov = ov_min                    # back-of-surface rescue
            if ov > best_ov:
                best, best_ov = j, ov
        dup = next((j for j in furn_ids if _iou(b["box_px"], boxes[j]["box_px"]) > 0.85), None)
        if dup is not None:
            print(f"   {b['label']:22s} duplicates furniture {boxes[dup]['label']} → DROP")
            b["level"] = "_drop"
        elif best is None or best_ov < ov_min:
            # nothing under it: a stand-alone object on the floor is furniture
            touches_floor = b["box_px"][3] > 0.55 * h
            print(f"   {b['label']:22s} decoration without support → "
                  f"{'furniture' if touches_floor else 'DROP'}")
            b["level"] = "furniture" if touches_floor else "_drop"
        else:
            b["support"] = best
    # No decoration budget by default: every visible object the scene holds is kept
    # (a 12-item cap dropped both drink cans and three plants from one living
    # room).  SCENEWEAVE_DECO_MAX=N > 0 still bounds meshing cost when wanted.
    _MAX = int(os.environ.get("SCENEWEAVE_DECO_MAX", "0")) or 10 ** 9
    decos = sorted([i for i, b in enumerate(boxes) if b["level"] == "decoration"],
                   key=lambda i: -(boxes[i]["box_px"][2] - boxes[i]["box_px"][0])
                   * (boxes[i]["box_px"][3] - boxes[i]["box_px"][1]))
    for i in decos[_MAX:]:
        print(f"   budget: drop decoration {boxes[i]['label']}"); boxes[i]["level"] = "_drop"

    # re-index (supports point into the final list)
    order = [i for i, b in enumerate(boxes) if b["level"] in LEVELS]
    remap = {old: new for new, old in enumerate(order)}
    out_boxes = []
    for old in order:
        b = boxes[old]
        lvl = b["level"]
        typ = _ceil_type(b["label"]) if lvl == "ceiling" else L._canon_type(b["label"])
        # floor coverings: the furniture stage recognises only the exact types
        # "rug"/"carpet" (flat carpet path); any other name was meshed as a thin
        # slab and hung on the back wall as a wall object
        if lvl == "furniture" and trait(b["label"], "floor_covering"):
            typ = "rug"
        out_boxes.append({"index": remap[old], "label": b["label"], "type": typ,
                          "level": lvl, "box_px": [int(v) for v in b["box_px"]],
                          "verdict": b["verdict"], "alt_labels": b["alt_labels"],
                          "support": remap.get(b["support"]) if b["support"] is not None
                          else None})
    counts = {l: sum(1 for b in out_boxes if b["level"] == l) for l in LEVELS}
    out = {"image": os.path.abspath(args.image), "image_size": [w, h],
           "inventory": inventory, "absent": sorted(set(absent)), "boxes": out_boxes}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"[scene-boxes] wrote {len(out_boxes)} boxes {counts} → {args.out}")


if __name__ == "__main__":
    main()
