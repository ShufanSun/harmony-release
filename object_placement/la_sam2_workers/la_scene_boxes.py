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
_OUTDOOR_STRUCTURAL = {"sky", "road", "ground", "pavement", "sidewalk", "parking lot",
                       "asphalt", "street"}
# buildings are their own "background" level: one facade each, built at its measured
# depth and textured from the photo (main.py outdoor_backdrop stage)
_BG_RE = re.compile(r"building|facade|house|tower|apartment|storefront|shopfront|church|hotel|office block")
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
{attr_fields}
Respond with ONLY a JSON array with one entry per box:
[{{"i": 0, "keep": true, "name": "car", "level": "furniture", "kind": "vehicle", "on_floor": true,
  "against_wall": false, "square_to_room": false, "round": false, "holds_items": false,
  "has_front": true, "low": false}}, ...]"""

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
{attr_fields}
Respond with ONLY a JSON array with one entry per box:
[{{"i": 0, "keep": true, "name": "sofa", "level": "furniture", "kind": "sofa", "on_floor": true,
  "against_wall": true, "square_to_room": true, "round": false, "holds_items": false,
  "has_front": true, "low": false}}, ...]"""


# Per-object attributes asked in the same classify call (object_placement/object_attrs):
# a fixed kind plus yes/no properties, judged from the photo, so later stages need
# not guess them from the free-text name.
try:
    sys.path.insert(1, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from object_placement.object_attrs import PROMPT_FIELDS as _ATTR_FIELDS, clean as _attrs_clean
    _ATTR_FIELDS = "Also give, for each kept box:\n" + _ATTR_FIELDS
except Exception:                                   # standalone run without the repo
    _ATTR_FIELDS = ""
    def _attrs_clean(r):
        return {}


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
        if _BG_RE.search(low):
            return "background"
        return "decoration" if inv_levels.get(low) == "decoration" else "furniture"
    if low in inv_levels:
        return inv_levels[low]
    if low in [t.lower() for t in _CEIL_TYPES] or "ceiling" in low or "pendant" in low \
            or "chandelier" in low:
        return "ceiling"
    if low in [t.lower() for t in L._WALL_TYPES]:
        return "wall_mounted"
    if low in [t.lower() for t in L._FURN_TYPES]:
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
        for it in inventory:
            if isinstance(it, dict) and it.get("level") in ("wall_mounted", "ceiling"):
                it["level"] = "furniture"
            if isinstance(it, dict) and _BG_RE.search(str(it.get("name", "")).lower()):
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
    _struct = (_STRUCTURAL | _OUTDOOR_STRUCTURAL) if OUTDOOR else _STRUCTURAL
    for t in (_base + [str(it["name"]) for it in inventory]):
        tl = t.lower().strip()
        if tl and tl not in seen and tl not in _struct and len(tl) <= 30:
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
    # types: an object in the list can come back with no box and no absent, and is
    # then lost.  A single-type query is cheap and grounds far more reliably.
    if os.environ.get("SCENEWEAVE_LA_REQUERY", "1") == "1":
        def _n(x):
            return re.sub(r"[^a-z]", "", str(x).lower())
        _boxed = {_n(bb.get("label", "")) for bb in boxes}
        _answered = _boxed | {_n(a_) for a_ in absent}
        _miss = [t for t in vocab if _n(t) not in _answered]
        # An item the VLM inventory SAW but the grouped query called "absent" is a
        # detector miss, not an absence.  Re-ask it alone, with synonyms.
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
    # (no box for "rug", "carpet" or "area rug" while the inventory lists it).
    # The VLM that listed it gives its box; SAM2 refines.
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
        if frac > 0.6 and lab not in ("rug", "carpet", "bed", "sofa") \
                and not (OUTDOOR and _BG_RE.search(lab)):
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
                                listing=listing, inventory=inv_txt,
                                attr_fields=_ATTR_FIELDS),
                            _draw_numbered(img, boxes, part), 4500) or []
            got = {int(r["i"]): r for r in res if isinstance(r, dict) and "i" in r
                   and str(r["i"]).lstrip("-").isdigit()}
            for i in part:
                r = got.get(i)
                if r is None:
                    boxes[i]["verdict"] = "UNVERIFIED"; continue
                boxes[i]["verdict"] = "YES" if r.get("keep", True) else "NO"
                if r.get("name"):
                    boxes[i]["label"] = str(r["name"]).lower().strip()
                if r.get("level") in LEVELS:
                    boxes[i]["level"] = r["level"]
                _a = _attrs_clean(r)
                if _a:
                    boxes[i]["attrs"] = _a
                if OUTDOOR and boxes[i]["level"] in ("wall_mounted", "ceiling"):
                    boxes[i]["level"] = "furniture"
                if OUTDOOR and _BG_RE.search(boxes[i]["label"]):
                    boxes[i]["level"] = "background"
    for b in boxes:
        print(f"   {b['label']:22s} {b['level']:13s} {b['verdict']:10s} "
              f"{'keep' if b['verdict'] != 'NO' else 'DROP'}  labels={b['alt_labels']}")
    # ── 4-. crop re-check: an inventory object the classifier rejected on the full
    # photo (small box among dozens of numbered boxes: the speaker in a TV-cabinet
    # shelf, a deer statue, a plant) gets a second look on its own enlarged crop;
    # the VLM keeps it and tightens the box if it sees the object there.
    # SCENEWEAVE_SCENE_CROP_RECHECK=0 turns this off.
    if not args.no_verify and os.environ.get("SCENEWEAVE_SCENE_CROP_RECHECK", "1") != "0":
        _nn2 = lambda x: re.sub(r"[^a-z]", "", str(x).lower())
        _re_junk = re.compile(r"\b(no single|not an? object|group|strip|section|part of|duplicate|"
                              r"several|multiple|row of|cluster|background)\b")
        _inv_nn = {_nn2(str(it["name"]).lower().strip()) for it in inventory}
        _kept_bx = [b["box_px"] for b in boxes if b["verdict"] != "NO"]
        for b in boxes:
            if b["verdict"] != "NO":
                continue
            if not (b.get("_vlm_box") or _nn2(b["label"]) in _inv_nn
                    or any(_nn2(a) in _inv_nn for a in b.get("alt_labels", []))):
                continue
            if any(_iou(b["box_px"], k) > 0.5 for k in _kept_bx):
                continue                      # a duplicate of a box that was kept
            x1, y1, x2, y2 = b["box_px"]
            if (x2 - x1) * (y2 - y1) > 0.12 * w * h and b.get("level") == "decoration":
                continue                      # a frame-wide "decoration" box is a bad box, not a missed object
            pw, ph = max(48, int(0.4 * (x2 - x1))), max(48, int(0.4 * (y2 - y1)))
            cx1, cy1, cx2, cy2 = max(0, x1 - pw), max(0, y1 - ph), min(w, x2 + pw), min(h, y2 + ph)
            crop = img.crop((cx1, cy1, cx2, cy2))
            f = max(1.0, 448.0 / max(crop.size))
            if f > 1.0:
                crop = crop.resize((int(crop.width * f), int(crop.height * f)))
            # Ask with the inventory's own name(s), not the classifier's rename: a
            # rejected box renamed "strip across tv cabinet and plant (no single
            # object)" was rescued because its detector label was "small plant".
            if _re_junk.search(b["label"]):
                continue
            names = [a for a in b.get("alt_labels", []) if _nn2(a) in _inv_nn][:2] \
                or ([b["label"]] if _nn2(b["label"]) in _inv_nn else []) \
                or [a for a in b.get("alt_labels", [])][:1] or [b["label"]]
            res = _vlm_json(
                "This is an enlarged crop (%d x %d pixels) of a room photo. Is there a real "
                "%s visible in it (an object of its own, not a reflection, a picture of one or "
                "part of a bigger object)? Respond with ONLY a JSON array with one element: "
                "[{\"present\": true or false, \"name\": \"what it is\", "
                "\"box\": [x1, y1, x2, y2]}] with the box tight around that object in crop pixels."
                % (crop.width, crop.height, " / ".join(names)), crop, 400) or []
            r = res[0] if res and isinstance(res[0], dict) else {}
            if r.get("present") is True:
                bx = r.get("box")
                if isinstance(bx, list) and len(bx) == 4:
                    bx = [cx1 + v / f for v in (bx[0], bx[1], bx[2], bx[3])]
                    bx = [int(max(cx1, bx[0])), int(max(cy1, bx[1])), int(min(cx2, bx[2])), int(min(cy2, bx[3]))]
                    if bx[2] - bx[0] > 4 and bx[3] - bx[1] > 4:
                        b["box_px"] = bx
                b["verdict"] = "YES"; b["_crop_rescued"] = True
                _nm = str(r.get("name") or "").lower().strip()
                b["label"] = _nm if (_nm and len(_nm.split()) <= 3 and not _re_junk.search(_nm)) \
                    else names[0]                 # keep a short, real object name
                _kept_bx.append(b["box_px"])
                print(f"   crop re-check: {b['label']!r} is there → keep {b['box_px']}")
    boxes = [b for b in boxes if b["verdict"] != "NO" or b.get("_hint")]

    # ── 4a. pillows / cushions / throws on a sofa, bed or chair are part of it ──
    # (simpler to make them part of the furniture than separate objects; dropping
    # their boxes lets the seat's SAM2 mask keep those pixels)
    _SOFT = re.compile(r"\b(pillow|cushion|throw|blanket|bolster)s?\b")
    _SEAT = re.compile(r"\b(sofa|couch|loveseat|sectional|bed|armchair|chair|bench|daybed|ottoman)\b")
    def _inside(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy / max(1, (a[2] - a[0]) * (a[3] - a[1]))
    _drop = set()
    for i, b in enumerate(boxes):
        if _SOFT.search(b["label"].lower()):
            for j, c in enumerate(boxes):
                if j != i and _SEAT.search(c["label"].lower()) and _inside(b["box_px"], c["box_px"]) > 0.6:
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
            if any(t in lj for t in ("rug", "carpet", "mat", "bathtub", "bed", "sofa", "couch")):
                continue                      # things stand ON a rug / in front of a sofa
            if bi[3] > 0.9 * h:
                break                         # reaches the bottom of the frame: on the floor
            if _base_overlap(bi, boxes[j]["box_px"]) >= 0.5 and bi[3] < boxes[j]["box_px"][3] - 0.1 * (boxes[j]["box_px"][3] - boxes[j]["box_px"][1]):
                print(f"   {boxes[i]['label']:22s} sits on {boxes[j]['label']} → decoration")
                boxes[i]["level"] = "decoration"; break

    # ── 5. decoration supports (geometry) ────────────────────────────────────
    ov_min = float(os.environ.get("SCENEWEAVE_DECO_OV_MIN", "0.15"))

    def _best_support(b, furn_ids):
        best, best_ov = None, 0.0
        for j in furn_ids:
            ov = _base_overlap(b["box_px"], boxes[j]["box_px"])
            fx = boxes[j]["box_px"]; bx = b["box_px"]
            hcov = max(0, min(bx[2], fx[2]) - max(bx[0], fx[0])) / max(1, bx[2] - bx[0])
            tol = 0.25 * max(1, fx[3] - fx[1])
            if ov < ov_min and hcov >= 0.6 and (fx[1] - tol) <= bx[3] <= fx[3]:
                ov = ov_min
            if ov > best_ov:
                best, best_ov = j, ov
        return best if best_ov >= ov_min else None

    # A decoration with no furniture box under it usually stands on furniture the
    # detector missed (the second desk under the chalkboard: its globe, jug and
    # bottles were dropped or turned into floor furniture). Ask the VLM, on the
    # numbered photo, what each one rests on and where that furniture is, and add
    # the furniture it names with its own box. SCENEWEAVE_SCENE_SUPPORT_ASK=0 off.
    _fids0 = [i for i, b in enumerate(boxes) if b["level"] == "furniture"]
    _orph = [i for i, b in enumerate(boxes) if b["level"] == "decoration"
             and _best_support(b, _fids0) is None
             and not any(_iou(b["box_px"], boxes[j]["box_px"]) > 0.85 for j in _fids0)]
    if _orph and not args.no_verify and os.environ.get("SCENEWEAVE_SCENE_SUPPORT_ASK", "1") != "0":
        listing = "\n".join(f"  {i}: {boxes[i]['label']}" for i in _orph)
        known = ", ".join(sorted({boxes[j]['label'] for j in _fids0})) or "none"
        res = _vlm_json(
            "This photo is %d x %d pixels and has numbered boxes on small objects:\n%s\n"
            "Furniture already found: %s.\nFor each numbered object say what it rests on. If "
            "that is furniture (a table, desk, counter, shelf, cabinet...) give the furniture's "
            "name and a bounding box, in photo pixels, around the WHOLE piece of furniture. "
            "Use \"floor\" if it stands on the floor. Respond with ONLY a JSON array: "
            "[{\"i\": 3, \"rests_on\": \"wooden desk\", \"box\": [x1, y1, x2, y2]}]."
            % (w, h, listing, known), _draw_numbered(img, boxes, _orph), 1500) or []
        added = []
        for r in res:
            if not isinstance(r, dict):
                continue
            on = str(r.get("rests_on", "")).lower().strip(); bx = r.get("box")
            if not on or on == "floor" or not (isinstance(bx, list) and len(bx) == 4):
                continue
            bx = [int(max(0, bx[0])), int(max(0, bx[1])), int(min(w, bx[2])), int(min(h, bx[3]))]
            if bx[2] - bx[0] < 8 or bx[3] - bx[1] < 8:
                continue
            if any(_iou(bx, c["box_px"]) > 0.5 for c in boxes if c.get("level") != "_drop"):
                continue                      # already a box (furniture, or a wall shelf it sits on)
            if len(on.split()) > 3:
                on = " ".join(on.split()[-2:])   # 'the long rustic wooden desk' -> 'wooden desk'
            boxes.append({"label": on, "box_px": bx, "level": "furniture", "verdict": "YES",
                          "alt_labels": [on], "_vlm_box": True, "_support_ask": True})
            added.append(len(boxes) - 1)
            print(f"   support ask: {boxes[r['i']]['label'] if str(r.get('i','')).isdigit() and int(r['i']) < len(boxes) else '?'!s} "
                  f"rests on undetected {on!r} → furniture box {bx}")

    furn_ids = [i for i, b in enumerate(boxes) if b["level"] == "furniture"]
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
    # (a fixed cap silently dropped small visible items).  SCENEWEAVE_DECO_MAX=N > 0
    # still bounds meshing cost when wanted.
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
        # "rug"/"carpet" (flat carpet path); "area rug" was meshed as a thin slab and
        # hung on the back wall as a wall object
        if lvl == "furniture" and re.search(r"\b(rug|carpet|floor mat|doormat)\b", b["label"].lower()):
            typ = "rug"
        out_boxes.append({"index": remap[old], "label": b["label"], "type": typ,
                          "level": lvl, "box_px": [int(v) for v in b["box_px"]],
                          "verdict": b["verdict"], "alt_labels": b["alt_labels"],
                          "support": remap.get(b["support"]) if b["support"] is not None
                          else None, **({"attrs": b["attrs"]} if b.get("attrs") else {})})
    counts = {l: sum(1 for b in out_boxes if b["level"] == l) for l in LEVELS}
    out = {"image": os.path.abspath(args.image), "image_size": [w, h],
           "inventory": inventory, "absent": sorted(set(absent)), "boxes": out_boxes}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"[scene-boxes] wrote {len(out_boxes)} boxes {counts} → {args.out}")


if __name__ == "__main__":
    main()
