#!/usr/bin/env python
"""
la_emit_boxes.py — Stage 1 of LocateAnything→SAM2.

Runs LocateAnything detection (+ optional gpt-5.5 wall/furniture verify) and
writes the kept boxes to a JSON for SAM2 to mask in the `lang-sam` env.
Run in `eagle-embodied`.

    python la_emit_boxes.py --domain wall|furniture --image IMG --out BOXES.json

Model: NVIDIA LocateAnything-3B (https://huggingface.co/nvidia/LocateAnything-3B,
NVIDIA model license). It downloads into the HF cache on first run. To fetch it
ahead of time, e.g. on a compute node with no internet access:
    hf download nvidia/LocateAnything-3B --local-dir LocateAnything-3B
    export SCENEWEAVE_LA_MODEL=/path/to/LocateAnything-3B   # → --model
The inference wrapper (locateanything_worker.py) comes from the Embodied/ folder
of https://github.com/NVlabs/Eagle. Set SCENEWEAVE_EAGLE_EMBODIED_DIR to that
folder, and build the eagle-embodied env from its README (`pip install -e .`,
which pins transformers==4.57.1).

Swapping the detector: any model works if this script still writes the same
boxes.json, i.e. {"image", "image_size", "domain", "absent", "boxes": [{"index",
"label", "type", "box_px": [x1, y1, x2, y2], "verdict"}]} in full-resolution
pixel coordinates. Replace the `L.LocateAnythingWorker(...)` / `worker.detect`
calls; the stages after it only read boxes.json.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from object_placement.object_traits import any_trait  # noqa: E402
import la_pipeline_segment as L  # reuse LA detect / parse / verify / type map


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(ua, 1)


# Longest side of a tile crop sent to the detector (boxes come back normalised,
# so downsizing is free and keeps large photos within GPU memory).
_TILE_MAX_SIDE = 1400.0


def _dedup_boxes(boxes, iou_thr=0.6):
    """Collapse near-duplicate detections (e.g. the same pillow matched by both
    'throw pillow' and 'throw pillows') — keep the first of each overlap group."""
    kept = []
    for b in boxes:
        if any(_iou(b["box_px"], k["box_px"]) > iou_thr for k in kept):
            continue
        kept.append(b)
    return kept


def _dedup_groups(boxes, iou_thr=0.7):
    """Like _dedup_boxes, but remember every label that hit the kept box.

    The detector names one object under several query types (a dining table
    comes back as 'coffee table', 'dining table' AND 'table'). Keeping only the
    first label lets query-list order pick the name, and the VLM verify then
    rejects a real object for being the wrong KIND (e.g. a dining table
    lost as a 'coffee table'). Returns the kept boxes, each with an
    'alt_labels' list (most specific first) for verify to try in turn."""
    kept = []
    for b in boxes:
        hit = next((k for k in kept if _iou(b["box_px"], k["box_px"]) > iou_thr), None)
        if hit is None:
            kept.append(dict(b, alt_labels=[b["label"]]))
        elif b["label"] not in hit["alt_labels"]:
            hit["alt_labels"].append(b["label"])
    for k in kept:
        # more words = more specific ('dining table' before 'table'); stable
        k["alt_labels"].sort(key=lambda s: -len(str(s).split()))
    return kept


def _tile_pass(worker, img, types, boxes, temperature):
    """Furniture tile pass (see the comment block above its call site):
    re-detect on overlapping left/centre/right crops, drop give-up boxes and
    containers, split side-by-side pairs. Returns the new box list."""
    w, h = img.size
    _W, _H = w, h
    # A "give-up" box (the detector boxing the whole floor for a type it cannot single
    # out) is recognised by what the tiles find inside it, not by its width: a real
    # piece can span the frame too (e.g. a sectional sofa across the whole photo
    # was dropped as a give-up box, the room had no sofa, its cushions became floor
    # furniture and the room was scaled to a 7 m ceiling).  Wide boxes stay; the
    # container check below drops one that holds 2+ separately found pieces, and the
    # VLM verify judges what is left.
    _wide = {id(b) for b in boxes if (b["box_px"][2] - b["box_px"][0]) > 0.8 * _W}
    _giveup = 0
    _extra = []
    # wide overlaps: any piece narrower than ~25% of the frame lies whole
    # inside at least one crop (a piece starting exactly on a 0.6W cut
    # was otherwise lost)
    for _tn, _x0, _x1 in (("left", 0, int(0.45 * _W)),
                          ("centre", int(0.2 * _W), int(0.8 * _W)),
                          ("right", int(0.55 * _W), _W)):
        _crop = img.crop((_x0, 0, _x1, _H))
        _cw = _x1 - _x0
        # Box coords come back normalised (0-1000), so the crop can be
        # downsized freely — a 3000x2250 photo ran the GPU out of memory
        # on full-resolution crops and the whole tile pass was skipped.
        _f = _TILE_MAX_SIDE / max(_crop.size)
        if _f < 1.0:
            _crop = _crop.resize((max(1, int(_crop.size[0] * _f)),
                                  max(1, int(_crop.size[1] * _f))), Image.LANCZOS)
        try:
            _ans = worker.detect(_crop, types, generation_mode="hybrid",
                                 temperature=temperature, verbose=False)["answer"]
            _tb, _ = L._parse_labeled_boxes(_ans, _cw, _H)
        except Exception as _e:
            print(f"[la-boxes:tiles] {_tn} failed: {_e}")
            continue
        for _b in _tb:
            _bx = list(_b["box_px"])
            if (_bx[2] - _bx[0]) > 0.8 * _cw:
                continue
            if (_x0 > 0 and _bx[0] <= 3) or (_x1 < _W and _bx[2] >= _cw - 3):
                continue
            _extra.append(dict(_b, box_px=[_bx[0] + _x0, _bx[1], _bx[2] + _x0, _bx[3]]))
    boxes = boxes + _extra

    def _area(b):
        return max(1, b[2] - b[0]) * max(1, b[3] - b[1])

    def _inside(s, g):
        ix = max(0, min(s[2], g[2]) - max(s[0], g[0]))
        iy = max(0, min(s[3], g[3]) - max(s[1], g[1]))
        return ix * iy / _area(s)
    _drop = set()
    for i, g in enumerate(boxes):
        G = g["box_px"]
        # Things rest on a rug, a table, a shelf, a seat or a bed, so its box
        # holding separately found pieces is expected -- it is never a group
        # box (rugs and sofas were dropped that way).
        if any_trait(g.get("label", ""), "floor_covering", "holds_items", "seating", "bed"):
            continue
        # Same-label boxes inside G are tile fragments of G itself (the
        # sofa's crop detections), not other pieces — they never make G
        # a container (a sofa was lost that way).
        subs = [s["box_px"] for j, s in enumerate(boxes)
                if j != i and _area(s["box_px"]) * 1.5 <= _area(G)
                and s.get("label") != g.get("label")
                and "#" not in str(s.get("label", ""))
                and _inside(s["box_px"], G) >= 0.8]
        def _tiou(a, c):
            _i = _inside(a, c) * _area(a)
            return _i / max(1, _area(a) + _area(c) - _i)
        if any(_tiou(a, c) < 0.3 for k, a in enumerate(subs) for c in subs[k + 1:]):
            _drop.add(i)
    # Split: a box holding ONE same-label piece flush with its left or
    # right side, and at least 1.6x wider, is two side-by-side pieces the
    # detector boxed together (e.g. nesting coffee tables
    # [501..1095] vs the left one [501..774] found alone) — the remainder
    # becomes the second piece; SAM2 refines its outline.
    _split = []
    for i, g in enumerate(boxes):
        if i in _drop:
            continue
        G = g["box_px"]; gw = G[2] - G[0]
        for j, a in enumerate(boxes):
            A = a["box_px"]
            if (j == i or a.get("label") != g.get("label")
                    or _inside(A, G) < 0.8 or (A[2] - A[0]) * 1.6 > gw):
                continue
            if abs(A[0] - G[0]) <= 0.03 * gw:
                nb = [A[2], G[1], G[2], G[3]]
            elif abs(A[2] - G[2]) <= 0.03 * gw:
                nb = [G[0], G[1], A[0], G[3]]
            else:
                continue
            _drop.add(i)
            _split.append(dict(g, box_px=nb))
            print(f"[la-boxes:tiles] split {g['label']!r} {G} → {A} + {nb}")
            break
    boxes = boxes + _split
    _giveup = sum(1 for i in _drop if id(boxes[i]) in _wide)
    if _drop:
        for i in sorted(_drop):
            print(f"[la-boxes:tiles] drop container {boxes[i]['label']!r} {boxes[i]['box_px']} "
                  f"(holds 2+ separately found pieces)")
        boxes = [b for i, b in enumerate(boxes) if i not in _drop]
    print(f"[la-boxes:tiles] +{len(_extra)} tile boxes, -{_giveup} give-up boxes, "
          f"-{len(_drop)} containers → {len(boxes)}")
    return boxes


def _base_overlap(inner, outer):
    """Fraction of the inner box's BOTTOM strip area that lies inside outer —
    decorations rest on a furniture surface, so the base is the key contact."""
    ix1, iy1, ix2, iy2 = inner
    h = max(1, iy2 - iy1)
    by1 = iy2 - int(0.35 * h)           # bottom 35% strip
    bx1, bz1, bx2, bz2 = ix1, by1, ix2, iy2
    ox1, oy1, ox2, oy2 = outer
    ax1, ay1 = max(bx1, ox1), max(bz1, oy1)
    ax2, ay2 = min(bx2, ox2), min(bz2, oy2)
    if ax2 <= ax1 or ay2 <= ay1:
        return 0.0
    inter = (ax2 - ax1) * (ay2 - ay1)
    area = (bx2 - bx1) * (bz2 - bz1)
    return inter / max(area, 1)


def _load_decor_types(analysis_path):
    """From decoration_analysis.json → (sorted decor names, furniture list)."""
    data = json.load(open(analysis_path))
    names, furn = set(), []
    for fe in data.get("furniture_decorations", []):
        furn.append({"furniture_index": fe.get("furniture_index"),
                     "furniture_type": fe.get("furniture_type"),
                     "box_px": fe.get("box_px")})
        for md in fe.get("missing_decorations", []):
            n = (md.get("name") or "").lower().strip()
            if n:
                names.add(n)
    return sorted(names), furn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["wall", "furniture", "decoration"])
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True, help="output boxes.json path")
    ap.add_argument("--analysis", default=None,
                    help="decoration_analysis.json (required for --domain decoration)")
    ap.add_argument("--model", default="nvidia/LocateAnything-3B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-side", type=int, default=1536,
                    help="downscale longest image side for LA detection to cap "
                         "ViT attention memory (boxes are resolution-independent; "
                         "0 disables). 1536 keeps small-object recall while staying "
                         "well under the full-res OOM. Verify + SAM2 use full-res coords.")
    args = ap.parse_args()

    is_decor = args.domain == "decoration"
    furn = []
    if is_decor:
        if not args.analysis:
            ap.error("--domain decoration requires --analysis")
        types, furn = _load_decor_types(args.analysis)
        if not types:
            print("[la-boxes:decoration] no missing decorations in analysis — nothing to do")
            json.dump({"image": os.path.abspath(args.image), "domain": "decoration",
                       "boxes": []}, open(args.out, "w"), indent=2)
            return
    else:
        types = list(L._WALL_TYPES if args.domain == "wall" else L._FURN_TYPES)

    img = Image.open(args.image).convert("RGB")
    image_np = np.array(img); w, h = img.size

    # Open-vocabulary discovery: ask the VLM what object types are actually in the
    # photo and auto-include any not in the base list, so new furniture (side
    # table, ottoman, console, bench, …) isn't missed just for not being listed.
    if not is_decor:
        extra = [t for t in L._discover_types(image_np, args.domain) if t not in types]
        if extra:
            types += extra
            print(f"[la-boxes:{args.domain}] VLM auto-included types: {extra}")

    # ── drop structural surfaces from the query list ─────────────────────────
    # A multi-word type can come back split into its separate words, each
    # grounded on its own (the decoration path documents this: "desk lamp" →
    # "desk" + "lamp", and the bare "desk" then grounded onto the actual desk).
    # In the wall domain the same split turned "wall lamp" into a bare "wall"
    # query, LocateAnything grounded it on the literal wall, and verification
    # passed it: a scene shipped a wall-mounted GLB of a wall,
    # box [0,0,1878,872] of an 1880x1057 image, while every real wall object
    # was reported absent.  A wall/ceiling/floor can never be a wall-MOUNTED
    # object, so never ask for one.
    _STRUCTURAL = {"wall", "ceiling", "floor", "walls", "room"}
    _dropped = [t for t in types if t.lower().strip() in _STRUCTURAL]
    if _dropped:
        types = [t for t in types if t.lower().strip() not in _STRUCTURAL]
        print(f"[la-boxes:{args.domain}] dropped structural query term(s) "
              f"{_dropped} — a surface is not an object on that surface")

    # Run LocateAnything on a downscaled copy so the ViT's O(N^2) full-attention
    # over image patches doesn't OOM on large photos. Output coords are
    # normalized 0-1000, so they map straight back to the full-res (w, h).
    det_img = img
    if args.max_side and max(w, h) > args.max_side:
        s = args.max_side / max(w, h)
        det_img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    print(f"[la-boxes:{args.domain}] image {w}x{h} (detect@{det_img.size}); types={types}")

    worker = L.LocateAnythingWorker(args.model, device=args.device)
    # SCENEWEAVE_LA_OPEN_DETECT=1 — open detection instead of grounding the fixed
    # type list. Grounding a named type that LA can't localize just yields
    # <box>None</box> and the object is silently dropped (e.g. a heavily-occluded
    # bench). Asking LA to locate ANY furniture/object lets it surface whatever it
    # sees; the downstream VLM-verify filter then decides furniture-or-not.
    if os.environ.get("SCENEWEAVE_LA_OPEN_DETECT"):
        _desc = ("any piece of furniture or freestanding object in the room, "
                 "including any partially hidden, clipped or occluded item")
        print(f"[la-boxes:{args.domain}] OPEN-DETECT: {_desc!r}")
        answer = worker.detect(det_img, [_desc], generation_mode="hybrid",
                               temperature=args.temperature, verbose=False)["answer"]
    elif is_decor and os.environ.get("SCENEWEAVE_DECO_OPEN", "1") == "1":
        # Grounding ONLY the analysis's exact phrases is brittle: a name the
        # model cannot localize verbatim yields <box>None</box> and the object
        # vanishes without a trace, while a multi-word name can be split and
        # each word grounded separately.  Asking for "computer monitor"
        # and "desk lamp" could get back 'desk' + 'lamp' — the monitor silently
        # lost, and the stray "desk" grounded onto the actual desk.
        #
        # Widen the vocabulary, but keep LA's EXPECTED INPUT SHAPE: a list of
        # short noun phrases.  A long descriptive sentence does not work —
        # LA returned `located 0` and echoed the whole sentence back as one
        # absent label.  So: the requested names PLUS a generic decoration
        # vocabulary, each a couple of words.  _sem_match() below maps whatever
        # comes back onto the requested concepts, and unmatched-but-real items
        # are kept as discovered decorations.
        _GENERIC = ["monitor", "screen", "laptop", "lamp", "books", "book",
                    "pillow", "cushion", "vase", "plant", "tray", "bowl",
                    "cup", "mug", "candle", "clock", "picture frame",
                    "basket", "blanket", "ornament", "bottle", "box"]
        _seen, types_open = set(), []
        for _t in list(types) + _GENERIC:
            _tl = _t.lower().strip()
            if _tl and _tl not in _seen:
                _seen.add(_tl); types_open.append(_tl)
        print(f"[la-boxes:decoration] OPEN-VOCAB ({len(types_open)} terms): {types_open}")
        answer = worker.detect(det_img, types_open, generation_mode="hybrid",
                               temperature=args.temperature, verbose=False)["answer"]
    else:
        answer = worker.detect(det_img, types, generation_mode="hybrid",
                               temperature=args.temperature, verbose=False)["answer"]
    boxes, absent = L._parse_labeled_boxes(answer, w, h)
    print(f"[la-boxes] located {len(boxes)}; absent {absent or '—'}")

    # ── Re-ask types the detector skipped silently ─────────────────────────
    # With a long type list LocateAnything answers only some of the queried
    # types: the rest get neither a box nor an explicit "absent".  The desk
    # scene asked for 19 furniture types and got back a stool, two "end
    # tables" and 6 absents — bookcase, cabinet and desk were never answered,
    # so the bookshelf and the cabinet (and every decoration on them) were
    # lost with no trace.  Ask each unanswered type on its own.
    if (not is_decor and not os.environ.get("SCENEWEAVE_LA_OPEN_DETECT")
            and os.environ.get("SCENEWEAVE_LA_REQUERY", "1") == "1"):
        def _norm(s):
            return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()
        _ans = {_norm(b["label"]) for b in boxes} | {_norm(a) for a in absent}
        _unans = [t for t in types
                  if not any(_norm(t) == a or _norm(t) in a or (a and a in _norm(t))
                             for a in _ans)]
        if _unans:
            print(f"[la-boxes:{args.domain}] unanswered types {_unans} — re-asking one at a time")
            for t in _unans:
                try:
                    _a1 = worker.detect(det_img, [t], generation_mode="hybrid",
                                        temperature=args.temperature, verbose=False)["answer"]
                    _b1, _abs1 = L._parse_labeled_boxes(_a1, w, h)
                except Exception as _e:
                    print(f"[la-boxes:requery] {t!r} failed: {_e}")
                    continue
                for _b in _b1:
                    _b["label"] = _b["label"] or t
                boxes += _b1
                absent += [a for a in _abs1 if a not in absent]
                print(f"[la-boxes:requery] {t!r}: {len(_b1)} box(es)"
                      f"{' ' + str([b['box_px'] for b in _b1]) if _b1 else ''}")

    # ── Tile pass (furniture) ────────────────────────────────────────────
    # LA returns ONE box per queried type, and when it cannot single out a
    # small or frame-clipped piece it "gives up" with a box spanning the whole
    # floor.  E.g. chair/stool/side table/cabinet/... all came back
    # as [0,549,1296,967]; dedup merged them, verify (rightly) rejected that
    # box, and the side table + both rattan pieces vanished.  The two nesting
    # coffee tables came back as ONE box.  Re-asking on overlapping left /
    # centre / right crops finds each of those separately.  Boxes cut by a
    # crop's INNER edge are discarded (the other crops cover them); give-up
    # boxes (>80% of the frame / crop width) are dropped; a box that merely
    # contains two separately-found pieces is dropped in favour of them.
    if (not is_decor and args.domain == "furniture"
            and os.environ.get("SCENEWEAVE_LA_TILES", "1") == "1"):
        boxes = _tile_pass(worker, img, types, boxes, args.temperature)

    if is_decor:
        # ── Reconcile labels against what was actually REQUESTED ──────────
        # A multi-word decoration name can come back split into its separate
        # words, each grounded on its own.  A request for
        #   ['books', 'computer monitor', 'desk lamp', 'throw pillow']
        # can come back as ['books', 'desk', 'lamp', 'throw_pillow']: "desk lamp"
        # was split, and the bare word "desk" was then grounded onto the
        # actual DESK — producing a "decoration" whose box equalled the desk's
        # own bbox, which downstream inpainted and meshed a second desk and
        # placed it on top of the first.  Meanwhile the real monitor was never
        # found and, because it emitted no <ref>, never reached `absent`
        # either, so nothing reported it missing.
        _req = {t.lower().strip() for t in types}

        _STOP = {"a", "an", "the", "of", "with", "small", "large", "some"}
        # Light synonym groups so a detector's word choice ("screen", "rug")
        # still lands on the requested concept ("computer monitor", "carpet").
        # NOT an exhaustive vocabulary — unmatched labels are KEPT, not dropped.
        _SYN = [
            {"monitor", "screen", "display", "computer", "imac", "tv"},
            {"lamp", "light", "lighting"},
            {"book", "books", "magazine", "magazines"},
            {"pillow", "cushion", "throw"},
            {"plant", "pot", "planter", "vase"},
            {"rug", "carpet", "mat"},
        ]

        def _toks(s):
            return {w for w in re.split(r"[^a-z0-9]+", s.lower()) if w and w not in _STOP}

        def _sem_match(lab):
            """Best requested name for `lab`, or None. Token overlap + synonyms."""
            lt = _toks(lab)
            if not lt:
                return None
            best, best_s = None, 0.0
            for t in _req:
                tt = _toks(t)
                if not tt:
                    continue
                inter = len(lt & tt)
                # synonym credit: any group containing a word from each side
                syn = sum(1 for g in _SYN if (lt & g) and (tt & g))
                score = (inter + syn) / max(len(tt), 1)
                if score > best_s:
                    best, best_s = t, score
            return best if best_s >= 0.5 else None

        _kept = []
        for _b in boxes:
            _lab = (_b.get("label") or "").lower().strip()
            # Reject malformed labels before anything else.  LA's <ref> parsing
            # occasionally emits token garbage ('<523>ush<587>' came back
            # once); previously such labels were dropped simply for
            # not being requested, but now that unmatched labels are KEPT as
            # discovered decorations, junk would reach meshing.
            if (not _lab or "<" in _lab or ">" in _lab
                    or not re.search(r"[a-z]{3}", _lab)):
                print(f"   [label_map] {_lab!r} malformed → DROP")
                continue
            if _lab in _req:
                _kept.append(_b); continue
            _m = _sem_match(_lab)
            if _m:
                print(f"   [label_map] {_lab!r} → {_m!r} (semantic match)")
                _b["label"] = _m
            else:
                # Open vocabulary: an object the analysis never thought to ask
                # for is still a real object.  Keep it under the detector's own
                # label — the furniture-overlap, self-IoU and downstream VLM
                # verify decide whether it survives.
                print(f"   [label_map] {_lab!r} kept as discovered decoration")
            _kept.append(_b)
        boxes = _kept
        # anything requested that produced no box at all is genuinely missing
        _found = {(b.get("label") or "").lower().strip() for b in boxes}
        for _t in sorted(_req - _found):
            if _t not in absent:
                absent.append(_t)
                print(f"   [label_fix] {_t!r} never localized → recorded ABSENT")
        # Collapse near-duplicate boxes first — the analysis often lists the same
        # item under singular+plural names (throw pillow / throw pillows), so LA
        # detects each physical instance multiple times with identical boxes.
        n_before = len(boxes)
        boxes = _dedup_boxes(boxes)
        print(f"[la-boxes:decoration] deduped {n_before} → {len(boxes)} boxes")
        # Assign each decoration box to the furniture piece whose box its base
        # sits inside (max base-overlap). Drop boxes that don't rest on any.
        segs = []
        for b in boxes:
            best_f, best_ov = None, 0.0
            for fe in furn:
                if not fe.get("box_px"):
                    continue
                ov = _base_overlap(b["box_px"], fe["box_px"])
                if ov > best_ov:
                    best_ov, best_f = ov, fe
            _ov_min = float(__import__("os").environ.get("SCENEWEAVE_DECO_OV_MIN", "0.15"))
            if best_f is not None and best_ov < _ov_min:
                # Back-of-surface rescue.  _base_overlap asks how much of the
                # decoration's bottom strip falls INSIDE the furniture bbox.
                # An object standing at the BACK of a surface fails that under
                # perspective: its base projects at or just above the surface's
                # top edge.  A monitor against the wall at the back
                # of the desk — desk bbox top y=1248, monitor bottom y≈1260 —
                # scoring ov=0.11 and being dropped, even though it is plainly
                # on the desk.  Accept when the decoration is horizontally well
                # inside the furniture and its base sits near that top edge.
                _bx, _fx = b["box_px"], best_f["box_px"]
                _fw = max(1, _fx[2] - _fx[0])
                _hx1, _hx2 = max(_bx[0], _fx[0]), min(_bx[2], _fx[2])
                _hcov = max(0, _hx2 - _hx1) / max(1, _bx[2] - _bx[0])
                _fh = max(1, _fx[3] - _fx[1])
                _tol = float(__import__("os").environ.get("SCENEWEAVE_DECO_BACKLINE", "0.25")) * _fh
                _base_y = _bx[3]
                if _hcov >= 0.6 and (_fx[1] - _tol) <= _base_y <= _fx[3]:
                    print(f"   {b['label']:22s} → {best_f['furniture_type']}"
                          f"#{best_f['furniture_index']} (back-of-surface rescue: "
                          f"ov={best_ov:.2f} but {_hcov:.0%} horizontally inside and "
                          f"base y={_base_y} at its top edge {_fx[1]})")
                    best_ov = _ov_min      # accept
            if best_f is None or best_ov < _ov_min:
                print(f"   {b['label']:22s} no-furniture (ov={best_ov:.2f}) → DROP")
                continue
            # A decoration sits ON a piece of furniture — it can never BE that
            # piece.  When the detector grounds a stray word onto the support
            # itself the two boxes come back near-identical (e.g. a
            # spurious "desk" box was [1470,1246,2520,1899] against the desk's
            # own [1470,1248,2520,1899]).  Left in, it gets inpainted and
            # meshed as a duplicate of the furniture and then placed on top of
            # it.  Reject on IoU with the assigned support.
            # Compare against EVERY furniture box, not just the assigned support.
            # Two distinct failures need this:
            #   * the detector grounds a stray word onto the support itself
            #     (e.g. a "desk" box identical to desk#3), and
            #   * open-vocabulary detection re-finds a piece that is ALREADY
            #     furniture and offers it as a decoration (e.g. a floor
            #     "plant", which is furniture#4, proposed as a decoration to sit
            #     on the office chair).  That one is invisible to a
            #     support-only check, because the duplicate's support is a
            #     different object than the piece it duplicates.
            _IOU_MAX = float(__import__("os").environ.get("SCENEWEAVE_DECO_SELF_IOU", "0.85"))
            _bx = b["box_px"]
            _dup = None
            for _fe in furn:
                _fx = _fe.get("box_px")
                if not _fx:
                    continue
                _ix = max(0, min(_bx[2], _fx[2]) - max(_bx[0], _fx[0]))
                _iy = max(0, min(_bx[3], _fx[3]) - max(_bx[1], _fx[1]))
                _inter = _ix * _iy
                _union = ((_bx[2]-_bx[0])*(_bx[3]-_bx[1])
                          + (_fx[2]-_fx[0])*(_fx[3]-_fx[1]) - _inter)
                _iou = _inter / _union if _union > 0 else 0.0
                if _iou > _IOU_MAX:
                    _dup = (_fe, _iou)
                    break
            if _dup is not None:
                _fe, _iou = _dup
                _same = _fe.get("furniture_index") == best_f.get("furniture_index")
                print(f"   {b['label']:22s} duplicates "
                      f"{'its support ' if _same else 'existing furniture '}"
                      f"{_fe['furniture_type']}#{_fe['furniture_index']} "
                      f"(IoU={_iou:.2f} > {_IOU_MAX}) → DROP")
                continue
            print(f"   {b['label']:22s} → {best_f['furniture_type']}#{best_f['furniture_index']} (ov={best_ov:.2f})")
            segs.append({"index": len(segs), "label": b["label"], "phrase": b["label"],
                         "type": L._canon_type(b["label"]), "box_px": b["box_px"],
                         "furniture_index": best_f["furniture_index"],
                         "furniture_type": best_f["furniture_type"], "verdict": "OVERLAP"})
        # ── Budget ────────────────────────────────────────────────────────
        # Widening the vocabulary makes the detector generous: one scene asked
        # for 9 decorations and kept 24, the extras being generic terms
        # (bowl/cup/mug/candle/basket/bottle/box) all landing on the fireplace
        # mantel.  Some may be real — a styled mantel does hold a candle and a
        # bowl — but every extra costs a Hunyuan mesh and adds clutter, and
        # unlike the wall/furniture domains there is no VLM verify filter here
        # to reject them.  So bound it rather than guess: keep the names the
        # analysis actually ASKED for first, then fill the remaining budget
        # with discovered items (largest first, as a crude salience proxy).
        _MAX = int(__import__("os").environ.get("SCENEWEAVE_DECO_MAX", "0")) or 10 ** 9   # 0 = no cap
        if len(segs) > _MAX:
            _reqset = {t.lower().strip() for t in types}
            def _area(s):
                b = s["box_px"]; return (b[2]-b[0]) * (b[3]-b[1])
            # Round-robin by NAME, not a flat sort: a flat sort spent the whole
            # budget on five copies of "vase with flowers" and dropped distinct
            # requested items (throw pillow, candlestick).  Give every name its
            # first instance before any name gets a second, requested names
            # ahead of discovered ones.
            _by_name = {}
            for _s in sorted(segs, key=_area, reverse=True):
                _by_name.setdefault((_s["label"] or "").lower().strip(), []).append(_s)
            _names = ([n for n in _by_name if n in _reqset]
                      + [n for n in _by_name if n not in _reqset])
            _keep, _round = [], 0
            while len(_keep) < _MAX and any(len(v) > _round for v in _by_name.values()):
                for _n in _names:
                    if len(_keep) >= _MAX:
                        break
                    if len(_by_name[_n]) > _round:
                        _keep.append(_by_name[_n][_round])
                _round += 1
            _cut = [s["label"] for s in segs if s not in _keep]
            _n_req = sum(1 for s in _keep
                         if (s["label"] or "").lower().strip() in _reqset)
            print(f"[la-boxes:decoration] budget {len(segs)} → {len(_keep)} "
                  f"(max {_MAX}; {_n_req} requested, {len(_keep) - _n_req} "
                  f"discovered); dropped: {_cut}")
            segs = _keep
            for _i, _s in enumerate(segs):
                _s["index"] = _i
        out = {"image": os.path.abspath(args.image), "image_size": [w, h],
               "domain": "decoration", "absent": absent, "boxes": segs}
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=2)
        print(f"[la-boxes:decoration] wrote {len(segs)} boxes → {args.out}")
        return

    # Collapse pixel-aligned duplicates: LocateAnything detects the SAME physical
    # object under multiple synonymous types (chair/armchair, carpet/rug,
    # side table/cabinet), yielding near-identical boxes. A high IoU between two
    # boxes ⇒ the same thing ⇒ keep one (the first / most-canonical label) so we
    # don't place duplicate objects. Distinct furniture rarely exceeds this IoU.
    n_before = len(boxes)
    boxes = _dedup_groups(boxes, iou_thr=0.7)
    if len(boxes) != n_before:
        print(f"[la-boxes:{args.domain}] deduped {n_before} → {len(boxes)} "
              f"boxes (same-object synonyms)")

    # Belt-and-braces for the same failure: even with the query list cleaned,
    # a label can still come back naming a surface, or a box can swallow the
    # frame.  Nothing mounted on a wall covers most of the photo, so a box that
    # does is the wall (or the room), not an object on it.  This runs BEFORE
    # the VLM verify because verify has passed such a wall box.
    _AREA_MAX = float(os.environ.get("SCENEWEAVE_WALL_BOX_AREA_MAX", "0.40"))
    if args.domain == "wall":
        _kept = []
        for b in boxes:
            x1, y1, x2, y2 = b["box_px"]
            frac = abs((x2 - x1) * (y2 - y1)) / float(max(w * h, 1))
            lab = str(b.get("label", "")).lower().strip()
            if lab in _STRUCTURAL:
                print(f"   {lab:22s} {'STRUCTURAL':14s} DROP  (a surface, not an object)")
                continue
            if frac > _AREA_MAX:
                print(f"   {lab:22s} {'OVERSIZE':14s} DROP  "
                      f"({frac:.0%} of frame > {_AREA_MAX:.0%})")
                continue
            _kept.append(b)
        if len(_kept) != len(boxes):
            print(f"[la-boxes:wall] sanity gate: {len(boxes)} → {len(_kept)} box(es)")
        boxes = _kept

    segs = []
    for b in boxes:
        if args.no_verify:
            verdict, keep = "SKIP", True
        else:
            # Try every label the detector gave this box; the first one the
            # VLM confirms becomes its name (see _dedup_groups).
            for _lab in (b.get("alt_labels") or [b["label"]]):
                keep, verdict = L._verify(image_np, b["box_px"], _lab, args.domain)
                if len(b.get("alt_labels") or []) > 1:
                    print(f"     try {_lab!r}: {verdict}")
                if keep:
                    b["label"] = _lab
                    break
        print(f"   {b['label']:22s} {verdict:14s} {'keep' if keep else 'DROP'}"
              + (f"   (labels {b['alt_labels']})" if len(b.get('alt_labels') or []) > 1 else ""))
        if keep:
            segs.append({"index": len(segs), "label": b["label"],
                         "type": L._canon_type(b["label"]),
                         "box_px": [int(v) for v in b["box_px"]], "verdict": verdict})

    out = {"image": os.path.abspath(args.image), "image_size": [w, h],
           "domain": args.domain, "absent": absent, "boxes": segs}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[la-boxes:{args.domain}] wrote {len(segs)} boxes → {args.out}")


if __name__ == "__main__":
    main()
