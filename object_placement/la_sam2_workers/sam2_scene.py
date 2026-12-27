#!/usr/bin/env python
"""
sam2_scene.py — unified scene segmentation, stage 2 (run in `lang-sam`).

Masks EVERY box of scene_boxes.json (la_scene_boxes.py) in one SAM2 pass, makes
the masks mutually exclusive, and writes the four per-level contracts the rest
of the pipeline already consumes:

    wall_mounted/segment_results.json   (+ segmented/segment_NN_<type>_*)
    furniture/segment_results.json      (+ crops)
    decorations/segment_results.json    (decor_NN_*; furniture_index = support)
    ceiling/segment_results.json

Exclusive masks: where two SAM masks overlap, the pixel goes to the SMALLER box
(the object in front: a vase on a table, a sofa on a rug, a lamp before a
curtain), so each level's canvas no longer contains a piece of another level's
object and inpainting fills the hole instead of meshing it.
SCENEWEAVE_SCENE_MASK_EXCLUSIVE=0 keeps the raw SAM masks.

Missing-object check (on by default, SCENEWEAVE_SCENE_EVERYTHING=0 disables):
SAM2 automatic "segment everything" masks that no detected object covers are
shown to the VLM, which keeps the real objects among them. Optional extra pass
SCENEWEAVE_SCENE_RECOVER=1: the VLM points at anything still uncovered and SAM2
segments from the point.

    python sam2_scene.py --boxes scene_boxes.json --output-dir SCENE_DIR
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

from sam2_from_boxes import (SAM, _window_like, _overlay, _save_canvas,
                             _save_crop, _save_mask_rgba, _slug)

_DIRS = {"wall_mounted": "wall_mounted", "furniture": "furniture",
         "decoration": "decorations", "ceiling": "ceiling"}


import base64
import io
import re
import sys

from PIL import ImageDraw, ImageFont

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from object_placement.object_traits import any_trait, stays_with_support, trait  # noqa: E402

_LEVELS = ("wall_mounted", "ceiling", "furniture", "decoration")
if os.environ.get("SCENEWEAVE_SCENE_OUTDOOR") == "1":     # outdoor: buildings level
    _LEVELS = _LEVELS + ("background",)
    _DIRS["background"] = "background"
_CEIL_CANON = [("chandelier", "chandelier"), ("fan", "ceiling_fan"), ("track", "track_light"),
               ("spot", "track_light"), ("pendant", "pendant_light"), ("hanging", "pendant_light")]
_ALIASES = {"painting": "art", "framed picture": "art", "picture": "art", "wall lamp": "light",
            "sconce": "light", "television": "tv", "air conditioner": "air_conditioner",
            "nightstand": "cabinet", "side table": "side_table", "end table": "side_table"}


def _type_of(label, level):
    low = label.lower().strip()
    if level == "ceiling":
        return next((c for k, c in _CEIL_CANON if k in low), "ceiling_lamp")
    return _ALIASES.get(low) or re.sub(r"[^a-z0-9]+", "_", low).strip("_") or "object"


def _bbox(mask):
    ys, xs = np.where(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None


def _vlm_json(text, pil_img, max_tokens=2000, timeout=180):
    try:
        from object_placement.vlm_backend import vlm_post
        buf = io.BytesIO(); pil_img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        r = vlm_post({"model": "qwen3", "max_tokens": max_tokens, "messages": [{"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]},
            timeout=timeout)
        r.raise_for_status()
        raw = re.sub(r"<think>[\s\S]*?</think>", "", r.json()["choices"][0]["message"]["content"])
        m = re.search(r"\[[\s\S]*\]", raw)
        return json.loads(m.group()) if m else None
    except Exception as e:
        print(f"[sam2-scene] VLM call failed: {type(e).__name__}: {e}")
        return None


def _numbered(img, items, key="_mask", alpha=0.45):
    """Overlay masks (or boxes) with their numbers, for the VLM."""
    base = np.asarray(img.convert("RGB")).astype(np.float32)
    cols = np.array([[255, 40, 40], [40, 140, 255], [40, 200, 80], [255, 170, 0],
                     [190, 80, 255], [0, 200, 200], [255, 80, 170], [150, 150, 40]], np.float32)
    for k, (n, it) in enumerate(items):
        m = it[key]; base[m] = alpha * cols[k % len(cols)] + (1 - alpha) * base[m]
    vis = Image.fromarray(base.astype(np.uint8)); d = ImageDraw.Draw(vis)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(16, int(0.022 * max(vis.size))))
    except Exception:
        font = ImageFont.load_default()
    for k, (n, it) in enumerate(items):
        ys, xs = np.where(it[key])
        if not len(xs):
            continue
        cx, cy = int(np.median(xs)), int(np.median(ys)); t = str(n)
        tb = d.textbbox((cx, cy), t, font=font)
        d.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2],
                    fill=tuple(int(c) for c in cols[k % len(cols)]))
        d.text((cx, cy), t, fill=(0, 0, 0), font=font)
    return vis


def _merge_masks(boxes):
    """Merge over-segmentation on MASKS, not boxes (SceneConductor's rule):
    same level and the smaller mask lies mostly inside the larger
    (overlap_in_smaller >= SCENEWEAVE_SCENE_MERGE, default 0.7) → one object.
    Across levels only near-identical masks (IoU >= 0.85) merge — a vase lies
    inside the table's silhouette but is a different object."""
    thr = float(os.environ.get("SCENEWEAVE_SCENE_MERGE", "0.7"))
    alive = [True] * len(boxes)
    area = [int(b["_mask"].sum()) for b in boxes]
    order = sorted(range(len(boxes)), key=lambda i: -area[i])
    for a in order:
        if not alive[a] or not area[a]:
            continue
        for c in order:
            if c == a or not alive[c] or not area[c] or area[c] > area[a]:
                continue
            inter = int((boxes[a]["_mask"] & boxes[c]["_mask"]).sum())
            ov = inter / area[c]; iou = inter / max(1, area[a] + area[c] - inter)
            same = boxes[a]["level"] == boxes[c]["level"]
            if (same and ov >= thr) or iou >= 0.85:
                print(f"   [merge] {boxes[c]['label']} ({boxes[c]['level']}) into "
                      f"{boxes[a]['label']} ({boxes[a]['level']}): in-smaller {ov:.2f}, IoU {iou:.2f}")
                boxes[a]["_mask"] = boxes[a]["_mask"] | boxes[c]["_mask"]
                boxes[a]["box_px"] = _bbox(boxes[a]["_mask"]) or boxes[a]["box_px"]
                boxes[a]["alt_labels"] = list(dict.fromkeys(
                    (boxes[a].get("alt_labels") or [boxes[a]["label"]])
                    + (boxes[c].get("alt_labels") or [boxes[c]["label"]])))
                area[a] = int(boxes[a]["_mask"].sum()); alive[c] = False
                for o in boxes:                 # supports pointing at the absorbed one
                    if o.get("_sup") is boxes[c]:
                        o["_sup"] = boxes[a]
    kept = [b for i, b in enumerate(boxes) if alive[i]]
    if len(kept) != len(boxes):
        print(f"[sam2-scene] mask merge: {len(boxes)} → {len(kept)} objects")
    return kept


def _merge_into_seat(o):
    """A soft textile (pillow, throw) resting on a seat or bed is part of that piece,
    as la_scene_boxes rule 4a decides for detected boxes: its pixels join the seat's
    mask so the seat is meshed with it, instead of a separate copy as a decoration
    next to a seat mesh with a hole where it was.  True when merged.

    stays_with_support() is the one rule for this: the furniture edit
    (inpaint_furniture) cuts every OTHER item on a piece out of its reference,
    so an item is either merged here or placed separately, never both."""
    sup = o.get("_sup")
    if sup is None or not stays_with_support(o["label"], sup["label"]):
        return False
    sup["_mask"] = sup["_mask"] | o["_mask"]
    print(f"   {o['label']!r} is part of {sup['label']!r} — merged into its mask")
    return True


def _support_of(b, boxes):
    """Furniture whose mask is right under the decoration's base."""
    m = b["_mask"]; ys, xs = np.where(m)
    if not len(xs):
        return None
    y2 = int(ys.max()); band = np.zeros_like(m)
    band[min(m.shape[0] - 1, y2):min(m.shape[0], y2 + max(4, int(0.04 * m.shape[0]))),
         int(xs.min()):int(xs.max()) + 1] = True
    band |= m & (np.arange(m.shape[0])[:, None] >= y2 - max(2, int(0.35 * (y2 - ys.min()))))
    best, best_v = None, 0
    for o in boxes:
        if o is b or o["level"] != "furniture":
            continue
        v = int((o["_mask"] & band).sum()) + int((o["_mask"] & m).sum())
        if v > best_v:
            best, best_v = o, v
    return best if best_v > 0.05 * band.sum() else None


_RECOVER = """The coloured, numbered regions are the objects already segmented in this room photo.
List the physical objects that are clearly visible but NOT covered by any coloured region
(windows, doors, curtains, wall art, lamps, furniture, rugs, plants, small items on furniture,
ceiling fixtures). Ignore walls, floor, ceiling surfaces, shadows and reflections, and items
that are only a part of an already-coloured object.
For each, give a point that lies clearly INSIDE the object, as fractions of image width and
height, and its level: "wall_mounted", "ceiling", "furniture" (stands on the floor) or
"decoration" (rests on a piece of furniture).
Respond with ONLY a JSON array (empty if nothing is missing), e.g.
[{"name": "floor lamp", "level": "furniture", "point": [0.83, 0.41]}]"""


def _new_object(label, level, mask, score, how):
    box = _bbox(mask)
    return {"label": label, "type": _type_of(label, level), "level": level, "box_px": box,
            "verdict": how, "alt_labels": [label], "_mask": mask, "_score": score, "_sup": None}


def _recover_points(sam, image_np, img, boxes, max_new=8):
    """VLM names missed objects with a point; SAM2 segments from the point."""
    items = [(i, b) for i, b in enumerate(boxes)]
    res = _vlm_json(_RECOVER, _numbered(img, items)) or []
    covered = np.zeros(image_np.shape[:2], bool)
    for b in boxes:
        covered |= b["_mask"]
    H, W = covered.shape; new = []
    sam.predictor.set_image(image_np)
    for r in res[:max_new]:
        try:
            name = str(r["name"]).lower().strip(); level = r["level"]
            px, py = float(r["point"][0]) * W, float(r["point"][1]) * H
        except Exception:
            continue
        if level not in _LEVELS or not (0 <= px < W and 0 <= py < H):
            continue
        if covered[int(py), int(px)]:
            print(f"   [recover] {name}: point already covered — skip"); continue
        ms, sc, _ = sam.predictor.predict(point_coords=np.array([[px, py]]),
                                          point_labels=np.array([1]), multimask_output=True)
        ms = np.asarray(ms).astype(bool); sc = np.asarray(sc).reshape(-1)
        # largest of the confident proposals that is mostly uncovered
        cand = [(k, ms[k]) for k in range(len(ms)) if sc[k] >= 0.6 and ms[k].sum() > 0
                and (ms[k] & covered).sum() / ms[k].sum() < 0.5 and ms[k].mean() < 0.4]
        if not cand:
            print(f"   [recover] {name}: no clean SAM2 mask at the point — skip"); continue
        k, m = max(cand, key=lambda c: c[1].sum())
        m = m & ~covered
        if m.sum() < 64:
            continue
        o = _new_object(name, level, m, float(sc[k]), "RECOVERED")
        if level == "decoration":
            o["_sup"] = _support_of(o, boxes)
            if o["_sup"] is None:
                print(f"   [recover] {name}: decoration with no furniture under it — skip"); continue
            if _merge_into_seat(o):
                covered |= m; continue
        covered |= m; new.append(o)
        print(f"   [recover] + {name} ({level}) from point ({px:.0f},{py:.0f}) sam2={sc[k]:.2f}")
    return new


_EVERY = """The coloured, numbered regions are candidate segments of this room photo that the
object detector did NOT find. For EACH number decide whether it is one whole, real physical
object (not a wall/floor/ceiling patch, shadow, reflection, a part of a larger object, or a
fragment), and if so name it and give its level: "wall_mounted", "ceiling", "furniture"
(stands on the floor) or "decoration" (rests on a piece of furniture).
Respond with ONLY a JSON array, one entry per number:
[{"i": 0, "keep": true, "name": "stool", "level": "furniture"}, {"i": 1, "keep": false}]"""


def _everything(sam, image_np, img, boxes, max_cand=20):
    """Box-free proposals: SAM2 automatic masks not explained by any object."""
    covered = np.zeros(image_np.shape[:2], bool)
    for b in boxes:
        covered |= b["_mask"]
    props = sam.generate(image_np)
    cands = []
    for p in props:
        m = np.asarray(p["segmentation"]).astype(bool); a = int(m.sum())
        if not (0.002 * m.size <= a <= 0.4 * m.size):
            continue
        if (m & covered).sum() / a > 0.3:
            continue
        cands.append({"_mask": m, "_score": float(p.get("predicted_iou", 0)), "_a": a})
    # non-overlapping, most confident × largest first
    cands.sort(key=lambda c: -c["_score"] * np.sqrt(c["_a"]))
    picked, taken = [], np.zeros_like(covered)
    for c in cands:
        if (c["_mask"] & taken).sum() / c["_a"] > 0.3:
            continue
        picked.append(c); taken |= c["_mask"]
        if len(picked) >= max_cand:
            break
    print(f"[sam2-scene] everything: {len(props)} SAM2 masks → {len(picked)} uncovered candidates")
    if not picked:
        return []
    res = _vlm_json(_EVERY, _numbered(img, list(enumerate(picked)))) or []
    new = []
    for r in res:
        try:
            i = int(r["i"])
        except Exception:
            continue
        if not (0 <= i < len(picked)) or not r.get("keep") or r.get("level") not in _LEVELS:
            continue
        o = _new_object(str(r.get("name") or "object").lower(), r["level"],
                        picked[i]["_mask"], picked[i]["_score"], "EVERYTHING")
        if o["level"] == "decoration":
            o["_sup"] = _support_of(o, boxes)
            if o["_sup"] is None or _merge_into_seat(o):
                continue
        new.append(o); print(f"   [everything] + {o['label']} ({o['level']})")
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--sam-type", default="sam2.1_hiera_small")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    data = json.load(open(args.boxes))
    img = Image.open(data["image"]).convert("RGB")
    image_np = np.array(img); h, w = image_np.shape[:2]
    boxes = data["boxes"]
    # supports as object references, so merges/additions can re-index freely
    for b in boxes:
        s_ = b.get("support")
        b["_sup"] = boxes[s_] if isinstance(s_, int) and 0 <= s_ < len(boxes) else None

    sam = SAM(); sam.build_model(args.sam_type)
    if boxes:
        m_, sc_, _ = sam.predict(image_np, np.array([b["box_px"] for b in boxes], float))
        m_ = np.asarray(m_).astype(bool)
        if m_.ndim == 2:
            m_ = m_[None]
        sc_ = np.asarray(sc_).reshape(-1)
        for i, b in enumerate(boxes):
            b["_mask"] = m_[i]; b["_score"] = float(sc_[i]) if i < len(sc_) else 0.0

    # ── mask-level merge (SceneConductor-style) ──────────────────────────────
    boxes = _merge_masks(boxes)
    # ── missing-object check: SAM2 "segment everything" ──────────────────────
    # The detector's objects are the scene; segment-everything only looks for
    # what they leave uncovered, and the VLM decides which leftovers are real.
    if not args.no_verify and os.environ.get("SCENEWEAVE_SCENE_EVERYTHING", "1") == "1":
        boxes += _everything(sam, image_np, img, boxes)
    # ── optional extra pass: VLM names a point on anything still uncovered ───
    if not args.no_verify and os.environ.get("SCENEWEAVE_SCENE_RECOVER", "0") == "1":
        boxes += _recover_points(sam, image_np, img, boxes)
    # Detected decorations follow the same rule as the found-later ones above:
    # an item that is part of its support joins the support's mask instead of
    # becoming a decoration.  la_scene_boxes rule 4a only catches boxes lying
    # mostly inside the seat's box; one that sticks out was emitted as a
    # decoration AND kept in the seat's reference by the furniture edit.
    _kept = []
    for b in boxes:
        if b["level"] == "decoration":
            if b.get("_sup") is None:
                b["_sup"] = _support_of(b, boxes)
            if _merge_into_seat(b):
                continue
        _kept.append(b)
    boxes = _kept
    for i, b in enumerate(boxes):
        b["index"] = i
    for b in boxes:
        b["support"] = b["_sup"]["index"] if any(x is b.get("_sup") for x in boxes) else None
        if b["level"] == "decoration" and b["support"] is None:
            b["_sup"] = _support_of(b, boxes); b["support"] = b["_sup"]["index"] if b["_sup"] else None
    masks = np.array([b["_mask"] for b in boxes]) if boxes else np.zeros((0, h, w), bool)
    scores = np.array([b["_score"] for b in boxes])

    if os.environ.get("SCENEWEAVE_SCENE_MASK_EXCLUSIVE", "1") == "1" and len(boxes) > 1:
        area = [int(m.sum()) for m in masks]
        claimed = np.zeros((h, w), bool)
        for i in sorted(range(len(boxes)), key=lambda i: area[i]):
            before = int(masks[i].sum())
            if _window_like(boxes[i]["type"]):   # a window keeps its full frame
                claimed |= masks[i]; continue
            masks[i] &= ~claimed
            claimed |= masks[i]
            lost = before - int(masks[i].sum())
            if before and lost / before > 0.05:
                print(f"   [exclusive] {boxes[i]['label']}: -{lost / before:.0%} of its mask "
                      f"(overlapped by smaller objects)")
    json.dump({**{k: v for k, v in data.items() if k != "boxes"},
               "boxes": [{k: v for k, v in b.items() if not k.startswith("_")} for b in boxes]},
              open(os.path.join(os.path.dirname(os.path.abspath(args.boxes)),
                                "scene_boxes_final.json"), "w"), indent=2)

    # per-level index of every box (decorations need their support's furniture index)
    lvl_idx, counters = {}, {k: 0 for k in _DIRS}
    for b in boxes:
        lvl_idx[b["index"]] = counters[b["level"]]; counters[b["level"]] += 1

    per = {k: [] for k in _DIRS}
    dets = []
    for i, b in enumerate(boxes):
        lvl = b["level"]; d = os.path.join(args.output_dir, _DIRS[lvl])
        seg_dir = os.path.join(d, "segmented")
        for sub in ("segmented", "inpainted", "objects"):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
        k = lvl_idx[b["index"]]; ttype = b["type"]; box = b["box_px"]
        mask = masks[i]; score = float(scores[i]) if i < len(scores) else 0.0
        phrase = b["label"]
        stem = f"decor_{k:02d}_{_slug(phrase)}" if lvl == "decoration" else f"segment_{k:02d}_{_slug(ttype)}"
        mask_file, canvas_file = f"{stem}_mask.png", f"{stem}_canvas.png"
        _save_mask_rgba(image_np, mask, os.path.join(seg_dir, mask_file))
        _save_canvas(image_np, mask, box, os.path.join(seg_dir, canvas_file), _window_like(ttype))
        cov = round(float(mask.mean()), 4)
        if lvl == "decoration":
            sup = boxes[b["support"]] if b.get("support") is not None else None
            crop_file = f"{stem}_crop.png"
            _save_crop(image_np, box, os.path.join(seg_dir, crop_file))
            seg = {"seg_index": k, "furniture_index": lvl_idx.get(sup["index"]) if sup else None,
                   "furniture_type": sup["type"] if sup else None, "phrase": phrase,
                   "gdino_phrase": phrase, "gdino_score": 1.0, "sam_score": round(score, 4),
                   "box_px": box, "coverage": cov, "mask_file": mask_file,
                   "canvas_file": canvas_file, "crop_file": crop_file,
                   "object_description": phrase, "text_only": False}
        else:
            seg = {"index": k, "type": ttype, "phrase": phrase, "label": phrase,
                   "gdino_score": 1.0, "sam_score": round(score, 4),
                   "sam2_score": round(score, 4), "coverage": cov, "box_px": box,
                   "verify_verdict": b.get("verdict"), "mask_file": mask_file,
                   "canvas_file": canvas_file}
            if lvl == "furniture":
                crop_file = f"{stem}_crop.png"
                _save_crop(image_np, box, os.path.join(seg_dir, crop_file))
                seg["crop_file"] = crop_file
        per[lvl].append(seg)
        dets.append({"type": f"{lvl[0].upper()}:{ttype}", "box": box, "mask": mask})
        print(f"   [{lvl:12s} {k:2d}] {phrase:24s} sam2={score:.2f} cov={cov:.3f} → {stem}")

    for lvl, segs in per.items():
        d = os.path.join(args.output_dir, _DIRS[lvl]); os.makedirs(d, exist_ok=True)
        types = [s.get("type") or s.get("phrase") for s in segs]
        rec = {"detected_types": types, "gdino_prompt": " . ".join(types),
               "source": "unified-scene locateanything+sam2",
               "absent": data.get("absent", []), "segments": segs}
        json.dump(rec, open(os.path.join(d, "segment_results.json"), "w"), indent=2)
        print(f"[sam2-scene] {lvl}: {len(segs)} segments → {d}/segment_results.json")
    scene_dir = os.path.join(args.output_dir, "scene_segmentation")
    os.makedirs(scene_dir, exist_ok=True)
    _overlay(img, dets).save(os.path.join(scene_dir, "overlay.png"))


if __name__ == "__main__":
    main()
