#!/usr/bin/env python
"""
sam2_add_segments.py — cut NEW objects out of the photo from given boxes
(run in `lang-sam`, like sam2_scene.py).

Used when objects are added to a finished segmentation (the check_missing
recovery): the VLM names an object the scene lacks and boxes it; SAM2 turns the
box into a mask, and the mask / canvas / crop files are written under the
names the caller chose, next to the existing segments of that domain.  The
caller appends the segment to the domain's segment_results.json; nothing here
reads or rewrites a contract, and no existing file is touched.

Exclusive masks, as in sam2_scene.py: where the new mask overlaps an existing
object's mask the pixel goes to the SMALLER of the two (the object in front: a
rug loses the coffee table standing on it).  Existing masks are never edited,
so where the new object is the smaller one it simply keeps the pixel.  A wall
opening keeps its full frame.

    python sam2_add_segments.py --request req.json --out result.json

request: {"image": PATH, "items": [{"key": K, "box_px": [x0,y0,x1,y1],
          "type": T, "seg_dir": DIR, "stem": STEM, "crop": bool,
          "exclude_masks": [PATH, ...]}]}
result:  {"items": [{"key": K, "ok": bool, "sam_score": s, "coverage": c,
          "lost_frac": f, "mask_bbox": [...], "mask_file": ..., "canvas_file": ...,
          "crop_file": ...}]}
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

from sam2_from_boxes import (SAM, _save_canvas, _save_crop, _save_mask_rgba,
                             _window_like)


def _load_mask(path, shape):
    im = Image.open(path)
    if im.size != (shape[1], shape[0]):
        im = im.resize((shape[1], shape[0]), Image.NEAREST)
    a = np.asarray(im)
    if a.ndim == 3 and a.shape[2] == 4:
        return a[..., 3] > 127
    if a.ndim == 3:
        return a.max(axis=2) > 127
    return a > 127


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sam-type", default="sam2.1_hiera_small")
    args = ap.parse_args()

    req = json.load(open(args.request))
    img = Image.open(req["image"]).convert("RGB")
    image_np = np.array(img); h, w = image_np.shape[:2]
    items = req.get("items", [])
    results = []
    if items:
        sam = SAM(); sam.build_model(args.sam_type)
        m_, sc_, _ = sam.predict(image_np, np.array([it["box_px"] for it in items], float))
        m_ = np.asarray(m_).astype(bool)
        if m_.ndim == 2:
            m_ = m_[None]
        sc_ = np.asarray(sc_).reshape(-1)
        for i, it in enumerate(items):
            mask = m_[i].copy(); score = float(sc_[i]) if i < len(sc_) else 0.0
            before = int(mask.sum())
            if not _window_like(it.get("type", "")):
                for mp in it.get("exclude_masks", []):
                    try:
                        other = _load_mask(mp, mask.shape)
                    except Exception as e:
                        print(f"   [add] cannot read {mp}: {e}")
                        continue
                    if int(other.sum()) < before:      # the smaller object is in front
                        mask &= ~other
            after = int(mask.sum())
            lost = (before - after) / before if before else 1.0
            rec = {"key": it.get("key"), "ok": after >= 64, "sam_score": round(score, 4),
                   "coverage": round(float(mask.mean()), 4), "lost_frac": round(lost, 4)}
            if after >= 64:
                ys, xs = np.where(mask)
                rec["mask_bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                seg_dir = it["seg_dir"]; os.makedirs(seg_dir, exist_ok=True)
                stem = it["stem"]
                rec["mask_file"] = f"{stem}_mask.png"; rec["canvas_file"] = f"{stem}_canvas.png"
                _save_mask_rgba(image_np, mask, os.path.join(seg_dir, rec["mask_file"]))
                _save_canvas(image_np, mask, it["box_px"], os.path.join(seg_dir, rec["canvas_file"]),
                             _window_like(it.get("type", "")))
                if it.get("crop"):
                    rec["crop_file"] = f"{stem}_crop.png"
                    _save_crop(image_np, it["box_px"], os.path.join(seg_dir, rec["crop_file"]))
            print(f"   [add] {it.get('stem')}: sam2={score:.2f} kept {after}px "
                  f"(-{lost:.0%} to objects in front) → {'ok' if rec['ok'] else 'EMPTY'}")
            results.append(rec)
    json.dump({"items": results}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
