"""
recover_missing.py — add what the finished scene lacks, through each domain's
own stages (the check_missing stage's recovery round).

check_missing compares the finished render with the photo and lists absent
objects, each with a domain (furniture / wall / ceiling / decoration), a pixel
box and a description.  This module turns that list into scene objects:

  furniture, wall, ceiling
      1. SAM2 cuts the object out of the photo from the VLM box (mask kept
         exclusive of the existing masks: the smaller object keeps a shared
         pixel).  The segment is APPENDED to <domain>/segment_results.json with
         the next free index; existing segments are never renumbered, because
         every per-object cache (inpaint_NN_<type>.png, objects/inpaint_NN_*.glb,
         front_cache, material sidecars) is keyed by index + type.
      2. That domain's remaining stages run for the new segment(s) only
         (SCENEWEAVE_ONLY_SEGMENTS, see object_placement/only_segments.py):
         furniture  inpaint → placement analysis (not for floor coverings) →
                    object generation → placement of the NEW pieces only, the
                    existing ones kept fixed (their placements are merged back
                    and the new piece is pushed out of any piece it intersects;
                    a floor covering takes the rug path: flat textured quad) →
                    materials (new GLBs only) + scene re-bake
         wall       inpaint → rectify → generation → materials (new only) →
                    wall placement (re-places EVERY wall object: that stage has
                    no keep-fixed mode) → furniture scene re-bake (its base mesh
                    holds the wall objects)
         ceiling    inpaint → generation → materials (new only) → ceiling
                    placement (all fixtures; cheap and per-fixture)
  decoration
      the existing placer (place_missing_items.run, given the detected items
      and their boxes) builds and places the objects; its placements are then
      merged into decorations/placements/decoration_placements.json, which is
      what the decoration re-bake and the assembly read.

  then what depends on the change:
      the furniture analysis is re-asked for the whole scene, but only the new
          pieces' entries are kept: the existing pieces keep the entries they
          were placed by (keep_existing_analysis);
      the decoration placer's per-process scene caches are dropped once the
          furniture scene is re-baked (drop_scene_caches);
      decorations are re-placed only when one is affected: its base rests on
          a new piece (it is given that piece as its support), its support was
          re-placed, or the wall objects changed;
      always → decoration re-bake + re-render (no material re-estimation),
          ceiling composite, lighting (+ Blender render), assemble_scene.

  existing objects the audit could not see
      an item whose box matches an EXISTING furniture / wall segment is not
      added again (that would duplicate it).  placement_check decides from the
      scene geometry whether that object is misplaced (its placed box projects
      away from where the photo shows it, or it is hidden in the render while
      the photo shows it) or placed right and merely hidden.  A misplaced piece
      is placed again by the placement stage for its index only, every other
      piece fixed, with its existing GLB/inpainting (wall objects: the wall
      placement stage, which re-places all wall objects); a re-placement that
      does not bring it closer to the photo is undone.  Summary "re_placed";
      SCENEWEAVE_MISSING_REPLACE=0 turns it off.

Never fatal: everything the round may change is snapshotted first; any
exception restores the snapshot, so the scene stays as it was.  Segments that
were appended but could not be placed are removed again (by index, nothing
renumbered).
"""
from __future__ import annotations

import json
import os
import shutil
import traceback
from pathlib import Path

from object_placement import only_segments
from object_placement.object_traits import norm, trait

DOMAIN_DIR = {"furniture": "furniture", "wall": "wall_mounted",
              "ceiling": "ceiling", "decoration": "decorations"}
_IDX_KEY = {"furniture": "index", "wall": "index", "ceiling": "index",
            "decoration": "seg_index"}
DUP_IOU = 0.5


def min_confidence() -> float:
    try:
        return float(os.environ.get("SCENEWEAVE_MISSING_MIN_CONF", "0.6"))
    except ValueError:
        return 0.6


def _log(msg: str) -> None:
    print(f"[recover] {msg}", flush=True)


# ── small JSON helpers ───────────────────────────────────────────────────────

def _read_json(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def write_json_atomic(p: Path, data) -> None:
    """Write the whole file next to the target, then replace it in one step."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp_recover")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, p)


def box_iou(a, b) -> float:
    try:
        ax0, ay0, ax1, ay1 = (float(v) for v in a)
        bx0, by0, bx1, by1 = (float(v) for v in b)
    except Exception:
        return 0.0
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def contract_path(out_dir: Path, domain: str) -> Path:
    return Path(out_dir) / DOMAIN_DIR[domain] / "segment_results.json"


def existing_segments(out_dir: Path) -> "list[tuple[str, dict]]":
    out = []
    for dom in DOMAIN_DIR:
        data = _read_json(contract_path(out_dir, dom), {}) or {}
        for s in data.get("segments", []) if isinstance(data, dict) else []:
            out.append((dom, s))
    return out


# ── 1. routing ───────────────────────────────────────────────────────────────

def item_domain(item: dict) -> str:
    """Owning domain: the VLM's answer, except that anything lying flat on the
    floor is a floor covering of the furniture domain (the rug path)."""
    t = item.get("type", "")
    if trait(t, "floor_covering"):
        return "furniture"
    d = str(item.get("domain", "")).strip().lower()
    if d in DOMAIN_DIR:
        return d
    from object_placement.missing_items.place_missing_items import _type_domain
    d = _type_domain(t, "furniture")
    return d if d in DOMAIN_DIR else "furniture"


def route(found: "list[dict]", out_dir: Path, min_conf: "float | None" = None
          ) -> "tuple[dict[str, list[dict]], list[dict]]":
    """Split the detected items by domain; drop the ones not worth recovering.

    Dropped: confidence below the threshold; no usable box (a non-decoration
    object is cut out from its box, there is no detector fallback); and items
    whose box matches an object that IS segmented (IoU >= 0.5) — that object
    exists in the contract but was not visible in the render (hidden or
    misplaced): adding it again would duplicate it.
    """
    min_conf = min_confidence() if min_conf is None else float(min_conf)
    plan: dict[str, list[dict]] = {}
    skipped: list[dict] = []
    segs = existing_segments(out_dir)
    taken: list[list[int]] = []
    for it in found or []:
        it = dict(it)
        dom = item_domain(it)
        it["domain"] = dom
        conf = float(it.get("confidence", 0.0) or 0.0)
        box = it.get("box_px")
        why = None
        if conf < min_conf:
            why = f"confidence {conf:.2f} < {min_conf:.2f}"
        elif not box and dom != "decoration":
            why = "no usable box"
        else:
            if box:
                best = max(((box_iou(box, s.get("box_px")), d, s) for d, s in segs
                            if s.get("box_px")), key=lambda x: x[0], default=None)
                if best and best[0] >= DUP_IOU:
                    s = best[2]
                    # which object it is, so the round can check that object's
                    # placement (re-place it when it is misplaced)
                    it["existing"] = {"domain": best[1], "index": s.get(_IDX_KEY[best[1]]),
                                      "type": s.get("type"), "iou": round(best[0], 3)}
                    why = (f"already segmented as {best[1]} #{s.get(_IDX_KEY[best[1]])} "
                           f"'{s.get('label') or s.get('phrase') or s.get('type')}' "
                           f"(box IoU {best[0]:.2f}): present in the scene but not visible "
                           f"in the render — a placement problem, not re-added")
                elif any(box_iou(box, t) >= DUP_IOU for t in taken):
                    why = "same box as another missing item"
        if why:
            skipped.append({**it, "reason": why})
            _log(f"skip '{it.get('type')}' ({dom}): {why}")
            continue
        if box:
            taken.append(box)
        plan.setdefault(dom, []).append(it)
    return plan, skipped


# ── 2. contract edits (append only, never renumber) ──────────────────────────

def next_index(segments: "list[dict]", key: str = "index") -> int:
    idx = [int(s[key]) for s in segments if isinstance(s.get(key), (int, float))]
    return (max(idx) + 1) if idx else 0


def append_segments(path: Path, new_segs: "list[dict]", key: str = "index") -> "list[int]":
    """Append segments to a contract; existing entries (and their indices) are
    left exactly as they are.  A new segment whose index is already used gets
    the next free one."""
    data = _read_json(path, None)
    if not isinstance(data, dict):
        data = {"detected_types": [], "segments": []}
    segs = data.setdefault("segments", [])
    used = {int(s[key]) for s in segs if isinstance(s.get(key), (int, float))}
    added = []
    for s in new_segs:
        s = dict(s)
        if s.get(key) is None or int(s[key]) in used:
            s[key] = (max(used) + 1) if used else 0
        used.add(int(s[key]))
        segs.append(s)
        added.append(int(s[key]))
        t = s.get("type") or s.get("phrase")
        if t is not None:
            data.setdefault("detected_types", []).append(t)
    write_json_atomic(path, data)
    return added


def remove_segments(path: Path, indices, key: str = "index") -> None:
    """Drop the given (recovery-appended) segments; the rest keep their indices."""
    drop = {int(i) for i in indices}
    data = _read_json(path, None)
    if not isinstance(data, dict) or not drop:
        return
    data["segments"] = [s for s in data.get("segments", [])
                        if not (isinstance(s.get(key), (int, float)) and int(s[key]) in drop)]
    write_json_atomic(path, data)


def _segmentation_image(out_dir: Path, ref_photo) -> Path:
    """The image the scene was segmented from (masks must share its pixels)."""
    sb = _read_json(Path(out_dir) / "scene_segmentation" / "scene_boxes.json", {}) or {}
    p = sb.get("image")
    if p and Path(p).exists():
        return Path(p)
    return Path(ref_photo)


def _scale_box(box, src_size, dst_size):
    if not src_size or not dst_size or tuple(src_size) == tuple(dst_size):
        return [int(round(v)) for v in box]
    sx = dst_size[0] / float(src_size[0]); sy = dst_size[1] / float(src_size[1])
    return [int(round(box[0] * sx)), int(round(box[1] * sy)),
            int(round(box[2] * sx)), int(round(box[3] * sy))]


def _image_size(p) -> "tuple[int, int] | None":
    try:
        from PIL import Image
        with Image.open(p) as im:
            return im.size
    except Exception:
        return None


def segment_new(out_dir: Path, ref_photo, domain: str, items: "list[dict]",
                runner=None) -> "list[int]":
    """Cut the items out of the photo with SAM2 and append them to the domain's
    contract.  Returns the new indices (only objects that got a mask)."""
    out_dir = Path(out_dir).resolve()
    if runner is None:
        from object_placement.segmentation_la_sam2 import run_add_segments as runner
    cpath = contract_path(out_dir, domain)
    data = _read_json(cpath, {}) or {}
    segs = data.get("segments", []) if isinstance(data, dict) else []
    key = _IDX_KEY[domain]
    start = next_index(segs, key)
    seg_dir = out_dir / DOMAIN_DIR[domain] / "segmented"
    img = _segmentation_image(out_dir, ref_photo)
    src_size, dst_size = _image_size(ref_photo), _image_size(img)
    # every existing mask of every domain: the new mask must not take an
    # object-in-front's pixels
    excl = []
    for dom, s in existing_segments(out_dir):
        mf = s.get("mask_file")
        if mf:
            mp = out_dir / DOMAIN_DIR[dom] / "segmented" / mf
            if mp.exists():
                excl.append(str(mp))
    req_items, planned = [], []
    for k, it in enumerate(items):
        idx = start + k
        typ = norm(it.get("type")) or "object"
        box = _scale_box(it["box_px"], src_size, dst_size)
        stem = f"segment_{idx:02d}_{typ}"
        req_items.append({"key": idx, "box_px": box, "type": typ, "seg_dir": str(seg_dir),
                          "stem": stem, "crop": domain == "furniture", "exclude_masks": excl})
        planned.append((idx, typ, box, it))
    work = out_dir / "_missing_recovery"
    work.mkdir(parents=True, exist_ok=True)
    req_p, res_p = work / f"add_{domain}_request.json", work / f"add_{domain}_result.json"
    write_json_atomic(req_p, {"image": str(img), "items": req_items})
    if res_p.exists():
        res_p.unlink()
    runner(req_p, res_p)
    res = {r.get("key"): r for r in (_read_json(res_p, {}) or {}).get("items", [])}
    new_segs = []
    for idx, typ, box, it in planned:
        r = res.get(idx) or {}
        if not r.get("ok"):
            _log(f"{domain}: SAM2 found no mask for '{it.get('type')}' in {box} — skipped")
            continue
        seg = {"index": idx, "type": typ, "phrase": it.get("type"), "label": it.get("type"),
               "gdino_score": 1.0, "sam_score": r.get("sam_score"),
               "sam2_score": r.get("sam_score"), "coverage": r.get("coverage"),
               "box_px": box, "verify_verdict": "check_missing",
               "mask_file": r["mask_file"], "canvas_file": r["canvas_file"],
               "source": "check_missing", "description": it.get("description", ""),
               "missing_confidence": it.get("confidence")}
        if r.get("crop_file"):
            seg["crop_file"] = r["crop_file"]
        new_segs.append(seg)
    if not new_segs:
        return []
    added = append_segments(cpath, new_segs, key="index")
    _log(f"{domain}: appended segment(s) {added} to {cpath.relative_to(out_dir)}")
    return added


# ── 3. snapshot / rollback ───────────────────────────────────────────────────

_SNAP_FLAT = ["", "furniture", "wall_mounted", "wall_mounted/placements", "ceiling",
              "decorations", "decorations/placements", "lightings"]
_SNAP_TREE = ["lightings/objects"]


class Snapshot:
    """Copies of every file this round may rewrite, to put back on failure."""

    def __init__(self, out_dir: Path):
        self.out = Path(out_dir)
        self.dir = self.out / "_missing_recovery" / "snapshot"
        self.flat: dict[str, set[str]] = {}

    def take(self) -> "Snapshot":
        if self.dir.exists():
            shutil.rmtree(self.dir)
        for rel in _SNAP_FLAT:
            src = self.out / rel
            names = set()
            if src.is_dir():
                dst = self.dir / "flat" / (rel or "_root")
                dst.mkdir(parents=True, exist_ok=True)
                for f in src.iterdir():
                    if f.is_file():
                        shutil.copy2(f, dst / f.name)
                        names.add(f.name)
            self.flat[rel] = names
        for rel in _SNAP_TREE:
            src = self.out / rel
            if src.is_dir():
                shutil.copytree(src, self.dir / "tree" / rel)
        return self

    def restore(self) -> None:
        for rel, names in self.flat.items():
            d = self.out / rel
            if not d.is_dir():
                continue
            for f in d.iterdir():                 # files this round created
                if f.is_file() and f.name not in names:
                    f.unlink()
            src = self.dir / "flat" / (rel or "_root")
            for n in names:
                shutil.copy2(src / n, d / n)
        for rel in _SNAP_TREE:
            d, src = self.out / rel, self.dir / "tree" / rel
            if d.exists():
                shutil.rmtree(d)
            if src.exists():
                shutil.copytree(src, d)

    def restore_files(self, rel_dir: str, names) -> None:
        """Put back single files of one snapshotted folder (an undo of one step
        inside the round; the rest of the round's changes stay)."""
        src = self.dir / "flat" / (rel_dir or "_root")
        for n in names:
            if n in self.flat.get(rel_dir, set()):
                shutil.copy2(src / n, self.out / rel_dir / n)

    def discard(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


# ── 4. furniture: place only the new pieces, the rest fixed ──────────────────

def _room_dims(out_dir: Path) -> "tuple[float, float] | None":
    w = Path(out_dir) / "walls.obj"
    if not w.exists():
        return None
    xs, zs = [], []
    for line in open(w):
        if line.startswith("v "):
            p = line.split()
            xs.append(float(p[1])); zs.append(float(p[3]))
    return (max(xs), max(zs)) if xs else None


def resolve_against_fixed(new: "list[dict]", fixed: "list[dict]",
                          room_w: "float | None" = None, room_d: "float | None" = None,
                          margin: float = 0.04, passes: int = 3) -> "list[dict]":
    """Push each new floor piece out of the existing ones (which never move).
    Footprints and the separation vector come from geometry_audit; a wall-flush
    new piece only slides along its wall.  Returns the moves made."""
    from object_placement import geometry_audit as ga
    moves = []
    solid = lambda o: (not o.get("is_carpet") and o.get("on_top_of") is None
                       and ga.footprint(o) is not None)
    others = [o for o in fixed if solid(o)]
    for o in [n for n in new if solid(n)]:
        for _ in range(passes):
            moved = False
            for f in others:
                fa, fb = ga.footprint(o), ga.footprint(f)
                if ga._overlap_area(fa, fb) <= ga._OVERLAP_TOL_M2:
                    continue
                res = ga._mtv(fa, fb)
                if res is None:
                    continue
                axis, depth = res
                push = axis * (depth + margin)
                pin = ga._wall_axis(o)
                if pin is not None:
                    push[pin] = 0.0
                    if abs(push[1 - pin]) < 1e-4:
                        continue
                p = o["position_m"]
                before = (float(p[0]), float(p[2]))
                nx, nz = before[0] + float(push[0]), before[1] + float(push[1])
                if room_w is not None:
                    nx = min(max(nx, 0.0), float(room_w))
                if room_d is not None:
                    nz = min(max(nz, 0.0), float(room_d))
                p[0], p[2] = nx, nz
                if (nx, nz) != before:
                    moved = True
                    moves.append({"index": o.get("index"), "away_from": f.get("index"),
                                  "from_xz": before, "to_xz": (nx, nz)})
                    _log(f"furniture #{o.get('index')} {o.get('type')}: pushed out of "
                         f"#{f.get('index')} {f.get('type')} ({depth * 100:.0f} cm) → "
                         f"({nx:.2f},{nz:.2f})")
            if not moved:
                break
        others.append(o)          # a later new piece must avoid this one too
    return moves


def _default_place_furniture(out_dir, only_indices, carpet_only, use_vlm, base_image_path):
    from object_placement.furniture.place_furniture_vggt import run as run_place
    run_place(output_dir=out_dir, only_indices=only_indices, carpet_only=carpet_only,
              use_vlm=use_vlm, base_image_path=base_image_path)


def _default_rebake_furniture(out_dir, placements, base_image_path=None):
    """scene_with_furniture.glb + furniture render from a placement list (no placement)."""
    from object_placement.furniture.object_placement import cap_camera_resolution
    from object_placement.furniture.place_furniture_vggt import (
        render_furniture, render_furniture_pyrender, save_placed_geometry)
    out_dir = Path(out_dir)
    save_placed_geometry(out_dir, placements)
    cp = out_dir / "camera_vggt.json"
    cam = cap_camera_resolution(json.loads((cp if cp.exists() else out_dir / "camera.json").read_text()))
    if render_furniture_pyrender(out_dir, cam, placements=placements,
                                 base_image_path=base_image_path) is None:
        render_furniture(out_dir, placements, cam, base_image_path=base_image_path)


def place_new_furniture(out_dir: Path, new_indices, *, use_vlm: bool = True,
                        base_image_path=None, place_fn=None, rebake_fn=None) -> "list[int]":
    """Place only the new furniture segments; every existing placement is kept
    exactly as it was.  The placement stage is run for the new indices (floor
    coverings are always laid by it as flat quads), its output is merged back
    over the saved placements, the new pieces are pushed out of fixed ones,
    and the furniture scene + render are rebuilt from the merged list."""
    out_dir = Path(out_dir)
    place_fn = place_fn or _default_place_furniture
    rebake_fn = rebake_fn or _default_rebake_furniture
    fp = out_dir / "furniture" / "furniture_placements.json"
    existing = _read_json(fp, []) or []
    new = {int(i) for i in new_indices}
    segs = {int(s["index"]): s for s in
            (_read_json(contract_path(out_dir, "furniture"), {}) or {}).get("segments", [])}
    solid = sorted(i for i in new if not trait(segs.get(i, {}).get("type", ""), "floor_covering"))
    place_fn(out_dir, solid, not solid, use_vlm, base_image_path)
    produced = _read_json(fp, []) or []
    new_entries = [e for e in produced if isinstance(e.get("index"), int) and e["index"] in new]
    kept = [e for e in existing if e.get("index") not in new]
    if not new_entries:
        write_json_atomic(fp, existing)      # the placement run rewrote it: put it back
        _log(f"furniture: placement produced none of {sorted(new)}")
        return []
    dims = _room_dims(out_dir) or (None, None)
    resolve_against_fixed(new_entries, kept, dims[0], dims[1])
    carpets = [e for e in new_entries if e.get("is_carpet")]
    merged = carpets + kept + [e for e in new_entries if not e.get("is_carpet")]
    write_json_atomic(fp, merged)
    rebake_fn(out_dir, merged, base_image_path)
    placed = sorted(e["index"] for e in new_entries)
    _log(f"furniture: placed {placed} with {len(kept)} existing piece(s) kept fixed")
    return placed


# ── 4b. existing objects the audit could not see: re-place the misplaced ones ─
#
# An item whose box matches an existing segment is not added again (it would
# duplicate the object).  It is in the scene, but the VLM could not see it in
# the render: either it stands somewhere else than the photo shows it, or it
# is hidden behind something.  placement_check decides which from the scene
# geometry; a misplaced piece is placed again by its own placement stage, for
# that index only, every other piece fixed, keeping its GLB and inpainting.

REPLACE_DOMAINS = ("furniture", "wall")


def replace_enabled() -> bool:
    return os.environ.get("SCENEWEAVE_MISSING_REPLACE", "1").strip().lower() not in (
        "0", "off", "no", "false")


def _default_assess(out_dir, domain, index, box):
    from object_placement.missing_items import placement_check
    return placement_check.assess(out_dir, domain, index, box)


def check_existing(out_dir: Path, ref_photo, skipped: "list[dict]", assess_fn=None
                   ) -> "list[dict]":
    """Placement check for every skipped item that matched an existing furniture
    or wall object.  The verdict is attached to the skipped item
    ("placement_check"); returns the checks of the objects to re-place
    (misplaced, or segmented but never placed), one per object."""
    assess_fn = assess_fn or _default_assess
    out_dir = Path(out_dir)
    img = _segmentation_image(out_dir, ref_photo)
    src_size, dst_size = _image_size(ref_photo), _image_size(img)
    todo, seen = [], set()
    for it in skipped or []:
        ex = it.get("existing") or {}
        dom, idx = ex.get("domain"), ex.get("index")
        if dom not in REPLACE_DOMAINS or not isinstance(idx, (int, float)):
            continue
        idx = int(idx)
        box = _scale_box(it["box_px"], src_size, dst_size) if it.get("box_px") else None
        try:
            chk = assess_fn(out_dir, dom, idx, box)
        except Exception as e:          # advice only: never stops the round
            chk = {"verdict": "unknown", "reason": f"check failed: {type(e).__name__}: {e}"}
        chk = {**chk, "domain": dom, "index": idx}
        it["placement_check"] = chk
        _log(f"'{it.get('type')}' = {dom} #{idx} {ex.get('type')}: {chk.get('verdict')} — "
             f"{chk.get('reason')}")
        if chk.get("verdict") in ("misplaced", "not_placed") and (dom, idx) not in seen:
            seen.add((dom, idx))
            todo.append(chk)
    return todo


def _improved(before: dict, after: dict) -> bool:
    """Did the re-placement bring the object to where the photo shows it?"""
    if after.get("verdict") in ("visible", "occluded"):
        return True
    if before.get("verdict") == "not_placed":
        return after.get("verdict") not in ("not_placed", None)
    b, a = before.get("cover"), after.get("cover")
    if b is not None and a is not None and a > b + 0.05:
        return True
    b, a = before.get("render_visible"), after.get("render_visible")
    return b is not None and a is not None and a > b + 0.05


def replace_furniture(out_dir: Path, checks: "list[dict]", *, use_vlm: bool = True,
                      base_image_path=None, place_fn=None, rebake_fn=None,
                      assess_fn=None) -> "list[dict]":
    """Place the misplaced pieces again — the placement stage for their indices
    only, every other piece fixed (place_new_furniture: merge + push out of the
    fixed pieces + re-bake).  A piece the new placement does not bring closer to
    the photo keeps its old placement.  Returns one record per piece."""
    out_dir = Path(out_dir)
    assess_fn = assess_fn or _default_assess
    rebake = rebake_fn or _default_rebake_furniture
    fp = out_dir / "furniture" / "furniture_placements.json"
    old = {e.get("index"): e for e in (_read_json(fp, []) or [])}
    idxs = sorted({int(c["index"]) for c in checks})
    with only_segments.scoped({"furniture": idxs}):
        placed = place_new_furniture(out_dir, idxs, use_vlm=use_vlm,
                                     base_image_path=base_image_path,
                                     place_fn=place_fn, rebake_fn=rebake_fn)
    cur = _read_json(fp, []) or []
    by_idx = {e.get("index"): e for e in cur}
    out, keep_old = [], set()
    for c in checks:
        i = int(c["index"])
        rec = {"domain": "furniture", "index": i, "type": c.get("type"),
               "before": c.get("reason"), "from_m": (old.get(i) or {}).get("position_m")}
        if i not in placed:
            keep_old.add(i)
            out.append({**rec, "status": "placement produced nothing — kept as it was"})
            continue
        after = assess_fn(out_dir, "furniture", i, c.get("photo_box"))
        rec.update({"to_m": by_idx[i].get("position_m"), "after": after.get("reason"),
                    "after_verdict": after.get("verdict")})
        if i in old and not _improved(c, after):
            keep_old.add(i)
            out.append({**rec, "status": "not closer to the photo — kept the old placement"})
        else:
            out.append({**rec, "status": "re-placed"})
    if keep_old and placed:
        # place_new_furniture dropped the old entries of every index it was given
        restored = [e for e in cur if e.get("index") not in keep_old]
        restored += [old[i] for i in sorted(keep_old) if i in old]
        write_json_atomic(fp, restored)
        rebake(out_dir, restored, base_image_path)
    for r in out:
        _log(f"furniture #{r['index']} {r.get('type')}: {r['status']}"
             + (f" ({r.get('from_m')} → {r.get('to_m')}; now: {r.get('after')})"
                if r.get("to_m") is not None else ""))
    return out


def replace_wall(out_dir: Path, checks: "list[dict]", run_stage, snap: "Snapshot | None", *,
                 rebake_fn=None, base_image_path=None, assess_fn=None) -> "list[dict]":
    """Wall placement has no keep-fixed mode: the stage re-places every wall
    object (as for a new wall object).  If none of the misplaced ones comes
    closer to the photo, the wall placements are put back as they were (only
    when `snap` is given: with a wall object added in the same round the
    snapshot predates it, so the stage's result is kept)."""
    out_dir = Path(out_dir)
    assess_fn = assess_fn or _default_assess
    run_stage("wall_mounted_placement")
    afters = {int(c["index"]): assess_fn(out_dir, "wall", int(c["index"]), c.get("photo_box"))
              for c in checks}
    good = {i for i, a in afters.items()
            if _improved(next(c for c in checks if int(c["index"]) == i), a)}
    out = []
    for c in checks:
        i = int(c["index"])
        out.append({"domain": "wall", "index": i, "type": c.get("type"),
                    "before": c.get("reason"), "after": afters[i].get("reason"),
                    "status": "re-placed" if i in good else
                    ("not closer to the photo — wall placements put back"
                     if not good and snap is not None
                     else "not closer to the photo (the stage re-places all wall objects)")})
    if not good and snap is not None:
        rel = "wall_mounted/placements"
        snap.restore_files(rel, snap.flat.get(rel, set()))
    fp = out_dir / "furniture" / "furniture_placements.json"
    if fp.exists():
        # the furniture scene's base mesh holds the wall objects
        (rebake_fn or _default_rebake_furniture)(out_dir, _read_json(fp, []) or [], base_image_path)
    for r in out:
        _log(f"wall #{r['index']} {r.get('type')}: {r['status']}")
    return out


# ── 5. decorations ───────────────────────────────────────────────────────────

def _mask_contains(mask_path: Path, x: float, y: float) -> bool:
    try:
        from PIL import Image
        import numpy as np
        a = np.asarray(Image.open(mask_path))
        m = a[..., 3] > 127 if a.ndim == 3 and a.shape[2] == 4 else (
            a.max(axis=2) > 127 if a.ndim == 3 else a > 127)
        xi = min(max(int(x), 0), m.shape[1] - 1); yi = min(max(int(y), 0), m.shape[0] - 1)
        return bool(m[yi, xi])
    except Exception:
        return False


def _rests_on(mask_path: Path, box) -> bool:
    """Does the decoration in `box` stand on the object of this mask?  Its
    support shows at the bottom of its box or just below it: the mask of an
    object added afterwards excludes every existing mask, the decoration's own
    included, so the support's pixels around the base are what is left."""
    x = (box[0] + box[2]) / 2.0
    h = max(float(box[3] - box[1]), 1.0)
    return any(_mask_contains(mask_path, x, y)
               for y in (box[3] - 0.05 * h, box[3] + max(2.0, 0.05 * h)))


def reassign_decoration_supports(out_dir: Path, new_furniture: "list[int]") -> "list[int]":
    """A decoration whose base rests on a newly added piece of furniture gets
    that piece as its support — when it has no support, or when its base is not
    on the support it was given (it was hosted elsewhere because the piece it
    stands on was missing).  A decoration whose base is on its own support is
    never touched."""
    out_dir = Path(out_dir)
    seg_dir = out_dir / "furniture" / "segmented"
    fsegs = {int(s["index"]): s for s in
             (_read_json(contract_path(out_dir, "furniture"), {}) or {}).get("segments", [])}
    new_set = {int(i) for i in new_furniture}
    hosts = [fsegs[i] for i in new_furniture if i in fsegs
             and not trait(fsegs[i].get("type", ""), "floor_covering") and fsegs[i].get("mask_file")]
    dp = contract_path(out_dir, "decoration")
    data = _read_json(dp, None)
    if not hosts or not isinstance(data, dict):
        return []
    changed = []
    for d in data.get("segments", []):
        b = d.get("box_px")
        if not b:
            continue
        cur = d.get("furniture_index")
        if cur is not None:
            try:
                cur_i = int(cur)
            except (TypeError, ValueError):
                cur_i = None
            if cur_i in new_set:
                continue
            cur_seg = fsegs.get(cur_i) if cur_i is not None else None
            if (cur_seg and cur_seg.get("mask_file")
                    and _rests_on(seg_dir / cur_seg["mask_file"], b)):
                continue        # stands on the support it has
            if cur_seg is None or not cur_seg.get("mask_file"):
                continue        # no evidence against its support
        for h in hosts:
            if _rests_on(seg_dir / h["mask_file"], b):
                d["furniture_index"] = h["index"]; d["furniture_type"] = h["type"]
                changed.append(d.get("seg_index"))
                _log(f"decoration #{d.get('seg_index')} '{d.get('phrase')}' now rests on "
                     f"new furniture #{h['index']} {h['type']}"
                     + (f" (was on #{cur})" if cur is not None else ""))
                break
    if changed:
        write_json_atomic(dp, data)
    return changed


def decorations_on(out_dir: Path, furniture_indices) -> "list[int]":
    """Decorations whose support is one of these furniture pieces."""
    want = {int(i) for i in furniture_indices}
    out = []
    for d in (_read_json(contract_path(out_dir, "decoration"), {}) or {}).get("segments", []):
        try:
            if d.get("furniture_index") is not None and int(d["furniture_index"]) in want:
                out.append(d.get("seg_index"))
        except (TypeError, ValueError):
            pass
    return out


def drop_scene_caches() -> None:
    """Forget what the decoration placer and renderer cached about the scene.

    They cache the furniture scene (raycast mesh, support parts, the furniture
    z-buffer that hides decorations behind furniture, the VGGT relation map)
    by scene folder for the life of the process.  A recovery round runs in the
    process that built the scene: once it re-bakes the furniture scene, those
    caches still describe the old one — new furniture neither supports nor
    occludes anything in the decoration renders — and they keep the old
    meshes in memory.  Only modules already loaded are touched."""
    import sys
    for name in ("object_placement.decorations.place_decorations",):
        mod = sys.modules.get(name)
        if mod is None:
            continue
        for attr, val in list(vars(mod).items()):
            if attr.startswith("_") and attr.endswith("_CACHE") and isinstance(val, dict):
                val.clear()


# ── 5b. furniture analysis: the existing pieces keep the answers they were placed by ─

_HARD_DEPS = ("on_top_of",)
_SOFT_DEPS = ("in_front_of", "behind", "facing_toward")


def _deps(e: dict, keys) -> "list[int]":
    out = []
    for k in keys:
        v = e.get(k)
        if v is None:
            continue
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            pass
    return out


def order_new_entries(entries: "list[dict]", fixed) -> "list[dict]":
    """Order the new pieces so each comes after the pieces it refers to.  The
    existing pieces are already in place.  When the relations form a cycle the
    side relations (in front of, behind, facing) give way first: what an
    object stands on is always placed before it unless the supports themselves
    form a cycle.  Otherwise the given order is kept."""
    placed = {int(i) for i in fixed}
    known = placed | {int(e["index"]) for e in entries if isinstance(e.get("index"), int)}
    pending, out = list(entries), []
    while pending:
        pick = None
        for keys in (_HARD_DEPS + _SOFT_DEPS, _HARD_DEPS, ()):
            pick = next((e for e in pending
                         if all(d in placed for d in _deps(e, keys) if d in known)), None)
            if pick is not None:
                break
        pending.remove(pick)
        out.append(pick)
        if isinstance(pick.get("index"), int):
            placed.add(pick["index"])
    return out


def keep_existing_analysis(out_dir: Path, before, new_indices) -> bool:
    """The analysis stage asks the VLM about the whole scene again.  Only its
    answers for the NEW pieces are wanted: the existing pieces keep the entries
    they were placed by (a fresh answer can contradict them — a plant on the
    table instead of beside it — and the new order then breaks their support
    relations for every later run).  The new pieces follow, ordered by their
    relations.  Returns whether the file was rewritten."""
    fp = Path(out_dir) / "furniture" / "placement_analysis.json"
    cur = _read_json(fp, None)
    if not isinstance(before, dict) or not isinstance(cur, dict):
        return False
    new = {int(i) for i in new_indices}
    old_entries = [e for e in before.get("placement_order", []) or []
                   if e.get("index") not in new]
    fresh = [e for e in cur.get("placement_order", []) or [] if e.get("index") in new]
    fixed = [e["index"] for e in old_entries if isinstance(e.get("index"), int)]
    merged = dict(before)
    merged["placement_order"] = old_entries + order_new_entries(fresh, fixed)
    write_json_atomic(fp, merged)
    return True


MISSING_SEG_BASE = 1000


def merge_missing_decorations(out_dir: Path, entries: "list[dict]") -> int:
    """Put the missing-item placer's results into decoration_placements.json (what
    the decoration re-bake and the assembly read).  Earlier merged items are
    replaced, the stage's own decorations are kept as they are."""
    dp = Path(out_dir) / "decorations" / "placements" / "decoration_placements.json"
    cur = _read_json(dp, []) or []
    cur = [p for p in cur if not p.get("is_missing_item")]
    add = []
    for k, e in enumerate(entries):
        if not e.get("glb_path") or "position_m" not in e:
            continue
        e = dict(e)
        e["is_missing_item"] = True
        e["seg_index"] = MISSING_SEG_BASE + k
        e.setdefault("phrase", e.get("type", "decoration"))
        add.append(e)
    write_json_atomic(dp, cur + add)
    return len(add)


def _default_decoration_placer(out_dir, specs):
    from object_placement.missing_items import place_missing_items as pmi
    mp = Path(out_dir) / "missing_items_placements.json"
    if mp.exists():
        mp.unlink()
    pmi.run(output_dir=out_dir, missing_specs=specs)
    return _read_json(mp, []) or []


# ── 6. the round ─────────────────────────────────────────────────────────────

def _stage(stage_fns: dict, name: str, out_dir: "Path | None" = None,
           requires: "dict | None" = None) -> bool:
    fn = stage_fns.get(name)
    if fn is None:
        raise RuntimeError(f"stage '{name}' not available")
    missing = [r for r in (requires or {}).get(name, [])
               if out_dir is not None and not (Path(out_dir) / r).exists()]
    if missing:
        # same rule as the pipeline: a stage whose input was never made is skipped
        _log(f"skipping {name} — missing {', '.join(missing)}")
        return False
    print("\n" + "─" * 70 + f"\n  [recover] {name.upper()}\n" + "─" * 70, flush=True)
    os.environ["SCENEWEAVE_STAGE"] = name
    fn()
    return True


def _placed_wall(out_dir: Path, idxs) -> "list[int]":
    pl = _read_json(Path(out_dir) / "wall_mounted" / "placements" / "object_placements.json", []) or []
    have = {p.get("segment_index") for p in pl}
    return [i for i in idxs if i in have]


def _placed_ceiling(out_dir: Path, idxs) -> "list[int]":
    segs = (_read_json(contract_path(out_dir, "ceiling"), {}) or {}).get("segments", [])
    have = {s.get("index") for s in segs if s.get("placement")}
    return [i for i in idxs if i in have]


def recover(out_dir, ref_photo, found: "list[dict]", stage_fns: dict, *,
            use_vlm: bool = True, base_render=None, min_conf: "float | None" = None,
            requires: "dict | None" = None, segment_fn=None, place_furniture_fn=None, rebake_furniture_fn=None,
            decoration_placer_fn=None, assess_fn=None,
            replace_misplaced: "bool | None" = None) -> dict:
    """One recovery round.  Never raises; returns a summary (also written to
    <out>/_missing_recovery/summary.json).

    Besides adding what is missing, an item that matches an EXISTING furniture
    or wall object is checked (placement_check): a misplaced object is placed
    again (summary "re_placed"), one that is placed right but hidden is left
    and reported (its skipped entry's "placement_check").
    replace_misplaced=None follows SCENEWEAVE_MISSING_REPLACE (default on)."""
    out_dir = Path(out_dir).resolve()
    segment_fn = segment_fn or segment_new
    decoration_placer_fn = decoration_placer_fn or _default_decoration_placer
    summary = {"recovered": [], "skipped": [], "failed": [], "rolled_back": False,
               "stages_rerun": [], "re_placed": []}
    try:
        plan, summary["skipped"] = route(found, out_dir, min_conf)
    except Exception as e:
        summary["failed"].append({"step": "route", "error": f"{type(e).__name__}: {e}"})
        _log(f"routing failed ({e}) — nothing recovered")
        return summary
    do_replace = replace_enabled() if replace_misplaced is None else bool(replace_misplaced)
    to_replace: list[dict] = []
    if do_replace:
        try:
            to_replace = check_existing(out_dir, ref_photo, summary["skipped"], assess_fn)
        except Exception as e:          # the check is advice: the round goes on without it
            summary["failed"].append({"step": "placement_check",
                                      "error": f"{type(e).__name__}: {e}"})
            to_replace = []
    if not plan and not to_replace:
        _log("nothing to recover")
        try:
            write_json_atomic(out_dir / "_missing_recovery" / "summary.json", summary)
        except Exception:
            pass
        return summary
    _log("plan: " + ", ".join(f"{d}: {[i['type'] for i in v]}" for d, v in plan.items())
         + (("; re-place: " + ", ".join(f"{c['domain']} #{c['index']} {c.get('type')}"
                                        for c in to_replace)) if to_replace else ""))

    def run(name):
        if _stage(stage_fns, name, out_dir, requires):
            summary["stages_rerun"].append(name)

    snap = None
    try:
        snap = Snapshot(out_dir).take()
        new_solid_furniture: list[int] = []
        changed: set[str] = set()
        ceiling_done = False
        for domain in ("wall", "ceiling", "furniture"):
            items = plan.get(domain) or []
            if not items:
                continue
            idxs = segment_fn(out_dir, ref_photo, domain, items)
            if not idxs:
                summary["failed"] += [{"type": i["type"], "domain": domain,
                                       "error": "no mask"} for i in items]
                continue
            with only_segments.scoped({domain: idxs}):
                if domain == "furniture":
                    fsegs = {int(s["index"]): s for s in (_read_json(
                        contract_path(out_dir, "furniture"), {}) or {}).get("segments", [])}
                    solid = [i for i in idxs
                             if not trait(fsegs.get(i, {}).get("type", ""), "floor_covering")]
                    run("inpaint_furniture")
                    if solid:
                        # whole-scene VLM ordering; only the new pieces' answers are
                        # kept — the existing pieces keep the entries they were
                        # placed by (and stay where they are)
                        ap = out_dir / "furniture" / "placement_analysis.json"
                        before = _read_json(ap, None)
                        run("furniture_placement_analysis")
                        keep_existing_analysis(out_dir, before, solid)
                    run("furniture_object_generation")
                    placed = place_new_furniture(out_dir, idxs, use_vlm=use_vlm,
                                                 base_image_path=base_render,
                                                 place_fn=place_furniture_fn,
                                                 rebake_fn=rebake_furniture_fn)
                    summary["stages_rerun"].append("furniture_placement(new only)")
                    if placed:
                        run("furniture_materials")
                        new_solid_furniture += [i for i in placed if i in solid]
                elif domain == "wall":
                    for n in ("inpaint_wall_objects", "rectify_windows", "object_generation",
                              "wall_mounted_materials", "wall_mounted_placement"):
                        run(n)
                    placed = _placed_wall(out_dir, idxs)
                    if placed:
                        # the furniture scene's base mesh holds the wall objects
                        fp = out_dir / "furniture" / "furniture_placements.json"
                        if fp.exists():
                            (rebake_furniture_fn or _default_rebake_furniture)(
                                out_dir, _read_json(fp, []) or [], base_render)
                else:
                    for n in ("inpaint_ceiling_objects", "ceiling_object_generation",
                              "ceiling_materials", "ceiling_placement"):
                        run(n)
                    ceiling_done = True
                    placed = _placed_ceiling(out_dir, idxs)
            lost = [i for i in idxs if i not in placed]
            if lost:
                remove_segments(contract_path(out_dir, domain), lost)
                summary["failed"].append({"domain": domain, "indices": lost,
                                          "error": "not placed — segment removed again"})
            if placed:
                changed.add(domain)
                byidx = {}
                for s in (_read_json(contract_path(out_dir, domain), {}) or {}).get("segments", []):
                    byidx[s.get("index")] = s
                summary["recovered"] += [{"domain": domain, "index": i,
                                          "type": byidx.get(i, {}).get("type")} for i in placed]

        # existing objects that are in the scene but misplaced: placed again,
        # after the new ones (which are then among the fixed pieces)
        re_furniture: list[int] = []
        re_w = [c for c in to_replace if c["domain"] == "wall"]
        re_f = [c for c in to_replace if c["domain"] == "furniture"]
        if re_w:
            recs = replace_wall(out_dir, re_w, run, None if "wall" in changed else snap,
                                rebake_fn=rebake_furniture_fn,
                                base_image_path=base_render, assess_fn=assess_fn)
            summary["stages_rerun"].append("wall_mounted_placement(re-place)")
            done = [r for r in recs if r["status"] == "re-placed"]
            summary["re_placed"] += done
            # tried but kept as it was: reported, not a failure of the round
            summary.setdefault("re_place_kept", []).extend(r for r in recs if r not in done)
            if done:
                changed.add("wall")
        if re_f:
            recs = replace_furniture(out_dir, re_f, use_vlm=use_vlm, base_image_path=base_render,
                                     place_fn=place_furniture_fn, rebake_fn=rebake_furniture_fn,
                                     assess_fn=assess_fn)
            summary["stages_rerun"].append("furniture_placement(re-place)")
            done = [r for r in recs if r["status"] == "re-placed"]
            summary["re_placed"] += done
            # tried but kept as it was: reported, not a failure of the round
            summary.setdefault("re_place_kept", []).extend(r for r in recs if r not in done)
            re_furniture = [r["index"] for r in done]
            if re_furniture:
                changed.add("furniture")

        # the furniture scene was re-baked: what the decoration placer and
        # renderer cached about the old one must go before they run again
        if changed & {"furniture", "wall"}:
            drop_scene_caches()
        # decorations: re-placed only when one is affected — it now rests on a
        # new piece, or its support was re-placed (and takes it along), or the
        # wall objects changed; then the missing ones are added
        moved = reassign_decoration_supports(out_dir, new_solid_furniture) \
            if new_solid_furniture else []
        carried = decorations_on(out_dir, re_furniture) if re_furniture else []
        if moved or carried or "wall" in changed:
            run("place_decorations")
        elif new_solid_furniture or re_furniture:
            _log("no decoration rests on the added / re-placed furniture — "
                 "decorations kept as placed")
        dec_items = plan.get("decoration") or []
        if dec_items:
            entries = decoration_placer_fn(out_dir, dec_items)
            n = merge_missing_decorations(out_dir, entries)
            if n:
                changed.add("decoration")
                summary["recovered"] += [{"domain": "decoration", "type": e.get("type")}
                                         for e in entries if e.get("glb_path")]
            got = {e.get("type") for e in entries}
            summary["failed"] += [{"domain": "decoration", "type": i["type"],
                                   "error": "not placed"} for i in dec_items
                                  if i["type"] not in got]

        if not changed:
            _log("nothing could be added — restoring the scene as it was")
            snap.restore()
            summary["rolled_back"] = True
            return summary

        with only_segments.scoped({"decoration": []}):
            run("decoration_materials")       # re-bake + re-render, no re-estimate
        if not ceiling_done:
            run("ceiling_placement")          # its composite sits on the decoration render
        run("lighting")
        run("assemble_scene")
        snap.discard()
    except Exception as e:
        traceback.print_exc()
        summary["failed"].append({"step": os.environ.get("SCENEWEAVE_STAGE", "?"),
                                  "error": f"{type(e).__name__}: {e}"})
        summary["recovered"] = []
        summary["re_placed"] = []
        _log(f"FAILED ({type(e).__name__}: {e}) — restoring the scene as it was")
        if snap is not None:
            try:
                snap.restore()
                summary["rolled_back"] = True
            except Exception as re_:
                _log(f"restore failed too: {re_}")
    finally:
        os.environ["SCENEWEAVE_STAGE"] = "check_missing"
        try:
            write_json_atomic(out_dir / "_missing_recovery" / "summary.json", summary)
        except Exception:
            pass
    return summary
