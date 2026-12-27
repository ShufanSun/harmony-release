"""
placement_check.py — is an object the audit reports "missing" actually
misplaced, or only hidden?

check_missing sometimes reports an object that IS in the scene: its box
matches an existing segment, but the VLM cannot see it in the render.  There
are two very different reasons for that, and only one is a placement problem:

  misplaced  the piece stands somewhere else than the photo shows it (e.g. a
             floor lamp whose base is hidden in the photo, back-projected from
             the bottom of its visible shade, landed behind an armchair), or
             it stands at the right image position but at the wrong depth, so
             that something hides it in the render while the photo shows it;
  occluded   it projects where the photo shows it and something in front of
             it hides it in the render about as much as in the photo — re-
             placing it would not make it visible and could only make it worse.

The decision is geometric, from what the scene files already hold (no render,
no VLM): the placed object's 3-D box is projected into the photo camera and
compared with where the photo shows it (its own segmentation mask, which is
what the placement aimed at, else the VLM box); render occlusion is estimated
with a painter's z-buffer of the projected boxes of the other placed pieces.
Boxes over-cover thin or irregular shapes (plants, lamps), so the occlusion
figures are estimates; the position test, which decides most cases, is not
affected by that.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

# Fraction of where the photo shows the object (its visible box) that the
# placed object's projection must cover to count as "at the right place".  The
# projection covers the WHOLE object while the photo box is only its visible
# part, so containment (not IoU) is the measure: a lamp whose base is hidden
# behind a sofa still has its shade box inside its projection when it is placed
# right.
COVER_OK = 0.35
# Hidden in the render (visible fraction below this) while the photo shows at
# least PHOTO_VISIBLE of the same projected area: the depth along the camera ray
# is wrong (or the piece in front is): a re-placement can fix it.
RENDER_HIDDEN = 0.25
PHOTO_VISIBLE = 0.5
# Below this render-visible fraction a correctly placed piece is reported as
# occluded (the VLM could not see it), above it as visible.
OCCLUDED = 0.5


def _read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def load_camera(out_dir) -> "dict | None":
    """The camera the furniture placement used (VGGT-refined when present)."""
    out_dir = Path(out_dir)
    for n in ("camera_vggt.json", "camera.json"):
        c = _read_json(out_dir / n)
        if isinstance(c, dict) and "position_m" in c and "look_at_m" in c:
            return c
    return None


def _cam_basis(cam: dict, size):
    """(position, R world→camera rows [right, down, forward], fx, cx, cy) for an
    image of `size` (the intrinsics follow width_px; only the size changes)."""
    pos = np.asarray(cam["position_m"], float)
    fwd = np.asarray(cam["look_at_m"], float) - pos
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(cam.get("up", [0, 1, 0]), float)
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    R = np.stack([right, -cam_up, fwd], 0)
    W, H = (float(size[0]), float(size[1])) if size else (
        float(cam["width_px"]), float(cam["height_px"]))
    fx = W / (2.0 * math.tan(math.radians(float(cam["hfov_deg"]) / 2.0)))
    return pos, R, fx, W / 2.0, H / 2.0


def project_points(cam: dict, pts, size=None) -> "np.ndarray | None":
    """World points → pixels (N×2); None if any point is behind the camera."""
    pos, R, fx, cx, cy = _cam_basis(cam, size)
    c = (np.asarray(pts, float) - pos) @ R.T
    if np.any(c[:, 2] <= 1e-6):
        return None
    return np.stack([fx * c[:, 0] / c[:, 2] + cx, fx * c[:, 1] / c[:, 2] + cy], 1)


def box_corners(entry: dict) -> "np.ndarray | None":
    """The 8 corners of a floor-placed piece's 3-D box (footprint × height)."""
    from object_placement import geometry_audit as ga
    fp = ga.footprint(entry)
    if fp is None:
        return None
    h = float((entry.get("size_m") or {}).get("height_m", 0.0) or 0.0)
    if h <= 0:
        return None
    y0 = float(entry["position_m"][1])
    return np.array([[x, y, z] for x, z in fp for y in (y0, y0 + h)], float)


def _hull(pts: np.ndarray) -> "list[tuple[float, float]]":
    """Convex hull (monotone chain) of 2-D points."""
    P = sorted(set(map(tuple, np.round(pts, 3).tolist())))
    if len(P) < 3:
        return P
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


def _poly_mask(poly, size) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.new("L", (int(size[0]), int(size[1])), 0)
    if len(poly) >= 3:
        ImageDraw.Draw(im).polygon([tuple(p) for p in poly], fill=255)
    return np.asarray(im) > 0


def _bbox(pts) -> "list[float]":
    pts = np.asarray(pts, float)
    return [float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max())]


def cover(ref, proj) -> float:
    """Fraction of box `ref` inside box `proj`."""
    iw = max(0.0, min(ref[2], proj[2]) - max(ref[0], proj[0]))
    ih = max(0.0, min(ref[3], proj[3]) - max(ref[1], proj[1]))
    a = max(1e-9, (ref[2] - ref[0]) * (ref[3] - ref[1]))
    return iw * ih / a


def load_mask(path) -> "np.ndarray | None":
    try:
        from PIL import Image
        a = np.asarray(Image.open(path))
    except Exception:
        return None
    if a.ndim == 3:
        return a[..., 3] > 127 if a.shape[2] == 4 else a.max(axis=2) > 127
    return a > 127


def mask_box(m: np.ndarray) -> "list[float] | None":
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def render_visibility(idx, placements, cam, size) -> "tuple[float | None, dict | None]":
    """Fraction of piece `idx`'s projected box that no nearer piece's projected
    box covers (painter's order by camera distance of the box centre), and the
    piece that hides most of it."""
    pos = np.asarray(cam["position_m"], float)
    shapes = []
    for e in placements:
        if e.get("is_carpet"):
            continue                    # flat on the floor: never in front of anything
        c = box_corners(e)
        if c is None:
            continue
        uv = project_points(cam, c, size)
        if uv is None:
            continue
        shapes.append((e, float(np.linalg.norm(c.mean(0) - pos)), _hull(uv)))
    me = next((s for s in shapes if s[0].get("index") == idx), None)
    if me is None:
        return None, None
    mine = _poly_mask(me[2], size)
    n = int(mine.sum())
    if n == 0:
        return None, None               # projects outside the frame
    hidden = np.zeros_like(mine)
    worst, worst_px = None, 0
    for e, d, poly in shapes:
        if e is me[0] or d >= me[1]:
            continue
        m = _poly_mask(poly, size) & mine
        k = int(m.sum())
        if k > worst_px:
            worst, worst_px = e, k
        hidden |= m
    return 1.0 - float(hidden.sum()) / n, worst


def assess_furniture(out_dir, index: int, vlm_box=None, *, placements=None, seg=None,
                     cam=None) -> dict:
    """Verdict for one existing furniture piece the audit could not see.

    Returns {"verdict": misplaced | occluded | visible | not_placed | unknown,
    "reason": ..., and the figures it was decided from}.  vlm_box is in the
    segmentation image's pixels (used when the piece has no mask)."""
    out_dir = Path(out_dir)
    if placements is None:
        placements = _read_json(out_dir / "furniture" / "furniture_placements.json", []) or []
    if seg is None:
        segs = (_read_json(out_dir / "furniture" / "segment_results.json", {}) or {}).get("segments", [])
        seg = next((s for s in segs if s.get("index") == index), {}) or {}
    entry = next((e for e in placements if e.get("index") == index), None)
    out = {"domain": "furniture", "index": index, "type": seg.get("type")}
    if entry is None:
        return {**out, "verdict": "not_placed",
                "reason": "segmented but has no placement (dropped by the placement stage)"}
    if entry.get("is_carpet") or entry.get("on_top_of") is not None:
        return {**out, "verdict": "unknown",
                "reason": "a floor covering / piece on a support: no free floor position to check"}
    cam = cam or load_camera(out_dir)
    if cam is None:
        return {**out, "verdict": "unknown", "reason": "no camera"}
    m = None
    if seg.get("mask_file"):
        m = load_mask(out_dir / "furniture" / "segmented" / seg["mask_file"])
    if m is not None and m.any():
        size = (m.shape[1], m.shape[0])
        ref = mask_box(m)
        out["ref"] = "mask"
    else:
        size = (int(cam["width_px"]), int(cam["height_px"]))
        ref = [float(v) for v in (vlm_box or seg.get("box_px") or [])] or None
        out["ref"] = "box"
    corners = box_corners(entry)
    if ref is None or corners is None:
        return {**out, "verdict": "unknown", "reason": "no photo box or no placed size"}
    uv = project_points(cam, corners, size)
    if uv is None:
        return {**out, "verdict": "misplaced", "reason": "placed behind the camera"}
    proj = _bbox(uv)
    cov = cover(ref, proj)
    dx = (proj[0] + proj[2]) / 2.0 - (ref[0] + ref[2]) / 2.0
    dy = (proj[1] + proj[3]) / 2.0 - (ref[1] + ref[3]) / 2.0
    out.update({"photo_box": [round(v) for v in ref], "projected_box": [round(v) for v in proj],
                "cover": round(cov, 3), "centre_offset_px": [round(dx), round(dy)],
                "position_m": [round(float(v), 3) for v in entry["position_m"]]})
    if cov < COVER_OK:
        return {**out, "verdict": "misplaced",
                "reason": (f"projects {abs(dx):.0f}px {'right' if dx > 0 else 'left'}"
                           f"{f', {abs(dy):.0f}px ' + ('lower' if dy > 0 else 'higher') if abs(dy) > 0.5 * (ref[3] - ref[1]) else ''}"
                           f" of where the photo shows it (covers {cov:.0%} of its photo box)")}
    vis, occ = render_visibility(index, placements, cam, size)
    hull = _poly_mask(_hull(uv), size)
    photo_vis = (float((m & hull).sum()) / max(1, int(hull.sum()))) if m is not None else None
    out["render_visible"] = None if vis is None else round(vis, 3)
    out["photo_visible"] = None if photo_vis is None else round(photo_vis, 3)
    occ_s = (f"#{occ.get('index')} {occ.get('type')}" if occ else "nothing")
    if occ:
        out["occluder"] = {"index": occ.get("index"), "type": occ.get("type")}
    if vis is not None and photo_vis is not None and vis < RENDER_HIDDEN and photo_vis >= PHOTO_VISIBLE:
        return {**out, "verdict": "misplaced",
                "reason": (f"at the right image position but hidden by {occ_s} in the render "
                           f"(~{vis:.0%} visible) while the photo shows ~{photo_vis:.0%}: "
                           f"wrong depth along the camera ray")}
    if vis is not None and vis < OCCLUDED:
        return {**out, "verdict": "occluded",
                "reason": (f"placed right (covers {cov:.0%} of its photo box) but ~{1 - vis:.0%} "
                           f"hidden by {occ_s} in the render — left as it is")}
    return {**out, "verdict": "visible",
            "reason": (f"placed right (covers {cov:.0%} of its photo box) and mostly unoccluded"
                       f" — the audit's miss is not a placement problem; left as it is")}


def assess_wall(out_dir, index: int, vlm_box=None) -> dict:
    """Same question for a wall object: its placement stores the box it
    projects to (bbox_px, in the segmentation image's pixels)."""
    out_dir = Path(out_dir)
    pl = _read_json(out_dir / "wall_mounted" / "placements" / "object_placements.json", []) or []
    segs = (_read_json(out_dir / "wall_mounted" / "segment_results.json", {}) or {}).get("segments", [])
    seg = next((s for s in segs if s.get("index") == index), {}) or {}
    out = {"domain": "wall", "index": index, "type": seg.get("type")}
    e = next((p for p in pl if p.get("segment_index") == index), None)
    if e is None:
        return {**out, "verdict": "not_placed", "reason": "segmented but has no wall placement"}
    ref = seg.get("box_px") or vlm_box
    proj = e.get("bbox_px")
    if not ref or not proj:
        return {**out, "verdict": "unknown", "reason": "no photo box or no projected box"}
    ref = [float(v) for v in ref]; proj = [float(v) for v in proj]
    cov = cover(ref, proj)
    out.update({"photo_box": ref, "projected_box": proj, "cover": round(cov, 3)})
    if cov < COVER_OK:
        return {**out, "verdict": "misplaced",
                "reason": f"its placement covers only {cov:.0%} of where the photo shows it"}
    return {**out, "verdict": "visible",
            "reason": f"placed where the photo shows it (covers {cov:.0%}) — left as it is"}


def assess(out_dir, domain: str, index: int, vlm_box=None) -> dict:
    """Never raises: a check that cannot be made says "unknown"."""
    try:
        if domain == "furniture":
            return assess_furniture(out_dir, index, vlm_box)
        if domain == "wall":
            return assess_wall(out_dir, index, vlm_box)
        return {"domain": domain, "index": index, "verdict": "unknown",
                "reason": f"no placement check for the {domain} domain"}
    except Exception as e:  # a check is advice: it must not stop the round
        return {"domain": domain, "index": index, "verdict": "unknown",
                "reason": f"check failed: {type(e).__name__}: {e}"}
