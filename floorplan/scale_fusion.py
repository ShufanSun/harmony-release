"""Metric scale of the fitted room, fused from several cues, plus the camera-inside rule.

Why: on the 3D-FRONT GT test the floorplan's room SHAPE is right (~4 % depth error
after one scale), but its metric SCALE is off by 0.56-1.73x.  VGGT-based placement
then inherits that scale while the VLM sizes furniture in real metres, so objects
come out too small / too far apart.  One factor per scene fixes it.

Cues (each a vote for the factor s that multiplies the current room):
  * objects   : the VLM's real height of each floor-standing furniture item vs its
                height above our floor in the VGGT point cloud (placed in our room)
  * camera    : eye height ~1.3 m (wide prior)
  * ceiling   : DISABLED. VGGT is put in metres by matching our room's own depth
                (ceiling included), so the "measured" ceiling always equals ours (vote 1.0)
Fusion: weighted median of log(s), clamped to [0.4, 2.5].

Then apply(): scale walls.obj (+ openings meshes), walls_metadata.json, camera.json
and camera_vggt.json about the room origin; and enforce that the camera is inside
the room (push the wall it sits behind out past it).
"""
from __future__ import annotations

import base64, io, json, math, re
from pathlib import Path

import os
import numpy as np
from PIL import Image, ImageDraw

_FLOOR_TYPES_SKIP = ("rug", "carpet", "mat", "curtain", "painting", "art", "mirror", "window",
                     "door", "tv", "television", "pendant", "chandelier", "ceiling",
                     "pillow", "cushion", "throw", "blanket", "towel", "bag")


def _skip_height_vote(s: dict, t: str) -> bool:
    """Rugs, wall/ceiling things and items resting on other furniture do not vote:
    the segment's VLM attrs (kind rug/wall_item, or on_floor false) catch names the
    type-name list above misses; the list still applies (it is the only test for
    segments without attrs)."""
    a = s.get("attrs") if isinstance(s.get("attrs"), dict) else {}
    if a.get("kind") in ("rug", "wall_item") or a.get("on_floor") is False:
        return True
    return any(k in t for k in _FLOOR_TYPES_SKIP)


_CAM_H = (1.3, 0.25)       # metres, sigma in log-space-ish weight
_CEIL_H = (2.7, 0.15)


# ── geometry helpers ─────────────────────────────────────────────────────────
def _mesh_bounds(p: Path):
    V = np.array([[float(a) for a in l.split()[1:4]] for l in p.read_text().splitlines()
                  if l.startswith("v ")])
    return V.min(0), V.max(0)


def _cam_axes(cam):
    pos = np.array(cam["position_m"], float); f = np.array(cam["look_at_m"], float) - pos
    f /= np.linalg.norm(f); r = np.cross(f, [0, 1.0, 0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    return pos, f, r, u


def _room_depth(cam, lo, hi, H, W):
    """z-depth of our box room from cam at (H, W), back-face culled like the renderer."""
    pos, f, r, u = _cam_axes(cam)
    fx = (W / 2) / math.tan(math.radians(float(cam["hfov_deg"])) / 2)
    uu, vv = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
    D = f[None, None] + ((uu - W / 2) / fx)[..., None] * r - ((vv - H / 2) / fx)[..., None] * u
    T = np.full((H, W), np.inf)
    for ax in range(3):
        for val, outward in ((lo[ax], D[..., ax] < 0), (hi[ax], D[..., ax] > 0)):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (val - pos[ax]) / D[..., ax]
            P = pos + t[..., None] * D
            ins = np.ones_like(t, bool)
            for a2 in range(3):
                if a2 != ax:
                    ins &= (P[..., a2] >= lo[a2] - 1e-6) & (P[..., a2] <= hi[a2] + 1e-6)
            ok = (t > 1e-6) & ins & outward & (t < T)
            T[ok] = t[ok]
    return T, D, pos


def _vggt_points_in_room(run: Path, cam, lo, hi, obj_mask=None, step=2):
    """VGGT photo depth -> metres in OUR room frame (scale from shell pixels)."""
    Z = np.load(run / "vggt" / "depth_0.npy").astype(float).squeeze()
    Z = Z[::step, ::step]; H, W = Z.shape
    T, D, pos = _room_depth(cam, lo, hi, H, W)
    shell = np.isfinite(T) & (Z > 0)
    if _outdoor(run):
        # outdoor: the box walls are not real surfaces — use ground hits only
        Pb = pos + np.where(np.isfinite(T), T, 0)[..., None] * D
        shell &= np.abs(Pb[..., 1] - lo[1]) < 0.02
    if obj_mask is not None:
        om = np.array(Image.fromarray(obj_mask.astype(np.uint8) * 255).resize((W, H))) > 0
        shell &= ~om
    k = float(np.median(T[shell] / Z[shell])) if shell.sum() > 200 else float("nan")
    P = pos + (k * Z)[..., None] * D                     # D has unit z-component along f
    return P, k, (H, W)


# ── cues ─────────────────────────────────────────────────────────────────────
def _outdoor(run) -> bool:
    try:
        from scene_mode import is_outdoor
        return is_outdoor(run)
    except Exception:
        return False


def _vlm_heights(photo: Image.Image, segs: list[dict], outdoor: bool = False) -> dict[int, float]:
    try:
        from object_placement.vlm_backend import vlm_post
    except Exception:
        return {}
    im = photo.convert("RGB").copy(); d = ImageDraw.Draw(im)
    for s in segs:
        x1, y1, x2, y2 = s["box_px"]
        d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        d.text((x1 + 4, y1 + 2), str(s["index"]), fill=(255, 255, 0))
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=88)
    listing = "\n".join(f"  {s['index']}: {s.get('phrase') or s.get('type')}" for s in segs)
    if outdoor:
        txt = ("Numbered red boxes mark objects standing on the ground in this outdoor photo:\n" + listing +
               "\nFor EACH number give the object's real overall HEIGHT in metres (ground to its top), "
               "as this specific object would measure: judge its type and proportions against typical "
               "sizes (sedan ~1.45, hatchback ~1.5, SUV ~1.7, van ~1.9-2.0, bench ~0.8, bollard ~0.9-1.0, "
               "kiosk / booth ~2.3-2.6, adult person ~1.7).  Skip trees, street lamps, "
               "buildings and anything whose real height varies a lot, and anything whose top is cut off "
               "by the photo edge.\nRespond with ONLY a JSON array: [{\"i\": 0, \"h\": 1.45}, ...]")
    else:
     txt = ("Numbered red boxes mark furniture in this room photo:\n" + listing +
           "\nFor EACH number give the object's real overall HEIGHT in metres (floor to its top), "
           "as this specific object would measure: judge its style and proportions against typical "
           "sizes (dining chair ~0.9-1.0, sofa ~0.8-0.9, bed incl. headboard ~1.0-1.3, coffee table "
           "~0.4-0.5, wardrobe ~2.0-2.4, floor lamp ~1.5-1.8).  Skip an object whose top is cut off "
           "by the photo edge.  Also say whether it STANDS ON THE FLOOR itself (\"f\": true) or rests on, hangs from or is mounted to something else (\"f\": false), judged from the photo.\nRespond with ONLY a JSON array: [{\"i\": 0, \"h\": 0.85, \"f\": true}, ...]")
    payload = {"model": "gpt-5.5", "max_tokens": 800, "messages": [{"role": "user", "content": [
        {"type": "text", "text": txt},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}]}]}
    try:
        r = vlm_post(payload, timeout=600); r.raise_for_status()
        raw = r.json()["choices"][0]["message"]["content"]
        arr = json.loads(re.search(r"\[[\s\S]*\]", raw).group())
        by_i = {int(s["index"]): s for s in segs}
        for a in arr:
            if isinstance(a, dict) and isinstance(a.get("f"), bool) and int(a.get("i", -1)) in by_i:
                by_i[int(a["i"])]["_vlm_on_floor"] = a["f"]
        return {int(a["i"]): float(a["h"]) for a in arr if isinstance(a, dict) and "h" in a}
    except Exception as e:
        print(f"[scale] VLM height call failed: {e}")
        return {}


def estimate(run: str | Path, photo: str | Path | None = None, verbose: bool = True) -> dict:
    run = Path(run)
    cam = json.loads((run / "camera_vggt.json").read_text())
    lo, hi = _mesh_bounds(run / "walls.obj")
    votes = []                                        # (name, s, weight)
    # objects
    seg_p = run / "furniture" / "segment_results.json"
    obj_union = None
    segs = []
    if seg_p.exists():
        data = json.loads(seg_p.read_text())
        for s in data.get("segments", []):
            t = str(s.get("type") or s.get("phrase") or "").lower()
            if any(k in t for k in _FLOOR_TYPES_SKIP) or not s.get("mask_file"):
                continue
            # still masked out of the room-surface points, but does not vote
            s["_no_vote"] = _skip_height_vote(s, t)
            mp = run / "furniture" / "segmented" / s["mask_file"]
            if mp.exists():
                s["_mask"] = np.array(Image.open(mp).convert("L")) > 127
                segs.append(s)
        if segs:
            obj_union = np.any([s["_mask"] for s in segs], axis=0)
    P, k, (h, w) = _vggt_points_in_room(run, cam, lo, hi, obj_union)
    # Heights are measured from VGGT's OWN floor, not from our box's floor plane: the
    # two disagree by the fit error (a VGGT floor 0.2 m below the box floor makes low
    # pieces measure far too short, every piece votes "bigger" and the room is
    # scaled up several times).  Floor level = median
    # height of the VGGT points at object-free pixels where our box shows floor.
    floor_y = float(lo[1])
    if os.environ.get("SCENEWEAVE_SCALE_FLOOR_REF", "1") != "0":
        try:
            T_, D_, pos_ = _room_depth(cam, lo, hi, h, w)
            Pb = pos_ + np.where(np.isfinite(T_), T_, 0)[..., None] * D_
            fl = np.isfinite(T_) & (np.abs(Pb[..., 1] - lo[1]) < 0.02) & np.isfinite(P[..., 1])
            if obj_union is not None:
                fl &= ~(np.array(Image.fromarray(obj_union.astype(np.uint8) * 255).resize((w, h))) > 0)
            if fl.sum() > 200:
                floor_y = float(np.median(P[..., 1][fl]))
                if verbose:
                    print(f"[scale] VGGT floor {floor_y - float(lo[1]):+.3f} m from the box floor "
                          f"({int(fl.sum())} px)")
        except Exception:
            floor_y = float(lo[1])
    if segs:
        ph = Image.open(photo or next(run.glob("*.png"))).convert("RGB")
        heights = _vlm_heights(ph, segs, outdoor=_outdoor(run))
        for s in segs:
            t_ = str(s.get("type") or s.get("phrase") or "").lower()
            hv = heights.get(int(s["index"]))
            if s.get("_no_vote") or not hv or hv <= 0.1:
                continue
            m = np.array(Image.fromarray(s["_mask"].astype(np.uint8) * 255).resize((w, h))) > 0
            if m[0].any() or m.sum() < 30:            # top cut by the frame / too small
                continue
            # cut off at a side or the bottom along much of its extent (e.g. a
            # floor lamp at the image edge: its visible part is a fraction of it)
            ys_, xs_ = np.nonzero(m)
            _hh = ys_.max() - ys_.min() + 1; _ww = xs_.max() - xs_.min() + 1
            if (m[:, 0].sum() > 0.2 * _hh or m[:, -1].sum() > 0.2 * _hh
                    or m[-1].sum() > 0.2 * _ww):
                if verbose:
                    print(f"[scale] {s.get('type')}: cut off by the frame — no vote")
                continue
            y = P[..., 1][m]; y = y[np.isfinite(y)]
            if len(y) < 30:
                continue
            top = float(np.percentile(y, 97)) - floor_y
            bot = float(np.percentile(y, 0.5)) - floor_y   # thin legs: lowest few points
            # floor-standing only: an item resting on other furniture (pillows on a
            # sofa) has its base well above the floor and measures the sofa, not itself
            # Furniture that always stands on the floor votes with its top height even
            # when VGGT only sees its top (dark or thin legs: the points in the mask
            # can be all top surface, so bot ~ top and the piece would not vote; the
            # room would then be scaled from the camera height alone).
            _fs = s.get("_vlm_on_floor") is True      # the VLM judged it from the photo
            if top > 0.05 and (bot < 0.3 * top or (_fs and top > 0.15)):
                # low objects (coffee tables) turn a few cm of noise into a big ratio
                votes.append((f"obj:{s.get('type')}", hv / top, 1.0 if hv >= 0.6 else 0.4))
    # camera height
    camh = float(cam["position_m"][1]) - floor_y
    if camh > 0.1 and _outdoor(run):
        # outdoor photos are taken from anywhere (street level to a balcony): a weak
        # prior only, used when no object can vote
        n_obj = sum(1 for v in votes if v[0].startswith("obj:"))
        votes.append(("camera_h", 1.6 / camh, 0.05 if n_obj else 1.0))
    elif camh > 0.1:
        # eye height varies (1.05-1.4 m in 3D-FRONT): a tie-breaker once objects vote
        n_obj = sum(1 for v in votes if v[0].startswith("obj:"))
        votes.append(("camera_h", _CAM_H[0] / camh, 0.5 if n_obj >= 3 else 1.0))
    # ceiling (only if VGGT shows ceiling pixels: points near our ceiling with up-facing normal)
    try:
        # VGGT normals are camera-frame (OpenCV, y down): a ceiling faces down at the
        # camera, so its normal is ~+y; count such pixels in the upper part of the image
        N = np.load(run / "vggt" / "normal_0.npy").astype(float)[::2, ::2]
        n = N / (np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9)
        top = np.zeros(n.shape[:2], bool); top[: int(0.45 * n.shape[0])] = True
        ceil_px = top & (np.abs(n[..., 1]) > 0.9)
        if False and ceil_px.mean() > 0.03:   # disabled: circular, see below
            # the MEASURED ceiling height (VGGT ceiling points in our room's scale), not
            # the box's height, which is usually just the 2.7 m default
            yc = P[..., 1][ceil_px[:P.shape[0], :P.shape[1]]]
            yc = yc[np.isfinite(yc)]
            if len(yc) > 50:
                hc = float(np.median(yc)) - float(lo[1])
                if hc > 0.5:
                    votes.append(("ceiling_h", _CEIL_H[0] / hc, 1.5))
    except Exception:
        pass
    if not votes:
        return {"scale": 1.0, "votes": [], "k": k}
    ls = np.log([v[1] for v in votes]); ws = np.array([v[2] for v in votes])
    o = np.argsort(ls); cw = np.cumsum(ws[o]) / ws.sum()
    s = float(np.exp(ls[o][np.searchsorted(cw, 0.5)]))
    s = float(np.clip(s, 0.1, 10.0) if _outdoor(run) else np.clip(s, 0.4, 2.5))
    raw = s
    # dead band: the cues are only ~10% accurate, so a small correction is as likely
    # to hurt as help (3D-FRONT test: rooms already within 10% got worse)
    if abs(np.log(s)) < np.log(float(os.environ.get("SCENEWEAVE_SCALE_DEADBAND", "1.08"))):
        s = 1.0
    res = {"scale": round(s, 4), "raw_scale": round(raw, 4), "floor_offset_m": round(floor_y - float(lo[1]), 4), "votes": [(n, round(float(v), 3), w_) for n, v, w_ in votes], "k": k}
    if verbose:
        print(f"[scale] fused room scale ×{s:.3f} from {len(votes)} cue(s): "
              + ", ".join(f"{n}={v:.2f}" for n, v, _ in votes))
    return res


# ── apply ────────────────────────────────────────────────────────────────────
def _scale_obj(p: Path, s: float, origin):
    out = []
    for l in p.read_text().splitlines(keepends=True):
        if l.startswith("v "):
            a = l.split(); v = (np.array([float(x) for x in a[1:4]]) - origin) * s + origin
            out.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        else:
            out.append(l)
    p.write_text("".join(out))


def _scale_meta(obj, s):
    if isinstance(obj, dict):
        return {k: (_scale_meta(v, s) if not (isinstance(v, (int, float)) and k.endswith("_m"))
                    else round(float(v) * s, 4)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scale_meta(v, s) for v in obj]
    return obj


def keep_camera_inside(cam: dict, lo, hi, margin=0.25):
    """Return (lo, hi) grown so the camera is at least `margin` inside every wall."""
    p = np.array(cam["position_m"], float); lo = np.array(lo, float); hi = np.array(hi, float)
    for a in (0, 2):
        lo[a] = min(lo[a], p[a] - margin); hi[a] = max(hi[a], p[a] + margin)
    return lo, hi


def _shift_all(run: Path, sh):
    for p in [run / "walls.obj", run / "openings" / "walls_with_openings.obj",
              run / "openings" / "walls_with_glass.obj"]:
        if p.exists():
            out = []
            for l in p.read_text().splitlines(keepends=True):
                if l.startswith("v "):
                    v = np.array([float(x) for x in l.split()[1:4]]) + sh
                    out.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
                else:
                    out.append(l)
            p.write_text("".join(out))
    for name in ("camera_vggt.json", "camera.json"):
        p = run / name
        if p.exists():
            c = json.loads(p.read_text())
            for k in ("position_m", "look_at_m"):
                if k in c:
                    c[k] = [round(float(v + d), 4) for v, d in zip(c[k], sh)]
            p.write_text(json.dumps(c, indent=2))


def apply(run: str | Path, s: float, verbose: bool = True) -> None:
    run = Path(run)
    lo, hi = _mesh_bounds(run / "walls.obj"); origin = lo.copy()
    if abs(s - 1) > 0.02:
        for p in [run / "walls.obj", run / "openings" / "walls_with_openings.obj",
                  run / "openings" / "walls_with_glass.obj"]:
            if p.exists():
                _scale_obj(p, s, origin)
        for name in ("camera_vggt.json", "camera.json"):
            p = run / name
            if p.exists():
                c = json.loads(p.read_text())
                for k in ("position_m", "look_at_m"):
                    if k in c:
                        c[k] = [round(float((v - o) * s + o), 4) for v, o in zip(c[k], origin)]
                c["_room_scale_applied"] = round(s, 4)
                p.write_text(json.dumps(c, indent=2))
        mp = run / "walls_metadata.json"
        if mp.exists():
            mp.write_text(json.dumps(_scale_meta(json.loads(mp.read_text()), s), indent=2))
        if verbose:
            print(f"[scale] room and camera scaled ×{s:.3f}")
    # camera inside the room
    cam = json.loads((run / "camera_vggt.json").read_text())
    lo, hi = _mesh_bounds(run / "walls.obj")
    lo2, hi2 = keep_camera_inside(cam, lo, hi)
    if np.any(np.abs(lo2 - lo) > 1e-6) or np.any(np.abs(hi2 - hi) > 1e-6):
        p = run / "walls.obj"; out = []
        for l in p.read_text().splitlines(keepends=True):
            if l.startswith("v "):
                v = np.array([float(x) for x in l.split()[1:4]])
                for a in (0, 2):
                    if abs(v[a] - lo[a]) < 1e-6: v[a] = lo2[a]
                    if abs(v[a] - hi[a]) < 1e-6: v[a] = hi2[a]
                out.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            else:
                out.append(l)
        p.write_text("".join(out))
        # keep the room's min corner at the origin (the rest of the pipeline assumes it):
        # shift walls and cameras together, which changes nothing in the image
        sh = np.array([-min(lo2[0], 0.0), 0.0, -min(lo2[2], 0.0)])
        if np.any(sh > 0):
            _shift_all(run, sh)
        if verbose:
            print(f"[scale] camera was outside the room: walls moved {np.round(lo2 - lo, 3)} / {np.round(hi2 - hi, 3)}")


if __name__ == "__main__":
    import sys
    r = estimate(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(json.dumps(r))
