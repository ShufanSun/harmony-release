"""
place_ceiling_objects.py — hang reconstructed ceiling fixtures from the ceiling
plane and composite them into the scene render.

Counterpart to the wall-mounted / furniture placement stages, specialised for
CEILING geometry — which is far simpler than wall placement: a fixture hangs
straight down from the ceiling, so its placement is fully determined by

  1. the (x, z) where the bounding-box centre pixel ray pierces the ceiling
     plane  y = ceiling_height,  and
  2. a physical size inferred from the mask's pixel extent at that depth.

The fixture GLB is scaled to that size and translated so the TOP of the mesh
(the canopy / chain attachment) meets the ceiling, then it is composited with
pyrender (textured + lit, matching the furniture compositor) on top of the
latest scene render.

Reads <output_dir>/ceiling/segment_results.json (each segment must already have
a ``glb_file`` from object_generation), the calibrated camera, and the
floorplan room dimensions.

Usage:
    python -m object_placement.ceiling.place_ceiling_objects \\
        --output-dir outputs/my_room \\
        --image outputs/my_room/ref.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from object_placement.object_traits import trait, typical_size_m
from object_placement.wall_mounted.wall_mounted_object_placement import _camera_axes

# ── Plausible ceiling-fixture size envelopes (metres) ─────────────────────────
#   width  = horizontal extent;  drop = vertical hang below the ceiling.
_SIZE_BOUNDS: dict[str, dict] = {
    "pendant_light": dict(w=(0.12, 0.70), drop=(0.15, 1.10), w_def=0.30, drop_def=0.40),
    "chandelier":    dict(w=(0.35, 1.40), drop=(0.25, 1.20), w_def=0.70, drop_def=0.55),
    "ceiling_lamp":  dict(w=(0.20, 0.90), drop=(0.05, 0.30), w_def=0.45, drop_def=0.15),
    "ceiling_fan":   dict(w=(0.80, 1.60), drop=(0.25, 0.60), w_def=1.20, drop_def=0.35),
    "track_light":   dict(w=(0.40, 1.60), drop=(0.05, 0.25), w_def=0.90, drop_def=0.12),
    "other":         dict(w=(0.15, 1.00), drop=(0.10, 0.80), w_def=0.40, drop_def=0.40),
}


def _size_bounds(obj_type: str) -> dict:
    """Envelope for the fixture: the detector's own categories above; any other
    label gets one built around its typical size (width x0.45..2, drop x0.4..2.2)."""
    if obj_type in _SIZE_BOUNDS:
        return _SIZE_BOUNDS[obj_type]
    sz = typical_size_m(obj_type)
    if not sz or min(sz[0], sz[2]) <= 0:
        return _SIZE_BOUNDS["other"]
    w, h = float(sz[0]), float(sz[2])
    return dict(w=(0.45 * w, 2.0 * w), drop=(0.4 * h, 2.2 * h), w_def=w, drop_def=h)


# ── Scene I/O ─────────────────────────────────────────────────────────────────

def _load_camera(out_root: Path) -> dict:
    camera_p = (out_root / "camera_vggt.json"
                if (out_root / "camera_vggt.json").exists()
                else out_root / "camera.json")
    if not camera_p.exists():
        raise FileNotFoundError(f"Camera file not found: {camera_p}")
    with open(camera_p) as f:
        return json.load(f)


def _load_room(out_root: Path) -> tuple[float, float, float]:
    """Return (room_w, room_d, ceiling_h).

    Room footprint comes from walls.obj — the SAME authoritative geometry the
    furniture/seating pipeline uses — so the ceiling 'room centre' matches the
    rendered room.  floorplan_analysis.json's floor_width/depth_m are frequently
    stale or wrong (e.g. 2.64×5.0 vs the real 4.67×4.36), which put the 'room
    centre' off to the side and off-frame.  Ceiling height still comes from the
    walls.obj too when it has one (the analysis predates room_scale)."""
    room_w, room_d, ceiling_h = 5.0, 5.0, 2.7
    fp_path = out_root / "floorplan_analysis.json"
    if fp_path.exists():
        try:
            with open(fp_path) as f:
                room = json.load(f).get("room", {})
            room_w   = float(room.get("floor_width_m",  room_w)) or room_w
            room_d   = float(room.get("floor_depth_m",  room_d)) or room_d
            ceiling_h = float(room.get("ceiling_height_m", ceiling_h)) or ceiling_h
        except Exception as e:
            print(f"[ceil_place] could not read floorplan_analysis.json ({e}) — defaults")
    walls_p = out_root / "walls.obj"
    if walls_p.exists():
        try:
            import numpy as _np
            _v = _np.array([[float(x) for x in l.split()[1:4]]
                            for l in open(walls_p) if l.startswith("v ")])
            _ow = float(_v[:, 0].max() - _v[:, 0].min())
            _od = float(_v[:, 2].max() - _v[:, 2].min())
            if _ow > 0.5 and _od > 0.5:
                if abs(_ow - room_w) > 0.3 or abs(_od - room_d) > 0.3:
                    print(f"[ceil_place] room dims from walls.obj → {_ow:.2f}×{_od:.2f} "
                          f"(floorplan_analysis said {room_w:.2f}×{room_d:.2f})")
                room_w, room_d = _ow, _od
            # floorplan_analysis.json is written before room_scale and the camera
            # check's ceiling change, neither of which updates it; walls.obj carries
            # both.  E.g. analysis 2.80 m, walls.obj 1.674 m after the x0.598
            # room scale -> the chandelier hung 1.1 m ABOVE the ceiling, out of the
            # room and out of frame, with the only light source outside the room.
            _oh = float(_v[:, 1].max() - _v[:, 1].min())
            if _oh > 1.0 and abs(_oh - ceiling_h) > 0.05:
                print(f"[ceil_place] ceiling from walls.obj → {_oh:.2f} m "
                      f"(floorplan_analysis said {ceiling_h:.2f} m)")
                ceiling_h = _oh
        except Exception as e:
            print(f"[ceil_place] could not read walls.obj dims ({e}) — using floorplan analysis")
    return room_w, room_d, ceiling_h


# ── Camera projection helpers (match the furniture pyrender compositor) ───────

def _camera_basis(cam: dict):
    pos     = np.array(cam["position_m"], dtype=np.float64)
    look_at = np.array(cam["look_at_m"],  dtype=np.float64)
    up_w    = np.array(cam.get("up", [0, 1, 0]), dtype=np.float64)
    W, H    = int(cam["width_px"]), int(cam["height_px"])
    hfov    = float(cam["hfov_deg"])
    right, up_c, fwd = _camera_axes(pos, look_at, up_w)
    fx = W / (2.0 * math.tan(math.radians(hfov / 2.0)))
    cx, cy = W / 2.0, H / 2.0
    return pos, right, up_c, fwd, fx, cx, cy, W, H


def _ray_for_pixel(px: float, py: float, right, up_c, fwd, fx, cx, cy) -> np.ndarray:
    """Unit world ray through image pixel (px, py)."""
    d = right * ((px - cx) / fx) + up_c * ((cy - py) / fx) + fwd
    n = np.linalg.norm(d)
    return d / n if n > 1e-9 else d


def _backproject_to_plane_y(pos, ray, plane_y: float) -> np.ndarray | None:
    """Intersect a world ray with the horizontal plane y = plane_y."""
    if abs(ray[1]) < 1e-6:
        return None
    t = (plane_y - pos[1]) / ray[1]
    if t <= 0.01:
        return None
    return pos + t * ray


def _estimate_size(box_px, anchor, pos, fwd, fx, obj_type: str) -> tuple[float, float]:
    """Pinhole size at the fixture depth, clamped to a plausible envelope."""
    b = _size_bounds(obj_type)
    zc = float(np.dot(anchor - pos, fwd))               # depth along view axis
    if zc <= 0.05:
        return b["w_def"], b["drop_def"]
    bw_px = max(1.0, box_px[2] - box_px[0])
    bh_px = max(1.0, box_px[3] - box_px[1])
    width_m = (bw_px / fx) * zc
    drop_m  = (bh_px / fx) * zc
    width_m = float(np.clip(width_m, *b["w"]))
    drop_m  = float(np.clip(drop_m,  *b["drop"]))
    return width_m, drop_m


def _fit_to_box(box, pts, pos, right, up_c, fwd, fx, cx, cy, W, H, ceil_h,
               room_w, room_d, margin: float = 4.0, measured_xyz=None):
    """Where the fixture hangs -- ceiling point (x, z), drop below the ceiling and
    uniform scale -- so that it projects onto its photo box.

    Visible box edges must match the projection; an edge the frame cuts off must be
    reached or passed by it.  The fixture may hang below the ceiling on a rod/chain
    (a camera pitched down sees a chandelier lower than its ceiling mount); the
    shortest drop that fits is preferred.  Coarse-to-fine search, no fixed pull
    toward the camera or the room centre (those put a chandelier out of
    frame).  Returns (x, z, s, cost, top_y) or None when too few edges are visible."""
    x1, y1, x2, y2 = (float(v) for v in box)
    vis = [x1 > margin, x2 < W - margin, y1 > margin, y2 < H - margin]
    if not ((vis[0] or vis[1]) and (vis[2] or vis[3])) or sum(vis) < 3:
        return None
    bw, bh = max(x2 - x1, 8.0), max(y2 - y1, 8.0)
    offs = np.asarray(pts, np.float32).copy()
    offs[:, 0] -= (offs[:, 0].min() + offs[:, 0].max()) / 2.0
    offs[:, 2] -= (offs[:, 2].min() + offs[:, 2].max()) / 2.0
    offs[:, 1] -= offs[:, 1].max()
    hw, hh, hd = float(np.ptp(offs[:, 0])) / 2.0, float(np.ptp(offs[:, 1])), float(np.ptp(offs[:, 2])) / 2.0
    pos32, r32, u32, f32 = (np.asarray(v, np.float32) for v in (pos, right, up_c, fwd))
    max_drop = max(float(ceil_h) - float(pos[1]), 0.0)     # never below eye level

    def cost(X, Z, S, D):
        P = np.stack([X, ceil_h - D, Z], 1).astype(np.float32)[:, None, :] + offs[None] * S[:, None, None].astype(np.float32)
        d = P - pos32
        zc = d @ f32
        ok = (zc > 0.05).all(1)
        zc = np.where(zc > 0.05, zc, 0.05)
        u = cx + fx * (d @ r32) / zc
        v = cy - fx * (d @ u32) / zc
        L, R, T, B = u.min(1), u.max(1), v.min(1), v.max(1)
        c = (((L - x1) / bw) ** 2 if vis[0] else (np.maximum(L - x1, 0) / bw) ** 2)
        c = c + (((R - x2) / bw) ** 2 if vis[1] else (np.maximum(x2 - R, 0) / bw) ** 2)
        c = c + (((T - y1) / bh) ** 2 if vis[2] else (np.maximum(T - y1, 0) / bh) ** 2)
        c = c + (((B - y2) / bh) ** 2 if vis[3] else (np.maximum(y2 - B, 0) / bh) ** 2)
        if measured_xyz is not None:
            # The box alone does not fix depth: nearer + lower + smaller projects the same
            # as farther + higher + bigger (e.g. equal fits from 2.0 to 2.7 m away).
            # VGGT's measured depth of the fixture's own pixels decides.
            cen = np.stack([X, ceil_h - D - 0.5 * S * hh, Z], 1)
            c = c + 0.5 * (np.linalg.norm(cen - measured_xyz, axis=1)
                           / max(float(np.linalg.norm(measured_xyz - pos)), 0.3)) ** 2
        else:
            c = c + 0.002 * D / max(max_drop, 0.1)          # no measurement: shortest drop
        inside = ((X - S * hw) > 0) & ((X + S * hw) < room_w) & ((Z - S * hd) > 0) & ((Z + S * hd) < room_d)
        return np.where(ok & inside, c, np.inf)

    span = max(hw, hd, hh, 1e-3)
    best = None
    for rx, rs, rdp in ((None, None, None), (0.18, 0.25, 0.15), (0.05, 0.06, 0.04)):
        if best is None:
            xs = np.arange(0.05, room_w - 0.05, 0.12); zs = np.arange(0.05, room_d - 0.05, 0.12)
            ss = np.exp(np.linspace(np.log(0.15 / span), np.log(2.5 / span), 20))
            ds = np.linspace(0.0, max_drop, 7)
        else:
            bx, bz, bs, _, bd = best
            xs = np.linspace(bx - rx, bx + rx, 11); zs = np.linspace(bz - rx, bz + rx, 11)
            ss = bs * np.exp(np.linspace(-rs, rs, 9)); ds = np.clip(np.linspace(bd - rdp, bd + rdp, 7), 0, max_drop)
        X, Z, S, D = (a.ravel() for a in np.meshgrid(xs, zs, ss, ds, indexing="ij"))
        c = np.concatenate([cost(X[i:i + 40000], Z[i:i + 40000], S[i:i + 40000], D[i:i + 40000])
                            for i in range(0, len(X), 40000)])
        i = int(np.argmin(c))
        if not np.isfinite(c[i]):
            return None
        best = (float(X[i]), float(Z[i]), float(S[i]), float(c[i]), float(D[i]))
    x, z, s_, c_, dr = best
    return x, z, s_, c_, float(ceil_h) - dr


def _measured_point(out_root: Path, cam: dict, seg: dict):
    """Median room-frame position of the fixture's own pixels from VGGT depth
    (scaled to our room by the shell, floorplan.scale_fusion), or None."""
    try:
        from PIL import Image
        from scipy.ndimage import binary_erosion
        from floorplan import scale_fusion as SF
        mf = seg.get("mask_file")
        mp = Path(mf) if mf and Path(mf).is_absolute() else (out_root / "ceiling" / (mf or ""))
        if not mf or not mp.exists():
            cands = sorted((out_root / "ceiling" / "segmented").glob(f"segment_{int(seg.get('index', 0)):02d}_*mask*.png"))
            if not cands:
                return None
            mp = cands[0]
        lo, hi = SF._mesh_bounds(out_root / "walls.obj")
        P, k, (h, w) = SF._vggt_points_in_room(out_root, cam, lo, hi, step=2)
        if not np.isfinite(k):
            return None
        a = np.array(Image.open(mp).convert("RGBA").resize((w, h), Image.NEAREST))
        m = (a[..., 3] > 127) if a[..., 3].std() > 0 else (a[..., :3].max(-1) > 127)
        m = binary_erosion(m, iterations=1)
        Q = P[m]
        Q = Q[np.isfinite(Q).all(1)]
        return np.median(Q, 0) if len(Q) > 200 else None
    except Exception as e:
        print(f"  [ceil_place] no VGGT measurement for the fixture ({e})")
        return None


# ── Placement ─────────────────────────────────────────────────────────────────

def _build_placement(seg: dict, ceil_dir: Path, cam: dict,
                     room_w: float, room_d: float, ceiling_h: float,
                     center_it: bool = True) -> dict | None:
    """Compute scale + world transform for one ceiling fixture.

    Returns a placement dict (glb_path, scale, rotation_3x3, position_m, anchor
    metadata) compatible with the pyrender compositor below, or None if the
    fixture has no GLB / cannot be projected onto the ceiling.
    """
    import trimesh

    obj_type = seg.get("type", "other")
    glb_rel  = seg.get("glb_file")
    if not glb_rel:
        print(f"  [{obj_type}] no glb_file — skip")
        return None
    glb_path = (ceil_dir / glb_rel) if not Path(glb_rel).is_absolute() else Path(glb_rel)
    if not glb_path.exists():
        print(f"  [{obj_type}] GLB missing: {glb_path} — skip")
        return None

    box = seg.get("box_px")
    if not box:
        print(f"  [{obj_type}] no box_px — skip")
        return None

    pos, right, up_c, fwd, fx, cx, cy, W, H = _camera_basis(cam)

    # Bounding-box centre → ray → ceiling plane.
    bcx = (box[0] + box[2]) / 2.0
    bcy = (box[1] + box[3]) / 2.0
    ray = _ray_for_pixel(bcx, bcy, right, up_c, fwd, fx, cx, cy)
    anchor = _backproject_to_plane_y(pos, ray, ceiling_h)
    if anchor is None:
        # The centre-pixel ray does not rise to the ceiling plane — the box sits
        # below the horizon, so this is NOT a real ceiling fixture (a GDINO false
        # positive on a table lamp, the sofa, glare, etc.).  Drop it: a genuine
        # ceiling fixture's box centre always projects up onto the ceiling.  This
        # acts as a geometric backstop when the VLM context-verify is unavailable.
        print(f"  [{obj_type}] box centre does not project onto the ceiling "
              f"(below horizon) — dropping as non-ceiling false positive")
        return None
    # Keep the anchor inside the room footprint.
    anchor[0] = float(np.clip(anchor[0], 0.1, room_w - 0.1))
    anchor[2] = float(np.clip(anchor[2], 0.1, room_d - 0.1))

    # A hanging ceiling fixture (chandelier / pendant / ceiling lamp / flush mount)
    # hangs near the CENTRE of the room, but nudged toward where its silhouette
    # actually appears. The bbox back-projection (`anchor`) is depth-ambiguous for
    # a ceiling object and on its own often lands in a corner (e.g.
    # (0.31,0.10)); the room centre on its own ignores the ref. So blend: start at
    # the room centre and shift toward the silhouette back-projection, bounded so
    # the fixture stays central and never reaches a wall/corner.
    if trait(obj_type, "light_source"):
        _silh_x, _silh_z = float(anchor[0]), float(anchor[2])   # silhouette back-projection
        # Place at the SILHOUETTE (where the reference shows the fixture in image
        # space), then pull the DEPTH toward the CAMERA. Back-projecting the
        # fixture's bbox centre onto the ceiling plane overshoots AWAY from the
        # camera — the body hangs below the ceiling, so a mid-fixture pixel maps to
        # a too-far ceiling point, which jams the fixture into the back wall
        # or pulls a foreground chandelier backward. Rule: use the
        # silhouette to place, then bring it toward the camera by depth.
        _ax, _az = _silh_x, _silh_z
        _to = np.array([float(pos[0]) - _ax, float(pos[2]) - _az])
        _dist = float(np.linalg.norm(_to))
        if _dist > 1e-3:
            _pull = min(0.40 * _dist, 1.3)
            _ax += float(_to[0]) / _dist * _pull
            _az += float(_to[1]) / _dist * _pull
        if center_it:
            anchor[0] = float(np.clip(_ax, 0.12 * room_w, 0.88 * room_w))
            anchor[2] = float(np.clip(_az, 0.12 * room_d, 0.88 * room_d))
            print(f"  [{obj_type}] MAIN light → silhouette + pulled toward camera "
                  f"→ ({anchor[0]:.2f},{anchor[2]:.2f})  (silh ({_silh_x:.2f},{_silh_z:.2f}))")
        else:
            anchor[0] = float(np.clip(_ax, 0.18 * room_w, 0.82 * room_w))
            anchor[2] = float(np.clip(_az, 0.18 * room_d, 0.82 * room_d))
            print(f"  [{obj_type}] secondary light → silhouette + pulled toward camera "
                  f"→ ({anchor[0]:.2f},{anchor[2]:.2f})  (silh ({_silh_x:.2f},{_silh_z:.2f}))")

    width_m, drop_m = _estimate_size(box, anchor, pos, fwd, fx, obj_type)

    # Load mesh, derive uniform scale from horizontal extent (preserves the
    # fixture's own proportions; the mask only sets overall size).
    try:
        loaded = trimesh.load(str(glb_path), force="scene")
        subs = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]
        mesh = max(subs, key=lambda g: len(g.faces))
    except Exception as e:
        print(f"  [{obj_type}] mesh load failed: {e} — skip")
        return None

    ext = mesh.extents  # (ex, ey, ez)
    _fit = None
    if os.environ.get("SCENEWEAVE_CEIL_BOXFIT", "1") != "0":
        try:
            _hp = mesh.convex_hull.vertices
        except Exception:
            _hp = mesh.vertices
        if len(_hp) > 96:
            _hp = _hp[np.random.default_rng(0).choice(len(_hp), 96, replace=False)]
        _meas = _measured_point(ceil_dir.parent, cam, seg)
        if _meas is not None:
            print(f"  [{obj_type}] VGGT puts its pixels at ({_meas[0]:.2f},{_meas[1]:.2f},{_meas[2]:.2f})")
        # The generated mesh is not always upright (e.g. a pendant came
        # out lying on its side, 1.95 m long horizontally, so no hanging pose matched
        # its tall cord-and-shade box).  Try each mesh axis as "up" and keep the one
        # whose projection fits the photo box best.
        _c, _s_ = 0.0, 1.0
        _ups = [np.eye(3),
                np.array([[1, 0, 0], [0, _c, -_s_], [0, _s_, _c]], float),    # z up
                np.array([[_c, -_s_, 0], [_s_, _c, 0], [0, 0, 1]], float)]    # x up
        _best = None
        for _Ru in _ups:
            _f = _fit_to_box(box, np.asarray(_hp, float) @ _Ru.T, pos, right, up_c, fwd, fx, cx,
                             cy, W, H, ceiling_h, room_w, room_d, measured_xyz=_meas)
            if _f is not None and (_best is None or _f[3] < _best[0][3]):
                _best = (_f, _Ru)
        _fit, _R_up = (_best if _best is not None else (None, np.eye(3)))
        if _best is not None and not np.allclose(_R_up, np.eye(3)):
            ext = np.abs(_R_up) @ np.asarray(ext, float)
            print(f"  [{obj_type}] mesh was not upright — hung with another axis up "
                  f"(fits the photo box best)")
    else:
        _R_up = np.eye(3)
    _top_y = ceiling_h
    if _fit is not None and _fit[3] < 0.05:
        anchor = np.array([_fit[0], ceiling_h, _fit[1]])
        s = _fit[2]
        _top_y = _fit[4]
        width_m = float(max(ext[0], ext[2])) * s
        print(f"  [{obj_type}] fitted to its photo box: ceiling point ({_fit[0]:.2f},{_fit[1]:.2f}), "
              f"{float(ext[0]) * s:.2f} x {float(ext[1]) * s:.2f} m, hanging {ceiling_h - _top_y:.2f} m "
              f"below the ceiling (residual {_fit[3]:.4f})")
    else:
        if _fit is not None:
            print(f"  [{obj_type}] box fit residual {_fit[3]:.3f} too high — silhouette estimate kept")
        horiz = float(max(ext[0], ext[2])) or 1.0
        s = width_m / horiz
        # Don't let the resulting vertical drop exceed the plausible cap.
        b = _size_bounds(obj_type)
        if ext[1] * s > b["drop"][1]:
            s = b["drop"][1] / (float(ext[1]) or 1.0)
    scale = [s, s, s]

    print(f"  [{obj_type}] anchor=({anchor[0]:.2f},{ceiling_h:.2f},{anchor[2]:.2f}) "
          f"w={width_m:.2f}m drop≈{ext[1]*s:.2f}m scale×{s:.3f}")

    return {
        "index":        seg.get("index"),
        "type":         obj_type,
        "glb_path":     str(glb_path),
        "scale":        scale,
        "rotation_3x3": (_R_up if (_fit is not None and _fit[3] < 0.05) else np.eye(3)).tolist(),
        "position_m":   [float(anchor[0]), float(_top_y), float(anchor[2])],
        "drop_rod_m":   round(float(ceiling_h - _top_y), 3),
        "ceiling_h":    float(ceiling_h),
    }


def _ceiling_transform(mesh, scale: np.ndarray, R: np.ndarray,
                       pos: np.ndarray) -> np.ndarray:
    """Scale + rotate the mesh, then translate so its TOP meets the ceiling and
    its horizontal centroid sits at (pos.x, pos.z).  The fixture hangs DOWN from
    pos.y (= ceiling height)."""
    verts = mesh.vertices.astype(np.float64).copy()
    # Centre XZ, drop to local origin at top.
    cx = (verts[:, 0].min() + verts[:, 0].max()) / 2.0
    cz = (verts[:, 2].min() + verts[:, 2].max()) / 2.0
    verts[:, 0] -= cx
    verts[:, 2] -= cz
    verts = verts * scale[np.newaxis, :]
    verts = verts @ R.T
    # Anchor the TOP of the mesh to y = pos[1] (ceiling), hang downward.
    top = float(verts[:, 1].max())
    verts[:, 1] += (pos[1] - top)
    # Re-centre XZ after rotation and translate to the anchor XZ.
    rcx = (verts[:, 0].min() + verts[:, 0].max()) / 2.0
    rcz = (verts[:, 2].min() + verts[:, 2].max()) / 2.0
    verts[:, 0] += pos[0] - rcx
    verts[:, 2] += pos[2] - rcz
    return verts


# ── Render / composite (textured pyrender, matched to furniture compositor) ───

def render_ceiling_pyrender(output_dir: Path, camera: dict, placements: list[dict],
                            base_image_path: Path | None = None,
                            out_path: Path | None = None,
                            render_scale: int = 2) -> Path | None:
    import os
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    try:
        import pyrender  # noqa: F401
    except Exception as e:
        print(f"[ceil_render] pyrender unavailable ({e}) — skipping composite")
        return None
    import trimesh
    from PIL import Image
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    out_root = Path(output_dir)
    ceil_dir = out_root / "ceiling"

    # Base background: prefer the most complete scene render available so the
    # pendant composites over the furnished room.
    if base_image_path is not None:
        base_path = Path(base_image_path)
    else:
        cands = [
            # Prefer the most complete furnished render so the ceiling fixture
            # composites on TOP of furniture + decorations.  The decoration
            # stage runs after ceiling, so its render is the newest; layering
            # the pendant over it yields a final image with everything.
            out_root / "decorations" / "placements" / "render_decorations_placed.png",
            out_root / "furniture" / "render_furniture_placed.png",
            out_root / "wall_mounted" / "placements" / "render_objects_placed_ref_texture.png",
            out_root / "wall_mounted" / "placements" / "render_objects_placed.png",
            out_root / "render_ref_texture.png",
            out_root / "render_final.png",
            out_root / "render.png",
        ]
        base_path = next((p for p in cands if p.exists()), None)
    if base_path is None or not Path(base_path).exists():
        print("[ceil_render] no base render found — skipping")
        return None
    print(f"[ceil_render] Base render: {Path(base_path).name}")

    base_img = Image.open(base_path).convert("RGB")
    W0, H0 = base_img.size
    W, H = W0 * render_scale, H0 * render_scale
    if render_scale != 1:
        base_img = base_img.resize((W, H), Image.LANCZOS)
    base_arr = np.array(base_img, dtype=np.uint8)

    pos, right, up_c, fwd, _fx, _cx, _cy, _W, _H = _camera_basis(camera)
    hfov = float(camera["hfov_deg"])
    fx = W / (2.0 * math.tan(math.radians(hfov / 2.0)))
    yfov = 2.0 * math.atan((H / 2.0) / fx)

    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = up_c
    pose[:3, 2] = -fwd
    pose[:3, 3] = pos

    pr_scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0, 0.0],
                              ambient_light=[0.9, 0.9, 0.9])
    n_added = 0
    for p in placements:
        gp = Path(p["glb_path"])
        if not gp.exists():
            continue
        try:
            loaded = trimesh.load(str(gp), force="scene")
            subs = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]
            mesh = max(subs, key=lambda g: len(g.faces))
        except Exception as e:
            print(f"[ceil_render] load failed {gp.name}: {e}")
            continue

        scale = np.array(p["scale"],        dtype=np.float64)
        R     = np.array(p["rotation_3x3"], dtype=np.float64)
        posv  = np.array(p["position_m"],   dtype=np.float64)
        verts = _ceiling_transform(mesh, scale, R, posv)

        # Brighten the dark baked albedo (same approach as the furniture
        # compositor — keep the GLB's own UV atlas, just lift the tone).
        visual = mesh.visual
        try:
            mat = getattr(mesh.visual, "material", None)
            tex = getattr(mat, "baseColorTexture", None) if mat is not None else None
            if tex is not None and getattr(mesh.visual, "uv", None) is not None:
                tarr = np.asarray(tex, dtype=np.float32)
                m = float(tarr[..., :3].mean()) or 1.0
                gain = float(np.clip(120.0 / m, 1.0, 2.2))
                if gain > 1.01:
                    tarr[..., :3] = np.clip(tarr[..., :3] * gain, 0, 255)
                    visual = TextureVisuals(
                        uv=np.array(mesh.visual.uv),
                        material=PBRMaterial(
                            baseColorTexture=Image.fromarray(tarr.astype(np.uint8)),
                            metallicFactor=0.0, roughnessFactor=1.0),
                    )
        except Exception:
            visual = mesh.visual

        placed = trimesh.Trimesh(vertices=verts, faces=mesh.faces,
                                 visual=visual, process=False)
        try:
            pr_scene.add(pyrender.Mesh.from_trimesh(placed, smooth=False), pose=np.eye(4))
            n_added += 1
        except Exception as e:
            print(f"[ceil_render] skip {p.get('type')}: {e}")

    if n_added == 0:
        print("[ceil_render] no renderable ceiling geometry — skipping")
        return None

    pr_scene.add(pyrender.PerspectiveCamera(yfov=yfov, aspectRatio=W / H,
                                            znear=0.05, zfar=100.0), pose=pose)
    pr_scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=3.5), pose=pose)

    r = pyrender.OffscreenRenderer(viewport_width=W, viewport_height=H)
    try:
        color, depth = r.render(pr_scene)
    finally:
        r.delete()

    # ── Occluder depth pass: correct z-buffering ────────────────────────────
    # The fixture above was rendered ALONE, so `depth>0` pastes it on top of the
    # photo everywhere it projects — even where a wall/furniture is in front of
    # it. Render the room shell + furniture (depth only) and drop fixture pixels
    # that sit *behind* that geometry, so the pendant is properly occluded. The
    # photo base is kept as the background (real windows etc.), so this gives
    # correct z-buffer AND correct background.
    occ_depth = None
    try:
        from lighting_module.render_pyrender import _add_glb, _add_room, _add_wall_mounted
        occ = pyrender.Scene(bg_color=[0.0, 0.0, 0.0, 0.0], ambient_light=[0.0, 0.0, 0.0])
        _add_room(occ, out_root)
        _add_wall_mounted(occ, out_root)
        for cand in (out_root / "decorations" / "placements" / "scene_with_decoration.glb",
                     out_root / "furniture" / "scene_with_furniture.glb"):
            if cand.exists() and _add_glb(occ, cand):
                break
        occ.add(pyrender.PerspectiveCamera(yfov=yfov, aspectRatio=W / H,
                                           znear=0.05, zfar=100.0), pose=pose)
        ro = pyrender.OffscreenRenderer(viewport_width=W, viewport_height=H)
        try:
            occ_depth = ro.render(occ, flags=pyrender.constants.RenderFlags.DEPTH_ONLY)
        finally:
            ro.delete()
    except Exception as e:
        print(f"[ceil_render] occluder pass failed ({e}); compositing without z-test")
        occ_depth = None

    mask = depth > 0
    if occ_depth is not None:
        occluded = (occ_depth > 0) & (occ_depth < depth - 2e-3)
        n_occ = int((mask & occluded).sum())
        mask = mask & ~occluded
        if n_occ:
            print(f"[ceil_render] z-buffer: hid {n_occ} occluded fixture px")
    out = base_arr.copy()
    out[mask] = color[mask, :3]

    if out_path is None:
        out_path = ceil_dir / "render_ceiling_placed.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(str(out_path))
    print(f"[ceil_render] textured composite → {out_path}  "
          f"({n_added} geoms, {W}×{H}, {int(mask.sum())} fixture px)")
    return out_path


def _save_scene_glb(placements: list[dict], out_path: Path) -> None:
    """Save the placed fixtures (world-space) as a combined GLB for downstream
    use (lighting / full-scene assembly)."""
    import trimesh
    scene = trimesh.Scene()
    for p in placements:
        gp = Path(p["glb_path"])
        if not gp.exists():
            continue
        try:
            loaded = trimesh.load(str(gp), force="scene")
            subs = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]
            mesh = max(subs, key=lambda g: len(g.faces))
            verts = _ceiling_transform(mesh, np.array(p["scale"], dtype=np.float64),
                                       np.array(p["rotation_3x3"], dtype=np.float64),
                                       np.array(p["position_m"], dtype=np.float64))
            scene.add_geometry(trimesh.Trimesh(vertices=verts, faces=mesh.faces,
                                               visual=mesh.visual, process=False),
                               geom_name=f"ceiling_{p.get('index')}_{p.get('type')}")
        except Exception as e:
            print(f"[ceil_place] scene-glb skip {gp.name}: {e}")
    if len(scene.geometry):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        scene.export(str(out_path))
        print(f"[ceil_place] scene GLB → {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def run(output_dir: str | Path, image_path: str | Path | None = None,
        use_vlm: bool = True, base_image_path: str | Path | None = None) -> Path:
    out_root = Path(output_dir)
    ceil_dir = out_root / "ceiling"
    results_p = ceil_dir / "segment_results.json"
    if not results_p.exists():
        raise FileNotFoundError(
            f"segment_results.json not found — run segment_ceiling_objects first.\n"
            f"Expected: {results_p}"
        )

    cam = _load_camera(out_root)
    room_w, room_d, ceiling_h = _load_room(out_root)
    print(f"[ceil_place] room {room_w:.1f}×{room_d:.1f} m, ceiling {ceiling_h:.2f} m")

    with open(results_p) as f:
        data = json.load(f)
    segments = data.get("segments", [])
    if not segments:
        print("[ceil_place] No segments — nothing to place.")
        return ceil_dir

    placements: list[dict] = []
    # The single (or LARGEST) ceiling fixture is the room's main/central light →
    # centre it; any additional fixtures are secondary and kept at their own
    # silhouette position (a room can have a central chandelier + a side pendant).
    def _box_area(s):
        b = s.get("box_px") or [0, 0, 0, 0]
        return (b[2] - b[0]) * (b[3] - b[1])
    _main_idx = max(range(len(segments)), key=lambda i: _box_area(segments[i])) if segments else -1
    for _si, seg in enumerate(segments):
        _is_main = (_si == _main_idx)
        print(f"[ceil_place] {seg.get('index'):02d} {seg.get('type')}"
              f"{' (main → centre)' if _is_main else ' (secondary → silhouette)'}")
        pl = _build_placement(seg, ceil_dir, cam, room_w, room_d, ceiling_h, center_it=_is_main)
        if pl is not None:
            placements.append(pl)
            seg["placement"] = {
                "position_m":   pl["position_m"],
                "scale":        pl["scale"],
                "rotation_3x3": pl["rotation_3x3"],
            }

    if not placements:
        print("[ceil_place] No fixtures could be placed.")
        with open(results_p, "w") as f:
            json.dump(data, f, indent=2)
        return ceil_dir

    # Persist placements back into the results JSON.
    with open(results_p, "w") as f:
        json.dump(data, f, indent=2)

    _save_scene_glb(placements, ceil_dir / "scene_with_ceiling.glb")
    render_ceiling_pyrender(out_root, cam, placements,
                            base_image_path=Path(base_image_path) if base_image_path else None)
    print(f"[ceil_place] placed {len(placements)} ceiling fixture(s) → {ceil_dir}")
    return ceil_dir


def main():
    ap = argparse.ArgumentParser(description="Place ceiling fixtures hanging from the ceiling.")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--image", default=None)
    ap.add_argument("--base-render", default=None)
    ap.add_argument("--no-vlm", action="store_true")
    args = ap.parse_args()
    run(output_dir=args.output_dir, image_path=args.image,
        use_vlm=not args.no_vlm, base_image_path=args.base_render)


if __name__ == "__main__":
    main()
