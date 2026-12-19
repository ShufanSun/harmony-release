"""Pixel-level fit of the room box and camera to the photo's wall regions.

The camera candidates are judged coarsely (camera_vlm_check: is each wall on the
right side?) and may be a blend of two candidates, so the rendered corners can sit
tens of pixels off the photo's corners (e.g. the back corners can land tens of
pixels outside the photo's, the back floor line too high).  Nothing measured that
residual.

VGGT's per-pixel normals segment the photo cleanly into its surfaces (left wall,
back wall, right wall, floor, ceiling).  This labels the photo's pixels by surface
(prototype normal of each surface = median photo normal where the current camera
already renders that surface; pixels covered by segmented objects are ignored),
then adjusts camera x/z, yaw, pitch, field of view and the room's width
so the room box rendered through the camera covers the same regions (mean IoU over
the surfaces).  Camera height and room height stay fixed: together with the rest
they would only rescale the whole scene, which the room-scale stage decides.

Room depth is not fitted (the front wall is behind the camera); it only grows to
keep the camera inside.  Writes the fitted camera into camera_vggt.json /
camera.json and moves the walls' right and front planes in walls.obj (+ openings
meshes) to the fitted width/depth;
the pre-fit files are kept as *.prefit.  layout_fit.json records the IoU before and
after.  A fit that does not improve the IoU by at least 0.01 is not applied.
SCENEWEAVE_LAYOUT_FIT=0 turns it off.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

_LABELS = ("left", "back", "right", "floor", "ceiling", "front")
_RES = 192


def _box(run: Path):
    V = np.array([[float(x) for x in l.split()[1:4]]
                  for l in open(run / "walls.obj") if l.startswith("v ")])
    return V.min(0), V.max(0)


def _axes(pos, look, up=(0, 1, 0)):
    f = np.asarray(look, float) - np.asarray(pos, float); f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f)
    return r, u, f


def _render_labels(pos, yaw, pitch, hfov, lo, hi, res=_RES):
    """Surface index of every pixel for a camera inside the axis-aligned box."""
    f = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])
    r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    fx = res / (2 * np.tan(hfov / 2))
    js, is_ = np.meshgrid(np.arange(res) + 0.5, np.arange(res) + 0.5)
    d = (f[None, None] + ((js - res / 2) / fx)[..., None] * r[None, None]
         - ((is_ - res / 2) / fx)[..., None] * u[None, None])
    p = np.asarray(pos, float)
    big = 1e9
    t = np.full(d.shape[:2] + (6,), big)
    with np.errstate(divide="ignore", invalid="ignore"):
        # left x=lo0, right x=hi0, floor y=lo1, ceiling y=hi1, back z=lo2, front z=hi2
        for k, (ax, val) in enumerate([(0, lo[0]), (2, lo[2]), (0, hi[0]), (1, lo[1]), (1, hi[1]), (2, hi[2])]):
            tt = (val - p[ax]) / d[..., ax]
            t[..., k] = np.where(tt > 1e-6, tt, big)
    return np.argmin(t, axis=-1)        # 0 left, 1 back, 2 right, 3 floor, 4 ceiling, 5 front


def _cam_params(cam):
    p = np.asarray(cam["position_m"], float); L = np.asarray(cam["look_at_m"], float)
    f = (L - p) / np.linalg.norm(L - p)
    yaw = float(np.arctan2(f[0], -f[2])); pitch = float(np.arcsin(np.clip(f[1], -1, 1)))
    return p, yaw, pitch, np.radians(float(cam["hfov_deg"]))


_CONTAINERS = ("shelf", "bookcase", "bookshelf", "cabinet", "cupboard", "rack", "wardrobe",
               "dresser", "sideboard", "counter", "hutch", "display")


def _object_mask(run: Path, H, W):
    """Pixels covered by segmented objects.  Shelves and cabinets are masked by their
    whole outline (convex hull): their segment may be only the boards, and the books
    and bottles between them would otherwise be read as wall or floor."""
    import cv2
    m = np.zeros((H, W), bool)
    for d in ("furniture", "wall_mounted", "decorations", "ceiling"):
        for f in (run / d / "segmented").glob("*_mask.png") if (run / d / "segmented").exists() else []:
            try:
                a = np.array(Image.open(f).convert("RGBA").resize((W, H)))
                mk = (a[..., 3] > 127) if a[..., 3].std() > 0 else (a[..., :3].max(-1) > 127)
                if any(k in f.name.lower() for k in _CONTAINERS) and mk.sum() > 20:
                    pts = np.argwhere(mk)[:, ::-1].astype(np.int32)
                    hull = cv2.convexHull(pts)
                    fill = np.zeros((H, W), np.uint8)
                    cv2.fillConvexPoly(fill, hull, 1)
                    mk = mk | fill.astype(bool)
                m |= mk
            except Exception:
                pass
    return m


def _height_gate(run: Path, cam, lo, hi, obj, res=_RES):
    """Which surface each photo pixel can be, from where VGGT puts it in the room:
    floor only near floor height (a desk top faces up like the floor but is 0.75 m
    up), ceiling only near the ceiling, a wall only near that wall's plane.  Returns
    a (res, res, 6) bool array, or None without VGGT depth."""
    try:
        from floorplan.scale_fusion import _vggt_points_in_room
        P, k, (h, w) = _vggt_points_in_room(run, cam, lo, hi,
                                            np.array(Image.fromarray(obj.astype(np.uint8) * 255).resize((1024, 1024))) > 0,
                                            step=4)
        if not np.isfinite(k):
            return None
    except Exception:
        return None
    def rs(a):
        return np.array(Image.fromarray(a.astype(np.float32)).resize((res, res), Image.NEAREST))
    X, Y, Z = rs(P[..., 0]), rs(P[..., 1]), rs(P[..., 2])
    Hr = float(hi[1] - lo[1]); Wr = float(hi[0] - lo[0]); Dr = float(hi[2] - lo[2])
    g = np.zeros((res, res, 6), bool)
    g[..., 0] = np.abs(X - lo[0]) < 0.2 * Wr            # left wall
    g[..., 1] = np.abs(Z - lo[2]) < 0.2 * Dr            # back wall
    g[..., 2] = np.abs(X - hi[0]) < 0.2 * Wr            # right wall
    g[..., 3] = (Y - lo[1]) < 0.12 * Hr                 # floor
    g[..., 4] = (hi[1] - Y) < 0.12 * Hr                 # ceiling
    g[..., 5] = np.abs(Z - hi[2]) < 0.2 * Dr            # front wall
    return g


def _iou(lab, ref, valid):
    s = []
    for k in range(6):
        a = (lab == k) & valid; b = (ref == k) & valid
        u = (a | b).sum()
        if b.sum() > 0.01 * valid.sum():
            s.append((a & b).sum() / max(u, 1))
    return float(np.mean(s)) if s else 0.0


def fit(run, verbose: bool = True, apply: bool = True) -> dict | None:
    if os.environ.get("SCENEWEAVE_LAYOUT_FIT", "1") == "0":
        return None
    from scipy.optimize import minimize
    run = Path(run)
    cp = run / "camera_vggt.json"
    npth = run / "vggt" / "normal_0.npy"
    if not cp.exists() or not npth.exists() or not (run / "walls.obj").exists():
        return None
    cam = json.loads(cp.read_text())
    lo, hi = _box(run)
    N = np.load(npth).astype(np.float32)
    N = N / (np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9)
    Ns = np.array(Image.fromarray(((N * 0.5 + 0.5) * 255).astype(np.uint8)).resize((_RES, _RES),
                  Image.NEAREST)).astype(np.float32) / 127.5 - 1.0
    Ns /= np.linalg.norm(Ns, axis=-1, keepdims=True) + 1e-9
    obj = _object_mask(run, _RES, _RES)
    p0, yaw0, pitch0, hfov0 = _cam_params(cam)
    lab0 = _render_labels(p0, yaw0, pitch0, hfov0, lo, hi)
    # surface prototypes from where the current camera already agrees broadly
    protos = {}
    for k in range(6):
        sel = (lab0 == k) & ~obj
        if sel.sum() > 50:
            v = np.median(Ns[sel], axis=0); protos[k] = v / (np.linalg.norm(v) + 1e-9)
    if len(protos) < 3:
        return None
    ks = sorted(protos); P = np.stack([protos[k] for k in ks])
    dots = Ns.reshape(-1, 3) @ P.T
    best = np.argmax(dots, 1); conf = dots.max(1)
    # prototypes of two different surfaces must differ; a pixel close to none is unknown
    ref = np.array(ks)[best].reshape(_RES, _RES)
    valid = (conf.reshape(_RES, _RES) > 0.85) & ~obj
    # refine prototypes once from the photo's own labels
    for k in ks:
        sel = valid & (ref == k)
        if sel.sum() > 50:
            v = np.median(Ns[sel], axis=0); protos[k] = v / (np.linalg.norm(v) + 1e-9)
    P = np.stack([protos[k] for k in ks]); dots = Ns.reshape(-1, 3) @ P.T
    ref = np.array(ks)[np.argmax(dots, 1)].reshape(_RES, _RES)
    valid = (dots.max(1).reshape(_RES, _RES) > 0.85) & ~obj
    gate = _height_gate(run, cam, lo, hi, obj) if os.environ.get("SCENEWEAVE_LAYOUT_FIT_GATE", "1") != "0" else None
    if gate is not None:
        n_before = int(valid.sum())
        valid &= np.take_along_axis(gate, ref[..., None], axis=-1)[..., 0]
        if verbose:
            print(f"[layout_fit] height/plane gate kept {int(valid.sum())}/{n_before} labelled pixels")
    if valid.sum() < 0.08 * _RES * _RES:
        if verbose:
            print(f"[layout_fit] too few bare wall/floor pixels ({int(valid.sum())}) — not fitting")
        return {"iou_before": None, "iou_after": None, "applied": False, "reason": "too little visible wall"}
    iou0 = _iou(lab0, ref, valid)

    W0 = float(hi[0] - lo[0]); D0 = float(hi[2] - lo[2])

    def unpack(x):
        cx, cz, yaw, pitch, hfov, w = x
        pos = np.array([cx, p0[1], cz])
        # the front wall is behind the camera: the photo says nothing about depth,
        # so it only grows when the camera would otherwise leave the room
        dd = max(D0, float(cz - lo[2]) + 0.3)
        hi2 = np.array([lo[0] + w, hi[1], lo[2] + dd])
        return pos, yaw, pitch, hfov, hi2

    def loss(x):
        pos, yaw, pitch, hfov, hi2 = unpack(x)
        if (hi2[0] - lo[0]) < 0.5 * W0 or (hi2[0] - lo[0]) > 1.6 * W0 or not (lo[0] + 0.05 < pos[0] < hi2[0] - 0.05) \
                or not (lo[2] + 0.2 < pos[2]) or not (np.radians(25) < hfov < np.radians(110)) \
                or abs(yaw - yaw0) > np.radians(15) or abs(pitch - pitch0) > np.radians(12):
            return 2.0
        return 1.0 - _iou(_render_labels(pos, yaw, pitch, hfov, lo, hi2), ref, valid)

    x0 = np.array([p0[0], p0[2], yaw0, pitch0, hfov0, W0])
    steps = np.array([0.15 * W0, 0.15 * D0, np.radians(3), np.radians(3), np.radians(4), 0.12 * W0])
    best_x, best_l = x0, loss(x0)
    # several starts (pitch and field of view): a single descent from the current
    # camera can stop in a local minimum
    for dp in (0.0, -5.0, 5.0):
        for dh in (0.0, -8.0, 8.0):
            xs = x0.copy(); xs[3] += np.radians(dp); xs[4] += np.radians(dh)
            if loss(xs) >= 2.0:
                continue
            st = steps.copy(); cur_x, cur_l = xs, loss(xs)
            for rnd in range(3):
                sim = np.vstack([cur_x] + [cur_x + np.eye(6)[i] * st[i] * (1 if rnd % 2 == 0 else -1)
                                           for i in range(6)])
                res = minimize(loss, cur_x, method="Nelder-Mead",
                               options={"initial_simplex": sim, "maxiter": 500, "xatol": 1e-4, "fatol": 1e-5})
                if res.fun < cur_l - 1e-6:
                    cur_x, cur_l = res.x, float(res.fun)
                st = st * 0.5
            if cur_l < best_l:
                best_x, best_l = cur_x, cur_l
    iou1 = 1.0 - best_l
    pos, yaw, pitch, hfov, hi2 = unpack(best_x)
    out = {"iou_before": round(iou0, 4), "iou_after": round(iou1, 4),
           "dx_m": round(float(pos[0] - p0[0]), 3), "dz_m": round(float(pos[2] - p0[2]), 3),
           "dyaw_deg": round(float(np.degrees(yaw - yaw0)), 2),
           "dpitch_deg": round(float(np.degrees(pitch - pitch0)), 2),
           "hfov_deg": [round(float(np.degrees(hfov0)), 2), round(float(np.degrees(hfov)), 2)],
           "width_m": [round(W0, 3), round(float(hi2[0] - lo[0]), 3)],
           "depth_m": [round(D0, 3), round(float(hi2[2] - lo[2]), 3)], "applied": False}
    if verbose:
        print(f"[layout_fit] wall-region IoU {iou0:.3f} -> {iou1:.3f}: camera dx {out['dx_m']} dz {out['dz_m']} m, "
              f"yaw {out['dyaw_deg']}°, pitch {out['dpitch_deg']}°, hfov {out['hfov_deg']}, "
              f"width {out['width_m']}, depth {out['depth_m']}")
    # save the label maps for inspection
    try:
        pal = np.array([[230, 50, 50], [40, 190, 60], [50, 110, 240], [240, 140, 20], [190, 70, 220], [240, 220, 40]], np.uint8)
        a = pal[ref]; a[~valid] = 0
        b0 = pal[lab0]; b1 = pal[_render_labels(pos, yaw, pitch, hfov, lo, hi2)]
        Image.fromarray(np.concatenate([a, b0, b1], 1)).resize((3 * 384, 384), Image.NEAREST).save(
            run / "layout_fit.png")
    except Exception:
        pass
    # A low IoU means the photo shows too little bare wall/floor to fit to (shelves,
    # wall pieces and furniture cover almost everything, and a small IoU gain from a
    # large pitch change is not trustworthy).  Then nothing is changed.
    _min = float(os.environ.get("SCENEWEAVE_LAYOUT_FIT_MIN_IOU", "0.8"))
    if iou1 < _min and verbose:
        print(f"[layout_fit] not applied: IoU {iou1:.3f} < {_min} — too little visible wall to fit")
    if apply and iou1 > iou0 + 0.01 and iou1 >= _min:
        f = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])
        dist = float(np.linalg.norm(np.asarray(cam["look_at_m"]) - p0)) or 3.0
        for name in ("camera_vggt.json", "camera.json"):
            q = run / name
            if not q.exists():
                continue
            shutil.copy(q, q.with_suffix(".prefit.json"))
            c = json.loads(q.read_text())
            c["position_m"] = [round(float(v), 4) for v in pos]
            c["look_at_m"] = [round(float(v), 4) for v in pos + f * dist]
            c["hfov_deg"] = round(float(np.degrees(hfov)), 3)
            c["vfov_deg"] = round(float(np.degrees(hfov)), 3) if c.get("width_px") == c.get("height_px") else c.get("vfov_deg")
            c["_layout_fit"] = out
            q.write_text(json.dumps(c, indent=2))
        for m in [run / "walls.obj", run / "openings" / "walls_with_openings.obj",
                  run / "openings" / "walls_with_glass.obj"]:
            if not m.exists():
                continue
            shutil.copy(m, m.with_suffix(".prefit.obj"))
            lines = []
            for l in m.read_text().splitlines(keepends=True):
                if l.startswith("v "):
                    v = np.array([float(x) for x in l.split()[1:4]])
                    # stretch along x and z, keeping the min corner (origin) fixed
                    v[0] = lo[0] + (v[0] - lo[0]) * (hi2[0] - lo[0]) / max(W0, 1e-6)
                    v[2] = lo[2] + (v[2] - lo[2]) * (hi2[2] - lo[2]) / max(D0, 1e-6)
                    lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
                else:
                    lines.append(l)
            m.write_text("".join(lines))
        mp = run / "walls_metadata.json"
        if mp.exists():
            shutil.copy(mp, mp.with_suffix(".prefit.json"))
            md = json.loads(mp.read_text())
            for w in md.get("walls", []) if isinstance(md, dict) else []:
                o = str(w.get("orientation", ""))
                if "length_m" in w:
                    if o in ("back", "front"):
                        w["length_m"] = round(float(hi2[0] - lo[0]), 4)
                    elif o in ("left", "right"):
                        w["length_m"] = round(float(hi2[2] - lo[2]), 4)
            mp.write_text(json.dumps(md, indent=2))
        out["applied"] = True
        if verbose:
            print("[layout_fit] applied: camera and walls updated (pre-fit copies *.prefit.*)")
    (run / "layout_fit.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    import sys
    print(fit(sys.argv[1], apply=len(sys.argv) > 2 and sys.argv[2] == "apply"))
