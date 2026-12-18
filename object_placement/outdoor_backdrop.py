"""Outdoor buildings as facades (12-18, outdoor mode only).

Each building the segmenter put in the "background" level becomes one vertical
facade at its measured depth, textured from the photo:
  * plane: RANSAC vertical plane through the building's VGGT points (room frame,
    metric scale from scale_fusion's ground-only factor), normal turned to the camera;
  * extent: every mask pixel's camera ray intersected with that plane (rays, not the
    noisy points), so the facade covers exactly the building's silhouette; bottom at
    the ground;
  * texture: the photo (the empty-scene reference if present) projected onto the
    plane; alpha = the building mask, plus foreground objects (cars, trees) in front
    of it below its roofline, so nothing behind them is left as a hole.
Writes background/backdrop.glb (+ backdrop.json, backdrop_overlay.png).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def _proj_fn(cam, W, H):
    pos = np.array(cam["position_m"], float)
    f = np.array(cam["look_at_m"], float) - pos; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1.0, 0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    fx = (W / 2) / math.tan(math.radians(float(cam["hfov_deg"])) / 2)

    def proj(X):
        d = X - pos; z = d @ f
        with np.errstate(divide="ignore", invalid="ignore"):
            px = W / 2 + fx * (d @ r) / z
            py = H / 2 - fx * (d @ u) / z
        return px, py, z

    def ray(px, py):
        D = f[None] + ((px - W / 2) / fx)[:, None] * r - ((py - H / 2) / fx)[:, None] * u
        return D
    return proj, ray, pos


def _ransac_vertical_plane(P, iters=400, seed=0):
    rng = np.random.default_rng(seed)
    xz = P[:, [0, 2]]
    dist0 = np.median(np.linalg.norm(xz - xz.mean(0), axis=1)) + 1e-6
    best, best_n = None, -1
    for _ in range(iters):
        a, b = xz[rng.choice(len(xz), 2, replace=False)]
        t = b - a; L = np.linalg.norm(t)
        if L < 1e-3:
            continue
        n = np.array([-t[1], t[0]]) / L
        d = (xz - a) @ n
        thr = max(0.05, 0.04 * dist0)
        inl = np.abs(d) < thr
        if inl.sum() > best_n:
            best_n, best = inl.sum(), inl
    Q = xz[best]; c = Q.mean(0)
    _, _, Vt = np.linalg.svd(Q - c)
    t = Vt[0]; n = np.array([-t[1], t[0]])
    return np.array([n[0], 0.0, n[1]]), np.array([c[0], 0.0, c[1]]), best.mean()


def run(out_dir: str | Path, ref_image: str | Path, verbose: bool = True) -> Path | None:
    import trimesh
    from floorplan import scale_fusion as SF
    out = Path(out_dir)
    seg_p = out / "background" / "segment_results.json"
    if not seg_p.exists():
        print("[backdrop] no background/segment_results.json — no buildings"); return None
    segs = json.loads(seg_p.read_text()).get("segments", [])
    if not segs:
        print("[backdrop] no buildings detected"); return None
    cam = json.loads((out / "camera_vggt.json").read_text())
    lo, hi = SF._mesh_bounds(out / "walls.obj")
    ground = float(lo[1])

    src = out / "empty_room_ref.png"
    photo = Image.open(src if src.exists() else ref_image).convert("RGB")
    Wp, Hp = photo.size
    ph = np.asarray(photo).astype(np.float32)

    def _mask(d, f):
        m = Image.open(out / d / "segmented" / f)
        a = np.asarray(m.convert("RGBA"))[..., 3] if m.mode in ("RGBA", "LA") else np.asarray(m.convert("L"))
        return np.asarray(Image.fromarray((a > 127).astype(np.uint8) * 255).resize((Wp, Hp))) > 0

    fg = np.zeros((Hp, Wp), bool)
    for d in ("furniture", "decorations"):
        sp = out / d / "segment_results.json"
        if sp.exists():
            for s in json.loads(sp.read_text()).get("segments", []):
                if s.get("mask_file") and (out / d / "segmented" / s["mask_file"]).exists():
                    fg |= _mask(d, s["mask_file"])

    P, k, (h, w) = SF._vggt_points_in_room(out, cam, lo, hi, None, step=2)
    proj, ray, pos = _proj_fn(cam, Wp, Hp)
    import cv2

    scene = trimesh.Scene(); info = []; overlay = np.asarray(photo).copy()
    for s in segs:
        if not s.get("mask_file"):
            continue
        M = _mask("background", s["mask_file"])
        if M.sum() < 500:
            continue
        Ms = np.asarray(Image.fromarray(M.astype(np.uint8) * 255).resize((w, h))) > 0
        Ms = cv2.erode(Ms.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        pts = P[Ms]; pts = pts[np.isfinite(pts).all(1)]
        pts = pts[pts[:, 1] > ground + 0.5]               # facade, not the pavement at its foot
        if len(pts) < 200:
            print(f"  [backdrop] {s.get('label')}: too few depth points — skipped"); continue
        n, c, frac = _ransac_vertical_plane(pts)
        if (pos - c) @ n < 0:
            n = -n                                          # face the camera
        t = np.cross([0, 1.0, 0], n); t /= np.linalg.norm(t)
        # extent: mask pixels' rays on the plane
        ys, xs = np.nonzero(M)
        sel = np.random.default_rng(0).choice(len(xs), min(len(xs), 40000), replace=False)
        D = ray(xs[sel] + .5, ys[sel] + .5)
        den = D @ n; ok = np.abs(den) > 1e-6
        tt = ((c - pos) @ n) / np.where(ok, den, 1)
        X = pos + tt[:, None] * D; ok &= tt > 0
        X = X[ok]
        sa = X @ t; ya = X[:, 1]
        s0, s1 = np.percentile(sa, [0.5, 99.5]); top = float(np.percentile(ya, 99.7))
        c0 = c - (c @ t) * t                                 # plane point with s = 0
        dist = float(np.linalg.norm((c - pos)[[0, 2]]))
        Wq, Hq = s1 - s0, top - ground
        if Wq <= 0.5 or Hq <= 0.5:
            continue
        # texture by projection
        TW = 1024; TH = int(np.clip(TW * Hq / Wq, 64, 2048))
        gs = s0 + (np.arange(TW) + .5) / TW * Wq
        gy = top - (np.arange(TH) + .5) / TH * Hq
        SS, YY = np.meshgrid(gs, gy)
        Xg = c0[None, None] + SS[..., None] * t + (YY - c0[1])[..., None] * np.array([0, 1.0, 0])
        px, py, z = proj(Xg.reshape(-1, 3))
        mx = px.reshape(TH, TW).astype(np.float32); my = py.reshape(TH, TW).astype(np.float32)
        rgb = cv2.remap(ph, mx - .5, my - .5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Md = cv2.dilate(M.astype(np.uint8), np.ones((5, 5), np.uint8))
        a_b = cv2.remap(Md.astype(np.float32), mx - .5, my - .5, cv2.INTER_NEAREST, borderValue=0) > 0.5
        a_f = cv2.remap(fg.astype(np.float32), mx - .5, my - .5, cv2.INTER_NEAREST, borderValue=0) > 0.5
        # roofline per texture column: foreground fills holes only below it
        has = a_b.any(0); first = np.where(has, a_b.argmax(0), TH)
        below = np.arange(TH)[:, None] >= first[None, :]
        alpha = (a_b | (a_f & below)) & (z.reshape(TH, TW) > 0)
        tex = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), (alpha * 255).astype(np.uint8)])
        V = np.array([c0 + s0 * t + (ground - c0[1]) * np.array([0, 1.0, 0]),
                      c0 + s1 * t + (ground - c0[1]) * np.array([0, 1.0, 0]),
                      c0 + s1 * t + (top - c0[1]) * np.array([0, 1.0, 0]),
                      c0 + s0 * t + (top - c0[1]) * np.array([0, 1.0, 0])])
        F = np.array([[0, 1, 2], [0, 2, 3]])
        if np.cross(V[1] - V[0], V[2] - V[0]) @ n < 0:
            F = F[:, ::-1]
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(tex, "RGBA"), alphaMode="MASK", alphaCutoff=0.5,
            doubleSided=True, metallicFactor=0.0, roughnessFactor=0.9)
        m = trimesh.Trimesh(V, F, visual=trimesh.visual.TextureVisuals(uv=uv, material=mat),
                            process=False)
        name = f"backdrop_{s.get('index', len(info)):02d}_{s.get('type', 'building')}"
        scene.add_geometry(m, geom_name=name)
        info.append({"name": name, "label": s.get("label"), "dist_m": round(dist, 2),
                     "width_m": round(Wq, 2), "height_m": round(Hq, 2),
                     "normal": n.round(3).tolist(), "plane_inlier_frac": round(float(frac), 3)})
        q = np.array([proj(v[None]) for v in V])[:, :2, 0].astype(np.int32)
        cv2.polylines(overlay, [q.reshape(-1, 1, 2)], True, (255, 0, 0), 3)
        if verbose:
            print(f"  [backdrop] {s.get('label')}: facade {Wq:.1f} × {Hq:.1f} m at {dist:.1f} m "
                  f"(plane inliers {frac:.0%})")
    if not info:
        return None
    gp = out / "background" / "backdrop.glb"
    gp.write_bytes(scene.export(file_type="glb"))
    (out / "background" / "backdrop.json").write_text(json.dumps(
        {"facades": info, "max_dist_m": max(i["dist_m"] for i in info)}, indent=2))
    Image.fromarray(overlay).save(out / "background" / "backdrop_overlay.png")
    print(f"[backdrop] {len(info)} building facade(s) → {gp}")
    return gp
