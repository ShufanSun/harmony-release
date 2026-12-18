"""Camera (+ room width) fitted to VGGT's Manhattan room box: every visible corner and edge.

The floor-first calibration pins ONE back-wall corner to one VGGT pixel; the
other corner and the floor/ceiling line angles are left to whatever the room
dimensions and camera happen to give (bathroom: one corner aligned, the other
far off; 3D-FRONT 004286: the floor lines at a visibly different angle).  When
its side heuristic picks the wrong corner the whole camera is turned onto it.

This module instead:
  * keeps VGGT's estimated frame — yaw/pitch from the Manhattan axes and the FOV
    from VGGT's intrinsics (on 3D-FRONT rooms VGGT's pitch was within 0.6 deg,
    yaw ~1 deg, FOV ~2 deg of GT); the FOV is freed only if the fit with it is
    clearly bad (the Mathes bathroom: VGGT 44 deg vs a ~70 deg photo);
  * maps VGGT's box axes onto the mesh walls the way Stage 1 named them (of the
    four horizontal mappings, the one whose camera direction is closest to the
    Stage-1 camera's), so "back"/"left"/"right" keep their Stage-1 meaning and
    every box corner is paired with its mesh corner without guessing;
  * solves camera position AND the back wall's width so that all in-view
    back-wall corners (floor and ceiling) coincide with VGGT's, and the side
    walls' floor/ceiling lines lie on VGGT's (scale-free line constraints, which
    fix the angles), with weak priors toward the Stage-1 position and width.
    The room height stays at Stage 1's value: it is the metric scale anchor.
Projection = render_room's two-point perspective.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _mesh_bounds(walls_obj: Path) -> tuple[np.ndarray, np.ndarray]:
    vs = [[float(x) for x in l.split()[1:4]] for l in walls_obj.read_text().splitlines()
          if l.startswith("v ")]
    va = np.asarray(vs)
    return va.min(0), va.max(0)


def _project_render(pt: np.ndarray, pos: np.ndarray, fwd: np.ndarray,
                    W: int, H: int, hfov: float) -> np.ndarray | None:
    """Same projection as align_to_walls._project_render / render_room."""
    right = np.cross(fwd, [0.0, 1.0, 0.0]); right /= np.linalg.norm(right) + 1e-12
    fh = np.array([fwd[0], 0.0, fwd[2]]); n = float(np.linalg.norm(fh))
    fh /= n; tilt = fwd[1] / n
    fx = W / (2.0 * np.tan(np.radians(hfov) / 2.0))
    d = pt - pos
    X, Z = float(right @ d), float(fh @ d)
    if Z <= 1e-3:
        return None
    yc = float(d[1]) - tilt * Z
    return np.array([fx * X / Z + W / 2.0, H / 2.0 - fx * yc / Z])


def _outer_planes(res: dict, vggt_dir, frac: float = 0.2, subsample: int = 4) -> dict:
    """Check every room plane against VGGT's surface points and re-pick it if needed.

    estimate_manhattan returns 6 planes even for surfaces it never saw: in the Mathes
    desk photo the ceiling is out of frame and its "ceiling" was a bookshelf shelf
    BELOW the camera; in the bathroom it sat at camera height.  Corners and lines
    built from such a plane drag the fitted room into nonsense (a ceiling line across
    the chalkboard).  So each side of each axis is:
      * observed  — there is a well-supported peak of axis-aligned points beyond the
        camera on that side; the plane is the OUTERMOST such peak (furniture fronts
        and table tops sit inside the room, never beyond its walls/floor), never
        moved inward from the original estimate;
      * unobserved otherwise — returned in res["observed"][k][side] = False so the
        fit ignores every corner and edge that uses it.
    Thresholds are relative to the scene extent: VGGT's units are not metric."""
    from floorplan.vggt_estimates import manhattan as _m
    data = _m._load_outputs(str(vggt_dir), 0)
    K, R, t = data["K"], data["R"], data["t"]
    pts, valid = _m._unproject(data["depth"][::subsample, ::subsample], K, R, t,
                               data["H_orig"], data["W_orig"])
    nrm = data["normals"][::subsample, ::subsample][valid].astype(np.float64)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    axes = np.asarray(res["axes"], float)
    cam_c = -R.T @ t
    v_idx = int(res["v_idx"])
    pv_all = pts @ axes[v_idx]
    ext_v = float(np.percentile(pv_all, 99) - np.percentile(pv_all, 1)) + 1e-9
    planes = dict(res["planes"]); observed = {}; log = []
    for k in range(3):
        a = axes[k]
        pa = pts @ a
        ext = float(np.percentile(pa, 99) - np.percentile(pa, 1)) + 1e-9
        sel = np.abs(nrm @ a) > 0.9
        pts_sel = pts[sel]
        proj = pts_sel @ a
        c = float(cam_c @ a)
        bw, margin = ext / 120.0, 0.08 * ext
        min_sup = max(30, int(0.003 * len(pts)))     # points within ±2.5 bins of the plane
        new, obs = [], []
        for side in (0, 1):
            old = planes[k][side]
            q = proj[proj < c - margin] if side == 0 else proj[proj > c + margin]
            pk = []
            if len(q) >= min_sup:
                edges = np.arange(q.min() - bw, q.max() + 2 * bw, bw)
                h, _ = np.histogram(q, edges)
                hs = np.convolve(h, np.ones(5), "same")          # support = points in a 5-bin window
                pk = [i for i in range(len(hs)) if (i == 0 or hs[i] >= hs[i - 1])
                      and (i == len(hs) - 1 or hs[i] >= hs[i + 1])
                      and hs[i] >= frac * hs.max() and hs[i] >= min_sup]
            if not pk:
                new.append(old); obs.append(False); continue
            if k != v_idx:
                # a WALL spans much of the room's height; a sofa arm or a cabinet side does not
                tall = []
                for i in pk:
                    d_i = float(0.5 * (edges[i] + edges[i + 1]))
                    near = pts_sel[np.abs(proj - d_i) < 2.5 * bw] @ axes[v_idx]
                    if len(near) and float(np.percentile(near, 95) - np.percentile(near, 5)) >= 0.35 * ext_v:
                        tall.append(i)
                pk = tall
                if not pk:
                    new.append(old); obs.append(False); continue
            i = pk[0] if side == 0 else pk[-1]
            d = float(0.5 * (edges[i] + edges[i + 1]))
            d = min(d, old) if side == 0 else max(d, old)
            new.append(d); obs.append(True)
        observed[k] = tuple(obs)
        if (new[0], new[1]) != tuple(planes[k]) or not all(obs):
            log.append(f"ax{k}: {planes[k][0]:.2f},{planes[k][1]:.2f} -> {new[0]:.2f},{new[1]:.2f}"
                       f" seen={obs[0]},{obs[1]}")
        planes[k] = (new[0], new[1])
    corners, edges_ = _m._build_box(axes, planes)
    print("[boxfit] VGGT planes: " + ("; ".join(log) if log else "all observed, unchanged"))
    return dict(res, planes=planes, corners=corners, edges=edges_, observed=observed)


def boxfit_camera(vggt_dir: str | Path, out_dir: str | Path, cam1: dict,
                  prior_px_per_m: float = 15.0, fov_free_rms_px: float = 30.0,
                  force_back: tuple[int, int] | None = None, fov_mode: str = "auto",
                  unseen: list | None = None,
                  prior_px_per_deg: float = 2.0) -> tuple[dict, dict] | None:
    """force_back = (VGGT axis, side) of the plane to treat as the BACK wall (used to
    re-name the walls when the VLM says the labels sit one wall over); default = the
    mapping whose camera direction is closest to Stage 1's.
    fov_mode: "vggt" keeps VGGT's FOV, "free" fits it (soft prior toward Stage 1's
    FOV), "auto" keeps VGGT's unless the fit with it is clearly bad."""
    # Returns (camera dict with ``_boxfit`` metadata incl. ``room_width_m`` — the fitted
    # back-wall width the caller should give walls.obj —, the VGGT Manhattan result).
    from floorplan.vggt_estimates.manhattan import estimate_manhattan
    from scipy.optimize import least_squares

    out_dir = Path(out_dir)
    walls = out_dir / "walls.obj"
    if not walls.exists():
        return None
    res = estimate_manhattan(str(vggt_dir))
    import os
    if os.environ.get("SCENEWEAVE_BOXFIT_OUTER_PLANES", "1") != "0":
        res = _outer_planes(res, vggt_dir)
    axes = np.asarray(res["axes"], float)
    v = int(res["v_idx"])
    planes = res["planes"]
    K, R, t = np.asarray(res["K"], float), np.asarray(res["R"], float), np.asarray(res["t"], float)
    Wv, Hv = int(res["W"]), int(res["H"])
    corners = np.asarray(res["corners"], float)
    f_v = R.T @ np.array([0.0, 0.0, 1.0])
    up_v = axes[v]
    h_idx = [i for i in range(3) if i != v]

    lo, hi = _mesh_bounds(walls)
    W0, Hm = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    p1 = np.asarray(cam1["position_m"], float)
    f1 = np.asarray(cam1["look_at_m"], float) - p1
    f1h = np.array([f1[0], 0.0, f1[2]]); f1h /= np.linalg.norm(f1h) + 1e-12

    # ── choose the axis mapping consistent with Stage 1's wall naming ─────────
    best = None
    for dax in h_idx:
        for s_d in (1.0, -1.0):
            if force_back is not None and (dax != force_back[0] or int(s_d > 0) != force_back[1]):
                continue
            zdir = -s_d * axes[dax]                 # mesh +Z: from back wall toward camera
            xdir = np.cross(up_v, zdir)             # mesh +X (right-handed: X = Y x Z)
            M = np.stack([xdir, up_v, zdir])
            fm = M @ f_v
            if fm[2] >= 0:                          # camera must face the back wall (-Z)
                continue
            fmh = np.array([fm[0], 0.0, fm[2]]); fmh /= np.linalg.norm(fmh) + 1e-12
            score = float(fmh @ f1h)
            if best is None or score > best[0]:
                best = (score, dax, M, fm / np.linalg.norm(fm), s_d)
    if best is None:
        print("[boxfit] no axis mapping faces the back wall" + (f" (forced back {force_back})" if force_back else "")
              + " — no box-fit camera")
        return None
    _, dax, M, fwd_m, best_sd = best
    lax = [i for i in h_idx if i != dax][0]

    def mesh_corner(ci: int, Wr: float) -> np.ndarray:
        """Mesh point of VGGT box corner ci for a room of back-wall width Wr."""
        mp = np.zeros(3)
        for ax in range(3):
            side = (ci >> ax) & 1
            d_this, d_other = planes[ax][side], planes[ax][1 - side]
            if ax == v:
                mp[1] = lo[1] if side == 0 else lo[1] + Hm
                continue
            mi = 0 if ax == lax else 2
            sgn = float(np.sign(M[mi] @ axes[ax]))          # +1 if mesh axis ∥ +axes[ax]
            is_low = sgn * d_this < sgn * d_other
            if mi == 0:
                mp[0] = lo[0] if is_low else lo[0] + Wr
            else:
                mp[2] = lo[2] if is_low else hi[2]
        return mp

    def vggt_px(p_w):
        c = R @ p_w + t
        return None if c[2] <= 1e-3 else (K @ c)[:2] / c[2]

    def in_view(uv, m=0.05):
        return uv is not None and -m * Wv <= uv[0] <= (1 + m) * Wv and -m * Hv <= uv[1] <= (1 + m) * Hv

    ceil_bit = lambda ci: (ci >> v) & 1
    obs = dict(res.get("observed") or {k: (True, True) for k in range(3)})
    for ax_, side_ in (unseen or []):
        o = list(obs[int(ax_)]); o[int(side_)] = False; obs[int(ax_)] = tuple(o)
    seen = lambda ci: all(obs[ax][(ci >> ax) & 1] for ax in range(3))
    pts = []        # (corner index, vggt pixel, weight) — back-wall corners
    for ci in range(8):
        if abs(mesh_corner(ci, W0)[2] - lo[2]) > 1e-6 or not seen(ci):
            continue
        uv = vggt_px(corners[ci])
        if in_view(uv):
            pts.append((ci, uv, 1.0 if ceil_bit(ci) == 0 else 0.7))
    # line constraints (scale-free; they fix the floor/ceiling line ANGLES):
    #   depth-running edges = side walls' floor/ceiling lines (on a vertical-axis plane + a lateral wall)
    #   lateral edges ON THE BACK WALL = the back wall's floor/ceiling lines (vertical plane + back wall);
    #   the latter matter in corner views, where only one back-wall corner is in view
    back_side = None
    for ci in range(8):
        if abs(mesh_corner(ci, W0)[2] - lo[2]) < 1e-6:
            back_side = (ci >> dax) & 1; break
    lines = []      # (corner i, corner j, (n, c), weight)
    for (i, j, ax) in res["edges"]:
        if ax == dax:
            if not (obs[v][(i >> v) & 1] and obs[lax][(i >> lax) & 1]):
                continue
        elif ax == lax:
            if ((i >> dax) & 1) != back_side or not (obs[v][(i >> v) & 1] and obs[dax][back_side]):
                continue
        else:
            continue
        uvs = [vggt_px(corners[i] + f * (corners[j] - corners[i])) for f in np.linspace(0, 1, 41)]
        uvs = [u for u in uvs if in_view(u, 0.0)]
        if len(uvs) < 6:
            continue
        d = uvs[-1] - uvs[0]; n = np.array([-d[1], d[0]]); nn = float(np.linalg.norm(n))
        if nn < 40:
            continue
        n /= nn
        lines.append((i, j, (n, float(n @ uvs[0])), 0.6 if ceil_bit(i) else 1.0))
    if len(pts) + len(lines) < 1:
        print(f"[boxfit] only {len(pts)} back-wall corner(s) + {len(lines)} edge(s) of observed "
              f"VGGT planes in view — no box-fit camera")
        return None

    hfov_vggt = float(np.degrees(2.0 * np.arctan(Wv / (2.0 * float(K[0, 0])))))
    hfov1 = float(cam1.get("hfov_deg", 70.0))
    W, H = int(cam1.get("width_px", Wv)), int(cam1.get("height_px", Hv))
    sx = W / Wv

    # When the FOV differs from VGGT's, the camera direction must change with it: what
    # the photo fixes is WHERE lines converge — the horizon row (H/2 + fx·tan pitch in
    # render_room's two-point projection) and the depth vanishing point's column
    # (W/2 + fx·tan yaw).  Keep both at VGGT's pixels: tan' = tan · fx_vggt / fx'.
    _yaw0 = float(np.arctan2(fwd_m[0], -fwd_m[2]))
    _pitch0 = float(np.arctan2(fwd_m[1], np.hypot(fwd_m[0], fwd_m[2])))

    def fwd_for(hf: float) -> np.ndarray:
        k = np.tan(np.radians(hf) / 2.0) / np.tan(np.radians(hfov_vggt) / 2.0)   # = fx_vggt / fx'
        yaw, tp = np.arctan(np.tan(_yaw0) * k), np.tan(_pitch0) * k
        f = np.array([np.sin(yaw), tp, -np.cos(yaw)])
        return f / np.linalg.norm(f)

    def resid(x, hf_fixed=None):
        p, Wr = x[:3], x[3]
        hf = hf_fixed if hf_fixed is not None else x[4]
        fwd_m = fwd_for(hf)
        r = []
        for ci, uv, w in pts:
            q = _project_render(mesh_corner(ci, Wr), p, fwd_m, W, H, hf)
            r += [800.0 * w, 800.0 * w] if q is None else list(w * (q - uv * sx))
        for i, j, (n, c0), w in lines:
            a, b = mesh_corner(i, Wr), mesh_corner(j, Wr)
            for f in np.linspace(0.05, 0.95, 10):
                q = _project_render(a + f * (b - a), p, fwd_m, W, H, hf)
                if q is None or not (0 <= q[0] <= W and 0 <= q[1] <= H):
                    r.append(0.0)
                else:
                    r.append(w * 0.5 * float(n @ (q / sx) - c0) * sx)
        r += list(prior_px_per_m * (p - p1)) + [prior_px_per_m * (Wr - W0)]
        if hf_fixed is None:
            r.append(prior_px_per_deg * (hf - hfov1))
        return np.asarray(r)

    n_fit = 2 * len(pts) + 10 * len(lines)
    rms = lambda rr: float(np.sqrt(np.mean(rr[:n_fit] ** 2))) if n_fit else 0.0
    lb = np.array([lo[0] - 2.0, lo[1] + 0.3, lo[2] + 0.3, 0.5 * W0])
    ub = np.array([lo[0] + 2.5 * W0, lo[1] + Hm - 0.15, hi[2] + 3.0, 2.5 * W0])
    x0 = np.clip(np.r_[p1, W0], lb + 1e-3, ub - 1e-3)

    def fit(hf_fixed=None, hf0=None):
        best_s = None
        for z0 in (x0[2], 0.5 * (lb[2] + ub[2])):
            for w0 in (W0, 0.75 * W0, 1.4 * W0):
                xs = np.clip(np.r_[x0[0], x0[1], z0, w0], lb + 1e-3, ub - 1e-3)
                if hf_fixed is None:
                    s = least_squares(resid, np.r_[xs, hf0], bounds=(np.r_[lb, 35.0], np.r_[ub, 90.0]))
                else:
                    s = least_squares(lambda x: resid(x, hf_fixed), xs, bounds=(lb, ub))
                if best_s is None or s.cost < best_s.cost:
                    best_s = s
        return best_s

    if fov_mode == "free":
        s_free = fit(hf0=hfov1)
        sol, hfov, fov_src = s_free.x[:4], float(s_free.x[4]), "fitted"
        e = rms(resid(s_free.x))
        s_fix = None
    else:
        s_fix = fit(hf_fixed=hfov_vggt)
        e_fix = rms(resid(s_fix.x, hfov_vggt))
        sol, hfov, e, fov_src = s_fix.x, hfov_vggt, e_fix, "vggt"
    if s_fix is not None and fov_mode == "auto" and e_fix > fov_free_rms_px:
        s_free = fit(hf0=float(cam1.get("hfov_deg", 70.0)))
        e_free = rms(resid(s_free.x))
        print(f"[boxfit] VGGT FOV {hfov_vggt:.1f}° fits at {e_fix:.1f}px; free FOV "
              f"{s_free.x[4]:.1f}° at {e_free:.1f}px")
        if e_free < 0.5 * e_fix:
            sol, hfov, e, fov_src = s_free.x[:4], float(s_free.x[4]), e_free, "fitted"
    pos, Wr = sol[:3], float(sol[3])

    cam = dict(cam1)
    cam["position_m"] = [round(float(x), 4) for x in pos]
    fwd_m = fwd_for(hfov)
    cam["look_at_m"] = [round(float(x), 4) for x in pos + 3.0 * fwd_m]
    cam["up"] = [0.0, 1.0, 0.0]
    cam["hfov_deg"] = round(hfov, 3)
    # vertical FOV from the image aspect (square pixels); vfov = hfov squashed every
    # consumer that builds fy from vfov_deg on a non-square photo (4:3 3D-FRONT: -25%)
    _W, _H = float(cam.get("width_px") or 1), float(cam.get("height_px") or 1)
    cam["vfov_deg"] = round(float(np.degrees(2 * np.arctan(np.tan(np.radians(hfov) / 2) * _H / _W))), 3)
    cam["_boxfit"] = {"n_corners": len(pts), "n_lines": len(lines), "rms_px": round(e, 1),
                      "hfov_vggt": round(hfov_vggt, 2), "fov_from": fov_src,
                      "room_width_m": round(Wr, 3), "room_width_stage1_m": round(W0, 3),
                      "yaw_pitch_from": "vggt_manhattan_axes"}
    print(f"[boxfit] {len(pts)} back-wall corners + {len(lines)} depth edges, rms {e:.1f}px "
          f"→ pos={cam['position_m']} width {W0:.2f}→{Wr:.2f} m "
          f"fwd={np.round(fwd_m, 3).tolist()} hfov={hfov:.1f}° ({fov_src})")
    sgn_x = float(np.sign(M[0] @ axes[lax]))
    left_side = 0 if sgn_x > 0 else 1
    cam["_boxfit"]["walls"] = {"back": [int(dax), int(best_sd > 0)],
                               "left": [int(lax), left_side], "right": [int(lax), 1 - left_side]}
    cam["_boxfit"]["fov_mode"] = fov_mode
    cam["_boxfit"]["unseen"] = [list(map(int, u)) for u in (unseen or [])]
    cam["_boxfit"]["observed"] = {str(k): list(o) for k, o in obs.items()}
    cam["_boxfit"]["planes"] = {str(k): [round(float(a), 4), round(float(b), 4)] for k, (a, b) in res["planes"].items()}
    return cam, res


def apply_room_width(out_dir: str | Path, width_m: float, verbose: bool = True) -> bool:
    """Scale walls.obj (and any openings meshes) along X to the fitted back-wall width."""
    out_dir = Path(out_dir)
    changed = False
    for p in [out_dir / "walls.obj", out_dir / "openings" / "walls_with_openings.obj",
              out_dir / "openings" / "walls_with_glass.obj"]:
        if not p.exists():
            continue
        lines = p.read_text().splitlines(keepends=True)
        xs = [float(l.split()[1]) for l in lines if l.startswith("v ")]
        x0, x1 = min(xs), max(xs)
        if x1 - x0 < 1e-6 or abs((x1 - x0) - width_m) < 0.02:
            continue
        k = width_m / (x1 - x0)
        new = []
        for l in lines:
            if l.startswith("v "):
                a = l.split()
                x = x0 + (float(a[1]) - x0) * k
                new.append(f"v {x:.6f} {a[2]} {a[3]}\n")
            else:
                new.append(l)
        p.write_text("".join(new))
        changed = True
        if verbose:
            print(f"[boxfit] {p.name}: room width {x1 - x0:.3f} → {width_m:.3f} m")
    return changed


def relabelled_back(bf_meta: dict, wrong: dict) -> tuple[int, int] | None:
    """The VGGT plane to use as BACK, given the VLM's corrections of a box-fit camera's
    labels: wrong = {painted label: what the photo actually shows under it}.
    BACK painted over the photo's left wall -> the real back is our RIGHT, and so on."""
    w = (bf_meta or {}).get("walls") or {}
    if not w:
        return None
    g = lambda k: str(wrong.get(k, "")).lower()
    if "back" not in wrong:        # BACK is right: side labels on the back wall = room too narrow, not mis-named
        return None
    if g("back") == "left" or g("right") == "back":
        return tuple(w["right"])
    if g("back") == "right" or g("left") == "back":
        return tuple(w["left"])
    return None


def ceiling_out_of_view_height(cam: dict, lo, hi, width_m: float, W: int, H: int,
                               margin_px: float = 12.0) -> float:
    """Smallest room height (m, floor to ceiling) at which the ceiling is outside the
    frame for this camera (render_room's two-point perspective): the far-most ceiling
    point in view, at horizontal depth Zmax, must project above row 0."""
    pos = np.asarray(cam["position_m"], float)
    fwd = np.asarray(cam["look_at_m"], float) - pos
    fh = np.array([fwd[0], 0.0, fwd[2]]); n = float(np.linalg.norm(fh)); fh /= n
    tilt = fwd[1] / n
    fx = W / (2.0 * np.tan(np.radians(float(cam["hfov_deg"])) / 2.0))
    zmax = 0.0
    for x in np.linspace(lo[0], lo[0] + width_m, 25):
        for z in np.linspace(lo[2], hi[2], 25):
            d = np.array([x, 0.0, z]) - pos
            zz = float(fh @ d)
            if zz > 0:
                right = np.cross(fwd / np.linalg.norm(fwd), [0.0, 1.0, 0.0])
                u = fx * float(right / np.linalg.norm(right) @ d) / zz + W / 2.0
                if -0.05 * W <= u <= 1.05 * W:
                    zmax = max(zmax, zz)
    k = (H / 2.0 - (-margin_px)) / fx + tilt       # row -margin_px at depth Z: yc/Z = k
    if k <= 0 or zmax <= 0:
        return float(hi[1] - lo[1])
    return float(pos[1] - lo[1] + k * zmax)


def apply_room_height(out_dir: str | Path, height_m: float, verbose: bool = True) -> bool:
    """Move the ceiling vertices of walls.obj (and openings meshes) to floor + height_m."""
    out_dir = Path(out_dir)
    changed = False
    for p in [out_dir / "walls.obj", out_dir / "openings" / "walls_with_openings.obj",
              out_dir / "openings" / "walls_with_glass.obj"]:
        if not p.exists():
            continue
        lines = p.read_text().splitlines(keepends=True)
        ys = [float(l.split()[2]) for l in lines if l.startswith("v ")]
        y0, y1 = min(ys), max(ys)
        if abs((y1 - y0) - height_m) < 0.02:
            continue
        new = []
        for l in lines:
            if l.startswith("v "):
                a = l.split()
                y = float(a[2])
                if abs(y - y1) < 0.05:
                    y = y0 + height_m
                new.append(f"v {a[1]} {y:.6f} {a[3]}\n")
            else:
                new.append(l)
        p.write_text("".join(new))
        changed = True
        if verbose:
            print(f"[boxfit] {p.name}: room height {y1 - y0:.3f} → {height_m:.3f} m (ceiling out of view)")
    return changed
