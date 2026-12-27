"""Ceiling guard: catch a ceiling that is too low before anything is placed under it.

Runs once after room_scale, the last step that changes the room's geometry.  The
ceiling is raised to the highest of three lower bounds, all from data already on
disk (no VLM call):

  vggt         measured WALL must be inside the room: the 98th percentile height
               of VGGT points whose normal is near horizontal (in our room frame)
  out_of_view  when the photo shows no ceiling (every camera-check verdict on the
               chosen camera marks its CEILING label wrong), the ceiling must sit
               outside the frame: boxfit_camera.ceiling_out_of_view_height
  camera       at least 0.5 m above the camera

Then the one ceiling height is written everywhere later stages read it
(walls.obj, camera_vggt.json / camera.json, floorplan_analysis.json,
walls_metadata.json), so no stage can pick up a stale value.

Why: a room scale below 1 can bring the floor plan's ceiling down to just above
the camera while the photo shows bare wall up to its top edge.  Ceiling fixtures
were then hung from the stale, unscaled height, and the camera check's
ceiling-raise variants never took effect.

SCENEWEAVE_CEILING_GUARD=0 turns it off; =report only reports.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

MAX_CEILING_M = 4.5


def _photo_shows_no_ceiling(out: Path, cam: dict) -> bool | None:
    """True/False from the camera check's verdicts on the chosen camera, None if unknown."""
    vp = out / "camera_check" / "verdict.json"
    if not vp.exists():
        return None
    try:
        rounds = json.loads(vp.read_text())
    except Exception:
        return None
    if not isinstance(rounds, list):
        return None
    rounds = [r for r in rounds if isinstance(r, dict) and isinstance(r.get("answer"), dict)
              and isinstance(r.get("candidates"), dict)]
    _cvc = cam.get("_camera_vlm_check")
    chosen = _cvc.get("chosen") if isinstance(_cvc, dict) else None
    votes = []
    for r in rounds:
        ans = r.get("answer") or {}
        for L, tag in (r.get("candidates") or {}).items():
            if chosen and tag != chosen:
                continue
            e = ans.get(L)
            if not isinstance(e, dict) or e.get("ceiling") is None:
                continue
            _w = e.get("wrong") if isinstance(e.get("wrong"), dict) else {}
            under = str(_w.get("ceiling", "")).lower()
            votes.append(e.get("ceiling") is False and "ceiling" not in under)
    if not votes:                       # chosen camera never judged: use every verdict
        for r in rounds:
            for L in (r.get("candidates") or {}):
                e = (r.get("answer") or {}).get(L)
                if isinstance(e, dict) and e.get("ceiling") is not None:
                    _w = e.get("wrong") if isinstance(e.get("wrong"), dict) else {}
                    under = str(_w.get("ceiling", "")).lower()
                    votes.append(e.get("ceiling") is False and "ceiling" not in under)
    if not votes:
        return None
    return sum(votes) > len(votes) / 2


def _sync(out: Path, h: float) -> list[str]:
    """Write ceiling height h everywhere downstream stages read it."""
    done = []
    for name in ("camera_vggt.json", "camera.json"):
        q = out / name
        if q.exists():
            c = json.loads(q.read_text())
            if c.get("_room_height_m") != round(h, 3):
                c["_room_height_m"] = round(h, 3); q.write_text(json.dumps(c, indent=2)); done.append(name)
    fa = out / "floorplan_analysis.json"
    if fa.exists():
        d = json.loads(fa.read_text())
        room = d.setdefault("room", {})
        if room.get("ceiling_height_m") != round(h, 3):
            room["ceiling_height_m"] = round(h, 3); fa.write_text(json.dumps(d, indent=2)); done.append(fa.name)
    wm = out / "walls_metadata.json"
    if wm.exists():
        d = json.loads(wm.read_text()); ch = False
        for k, v in d.items():
            if isinstance(v, dict) and "height_m" in v and v.get("height_m") != round(h, 4):
                v["height_m"] = round(h, 4); ch = True
        if ch:
            wm.write_text(json.dumps(d, indent=2)); done.append(wm.name)
    return done


def run(out_dir: str | Path) -> dict:
    out = Path(out_dir)
    mode = os.environ.get("SCENEWEAVE_CEILING_GUARD", "1")
    if mode == "0":
        print("[ceiling_guard] SCENEWEAVE_CEILING_GUARD=0 — off"); return {}
    try:
        from scene_mode import is_outdoor
        if is_outdoor(out):
            print("[ceiling_guard] outdoor scene — no ceiling"); return {}
    except Exception:
        pass
    from floorplan import scale_fusion as SF
    from floorplan.vggt_estimates import boxfit_camera as B
    cp = out / "camera_vggt.json"
    if not cp.exists() or not (out / "walls.obj").exists():
        print("[ceiling_guard] no camera_vggt.json / walls.obj — skipping"); return {}
    cam = json.loads(cp.read_text())
    lo, hi = SF._mesh_bounds(out / "walls.obj")
    h = float(hi[1] - lo[1])
    bounds: dict[str, float] = {"camera": float(cam["position_m"][1] - lo[1]) + 0.5}
    try:
        P, k, _ = SF._vggt_points_in_room(out, cam, lo, hi)
        # WALL points only (surface normal near horizontal, from the point grid):
        # points on a visible ceiling scatter around it and would push it up
        gx = np.gradient(P, axis=1); gy = np.gradient(P, axis=0)
        n = np.cross(gx, gy); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        y = P[..., 1] - lo[1]
        wall = np.isfinite(y) & (np.abs(n[..., 1]) < 0.3)
        if np.isfinite(k) and wall.sum() > 500:
            bounds["vggt"] = float(np.percentile(y[wall], 98))
    except Exception as e:
        print(f"[ceiling_guard] VGGT bound unavailable ({e})")
    no_ceil = _photo_shows_no_ceiling(out, cam)
    if no_ceil:
        W, Hh = int(cam.get("width_px", 1296)), int(cam.get("height_px", 968))
        bounds["out_of_view"] = B.ceiling_out_of_view_height(cam, lo, hi, float(hi[0] - lo[0]), W, Hh)
    need = min(max(bounds.values()), MAX_CEILING_M)
    TOL = 0.10          # VGGT noise: raise only on clear evidence
    rep = {"ceiling_m": round(h, 3), "bounds": {k_: round(v, 3) for k_, v in bounds.items()},
           "photo_shows_no_ceiling": no_ceil, "required_m": round(need, 3), "raised": False}
    why = ", ".join(f"{k_} {v:.2f}" for k_, v in bounds.items())
    if need > h + TOL:
        print(f"[ceiling_guard] ⚠ ceiling {h:.2f} m is below what the photo needs ({why}) "
              f"→ {'would raise' if mode == 'report' else 'raising'} to {need:.2f} m")
        if mode != "report":
            B.apply_room_height(out, need, verbose=False)
            h = need; rep["raised"] = True
    else:
        print(f"[ceiling_guard] ceiling {h:.2f} m ok ({why})")
    rep["synced"] = _sync(out, h) if mode != "report" else []
    rep["final_m"] = round(h, 3)
    if rep["synced"]:
        print(f"[ceiling_guard] ceiling {h:.2f} m written to {', '.join(rep['synced'])}")
    if mode != "report":
        (out / "ceiling_guard.json").write_text(json.dumps(rep, indent=2))
    return rep
