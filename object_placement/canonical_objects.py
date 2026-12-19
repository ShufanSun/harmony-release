"""Canonical frame for generated furniture and decoration meshes.

Hunyuan builds each mesh from a perspective crop, so its frame is arbitrary: it can
lean a few degrees, its footprint can sit at an angle to X/Z, and which side is the
front varies (seating comes out +Z for some meshes, -Z or ±X for others).  Placement
used to guess the front per object at placement time.  canonicalize() fixes the
mesh's own frame once, so placement only has to decide where the front points in the
room (wall affinity / facing_toward from the layout analysis):

  1. up:    the base (convex-hull facets facing down, area-weighted) is levelled so
            the object stands on +Y; corrections above `max_tilt` deg are refused
            (a mesh lying on its side is not "tilted").
  2. axes:  the footprint's min-area rectangle is turned onto X (width) and Z
            (depth), smallest turn; round footprints are left as they are.
  3. front: the VLM picks, from four renders (+Z, -Z, +X, -X) next to the photo
            crop, the side the photo shows as the front (seat opening, drawer fronts,
            screen, label); the mesh is turned so that side is +Z.  Objects with no
            distinct front (plants, vases, round tables) keep has_front = False.

The result is written next to the source as <name>.canon.glb (rotation only, textures
kept; the source GLB is not touched, so placements saved against it stay valid) and
<name>.canon.json records what was done:
  {"canonical": true, "front": "+Z" | null, "has_front": bool, "round": bool,
   "tilt_deg": .., "yaw_deg": .., "front_turn_deg": .., "extents_xyz_m": [w, h, d]}
Running it again is a no-op while the .canon.glb is newer than its source.
SCENEWEAVE_CANON_OBJECTS=0 turns it off.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

_NO_FRONT = ("plant", "cactus", "vase", "pot", "bowl", "globe", "ball", "bottle", "jar",
             "candle", "round table", "round_table", "stool", "pouf", "ottoman", "lamp",
             "flask", "jug", "pitcher", "basket", "bucket", "tree", "bush", "cone", "barrel")


def canon_path(glb_path) -> Path:
    p = Path(glb_path)
    return p if p.name.endswith(".canon.glb") else p.with_name(p.stem + ".canon.glb")


def sidecar(glb_path) -> Path:
    p = canon_path(glb_path)
    return p.with_name(p.name[:-len(".glb")] + ".json")


def load(glb_path) -> dict | None:
    s = sidecar(glb_path)
    if not s.exists():
        return None
    try:
        d = json.loads(s.read_text())
        return d if d.get("canonical") else None
    except Exception:
        return None


def _verts(scene):
    try:
        out = []
        for node in scene.graph.nodes_geometry:
            T, g = scene.graph.get(node)
            out.append(scene.geometry[g].vertices @ T[:3, :3].T + T[:3, 3])
        return np.vstack(out)
    except Exception:
        return scene.dump(concatenate=True).vertices


def _rot(a, b):
    """Rotation taking unit vector a onto unit vector b."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))


def _ry(deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _apply(scene, R, centre):
    from object_placement.canonical_axes import bake_transform
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = centre - R @ centre
    return bake_transform(scene, T)


def _base_normal(V, max_tilt):
    """Normal of the object's base: the largest flat face of its convex hull that faces
    down (within max_tilt) and lies at the bottom.  For a cabinet that is its bottom,
    for a four-legged chair the face spanning the leg tips.  Only trusted when that
    face covers >= 30% of the footprint; otherwise there is no clear base (a lamp on
    a point, a malformed mesh) and None is returned, so the mesh is not levelled."""
    import cv2
    import trimesh
    try:
        hull = trimesh.Trimesh(V, process=False).convex_hull
    except Exception:
        return None
    lo, hi = float(V[:, 1].min()), float(V[:, 1].max())
    cos_t = np.cos(np.radians(max_tilt))
    foot = float(cv2.contourArea(cv2.convexHull(V[:, [0, 2]].astype(np.float32) * 1000.0))) / 1e6
    best, best_a = None, 0.0
    for fi, (fn, fa) in enumerate(zip(hull.facets_normal, hull.facets_area)):
        if fn[1] > -cos_t or fa <= best_a:
            continue
        cy = float(hull.triangles_center[hull.facets[fi], 1].mean())
        if cy > lo + 0.2 * (hi - lo):
            continue
        best, best_a = fn, float(fa)
    # single triangles count as facets too
    for k in range(len(hull.faces)):
        fn = hull.face_normals[k]; fa = float(hull.area_faces[k])
        if fn[1] <= -cos_t and fa > best_a and hull.triangles_center[k, 1] < lo + 0.2 * (hi - lo):
            best, best_a = fn, fa
    if best is None or foot <= 0 or best_a < 0.3 * foot:
        return None
    return best / np.linalg.norm(best)


def canonicalize(glb_path, crop_path=None, phrase: str = "", max_tilt: float = 15.0,
                 ask_front: bool = True, verbose: bool = True) -> dict | None:
    if os.environ.get("SCENEWEAVE_CANON_OBJECTS", "1") == "0":
        return None
    import cv2
    import trimesh
    src = Path(glb_path)
    if not src.exists():
        return None
    p = canon_path(src)
    done = load(src)
    if done and p.exists() and p.stat().st_mtime >= src.stat().st_mtime:
        from object_placement.canonical_axes import bake_node_transforms
        bake_node_transforms(p)       # older canonical meshes kept the turn in the node
        done["glb"] = str(p)
        return done
    p.write_bytes(src.read_bytes())
    scene = trimesh.load(str(p), force="scene")
    V = _verts(scene)
    if len(V) < 30:
        return None
    if len(V) > 30000:
        V = V[np.random.default_rng(0).choice(len(V), 30000, replace=False)]
    c = V.mean(0)
    info = {"canonical": True, "phrase": phrase, "tilt_deg": 0.0, "yaw_deg": 0.0,
            "front_turn_deg": 0.0, "front": None, "has_front": False, "round": False}
    R_all = np.eye(3)

    # 1. level the base
    nb = _base_normal(V, max_tilt)
    if nb is not None:
        tilt = float(np.degrees(np.arccos(np.clip(-nb[1], -1, 1))))
        if 0.5 < tilt <= max_tilt:
            R1 = _rot(nb, np.array([0.0, -1.0, 0.0]))
            R_all = R1 @ R_all
            info["tilt_deg"] = round(tilt, 2)

    # 2. footprint rectangle onto X/Z
    Vt = (V - c) @ R_all.T
    xz = Vt[:, [0, 2]].astype(np.float32)
    hull = cv2.convexHull(xz * 1000.0)
    (_, _), (rw, rh), ang = cv2.minAreaRect(hull)
    harea = float(cv2.contourArea(hull)); rarea = float(rw * rh) or 1.0
    asp = min(rw, rh) / max(rw, rh, 1e-6)
    # a circle fills pi/4 of its square; a rectangle fills ~1
    info["round"] = bool(asp > 0.85 and harea / rarea < 0.86)
    _organic = any(k in (phrase or "").lower() for k in ("plant", "cactus", "tree", "bush", "flower", "fern"))
    if not info["round"] and not _organic:
        a = (ang + 45.0) % 90.0 - 45.0                 # smallest quarter-turn equivalent
        if abs(a) > 0.5:
            # cv2 measures angle in the (x, z) image plane; turn the other way about Y
            R2 = _ry(a)
            Vt2 = Vt @ R2.T
            r2 = cv2.minAreaRect(cv2.convexHull(Vt2[:, [0, 2]].astype(np.float32) * 1000.0))[2]
            if abs((r2 + 45.0) % 90.0 - 45.0) > abs(a):    # wrong sense: use the opposite
                R2 = _ry(-a)
            R_all = R2 @ R_all
            info["yaw_deg"] = round(float(a), 2)

    if np.abs(R_all - np.eye(3)).max() > 1e-6:
        scene = _apply(scene, R_all, c)
        p.write_bytes(scene.export(file_type="glb"))

    # 3. front onto +Z
    low = (phrase or "").lower()
    no_front = any(k in low for k in _NO_FRONT)
    if ask_front and not no_front and crop_path and Path(crop_path).exists():
        try:
            from object_placement.decorations import place_decorations as _pd
            f = _pd._detect_decoration_front(p, Path(crop_path), phrase or "object")
        except Exception as e:
            f = None
            if verbose:
                print(f"  [canon_obj] front check failed: {e}")
        if f is not None:
            f = np.asarray(f, float); f[1] = 0.0
            if np.linalg.norm(f) > 1e-6:
                f /= np.linalg.norm(f)
                turn = float(np.degrees(np.arctan2(f[0], f[2])))      # yaw of the front
                turn = round(turn / 90.0) * 90.0
                if abs(turn) > 1:
                    scene = trimesh.load(str(p), force="scene")
                    c2 = _verts(scene).mean(0)
                    scene = _apply(scene, _ry(-turn), c2)
                    p.write_bytes(scene.export(file_type="glb"))
                info["front_turn_deg"] = -turn
                info["front"] = "+Z"; info["has_front"] = True
    scene = trimesh.load(str(p), force="scene")
    b = scene.bounds
    info["extents_xyz_m"] = [round(float(x), 4) for x in (b[1] - b[0])]
    info["source"] = src.name
    sidecar(p).write_text(json.dumps(info, indent=2))
    if verbose:
        print(f"  [canon_obj] {p.name}: tilt {info['tilt_deg']}°, footprint {info['yaw_deg']}°"
              f"{' (round)' if info['round'] else ''}, front "
              f"{'+Z (turned ' + str(info['front_turn_deg']) + '°)' if info['has_front'] else 'none'}")
    info["glb"] = str(p)
    return info


if __name__ == "__main__":
    import sys
    print(canonicalize(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None,
                       sys.argv[3] if len(sys.argv) > 3 else ""))
