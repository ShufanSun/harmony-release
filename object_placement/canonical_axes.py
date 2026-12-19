"""Canonical axes for flat generated meshes.

A generated mesh of a flat thing (mirror, framed board, wall shelf panel, TV) can
come out rotated or leaning: Hunyuan works from a perspective crop.  For a flat
mesh, the thinnest principal axis is its normal, and its in-plane edges should be
one vertical and one horizontal.  canonicalize_flat() rotates the GLB so that:
  * the thin axis lies along local +Z (the axis placement turns toward the room;
    the sign is kept closest to the mesh's current +Z, so its front stays its front);
  * the in-plane edges (min-area rectangle of the projected vertices) lie along
    X (horizontal) and Y (vertical), choosing the quarter turn closest to the mesh's
    current up, so an upright mesh is never laid on its side.
Only a rotation (no shear): textures and proportions are untouched.  Meshes that
are not flat (thin/middle extent ratio above `max_flat`) are left alone.
SCENEWEAVE_CANON_FLAT=0 turns it off.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def bake_transform(scene, T):
    """Apply a 4x4 transform to the VERTEX DATA of every mesh in a trimesh Scene and
    return a new Scene whose node transforms are identity.  Scene.apply_transform
    only changes the scene graph's node transform: consumers that read
    geometry.vertices directly (save_placed_geometry, render paths) then see the
    untransformed mesh while others see the rotated one (desk counter turned 90 deg).
    Textures/materials are kept (Scene.dump copies each mesh with its visual)."""
    import trimesh
    meshes = scene.dump() if isinstance(scene, trimesh.Scene) else [scene]
    out = trimesh.Scene()
    for i, m in enumerate(meshes):
        m = m.copy()
        m.apply_transform(T)
        out.add_geometry(m, geom_name=f"geometry_{i}")
    return out


def bake_node_transforms(glb_path) -> bool:
    """Rewrite a GLB whose scene graph carries non-identity node transforms so the
    transforms live in the vertex data (older canonicalized meshes were rotated only
    through the node transform, which readers of geometry.vertices ignore)."""
    import trimesh
    p = Path(glb_path)
    try:
        scene = trimesh.load(str(p), force="scene")
        if all(np.allclose(scene.graph.get(n)[0], np.eye(4), atol=1e-7) for n in scene.graph.nodes_geometry):
            return False
        p.write_bytes(bake_transform(scene, np.eye(4)).export(file_type="glb"))
        print(f"  [canon] {p.name}: node transform baked into the vertices")
        return True
    except Exception as e:
        print(f"  [canon] {p.name}: bake skipped ({e})")
        return False


def _rect_angle(xy: np.ndarray) -> float:
    import cv2
    (_, _), (_, _), ang = cv2.minAreaRect((xy * 1000).astype(np.float32))
    return float(np.radians(ang))


def canonicalize_flat(glb_path: str | Path, max_flat: float = 0.25, verbose: bool = True) -> bool:
    if os.environ.get("SCENEWEAVE_CANON_FLAT", "1") == "0":
        return False
    import trimesh
    p = Path(glb_path)
    bake_node_transforms(p)
    scene = trimesh.load(str(p), force="scene")
    try:
        V = np.vstack([g.vertices @ T[:3, :3].T + T[:3, 3]
                       for g, T in ((scene.geometry[n], scene.graph.get(n)[0])
                                    for n in scene.graph.nodes_geometry)])
    except Exception:
        V = scene.dump(concatenate=True).vertices
    if len(V) < 50:
        return False
    if len(V) > 20000:
        V = V[np.random.default_rng(0).choice(len(V), 20000, replace=False)]
    c = V.mean(0); X = V - c
    ev, E = np.linalg.eigh(X.T @ X / len(X))          # ascending
    ext = np.sqrt(np.maximum(ev, 1e-12))
    if ext[0] / ext[1] > max_flat:
        if verbose:
            print(f"  [canon] {p.name}: not flat (thin/mid {ext[0]/ext[1]:.2f}) — kept")
        return False
    n = E[:, 0] * (1.0 if E[2, 0] >= 0 else -1.0)      # normal, kept on the +Z side
    # in-plane basis: the old up (Y) projected into the plane
    up = np.array([0.0, 1.0, 0.0]) - n * n[1]
    if np.linalg.norm(up) < 1e-3:                      # lying flat: use old X instead
        up = np.cross(n, [1.0, 0.0, 0.0])
    up /= np.linalg.norm(up); rt = np.cross(up, n)
    R1 = np.stack([rt, up, n])                         # world -> (x, y, z)
    Y = X @ R1.T
    a = _rect_angle(Y[:, :2])
    # rect edges are a + k*90; take the one closest to 0 (smallest turn, stays upright)
    a = (a + np.pi / 4) % (np.pi / 2) - np.pi / 4
    ca, sa = np.cos(-a), np.sin(-a)
    Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])
    R = Rz @ R1
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if ang < 1.0:
        if verbose:
            print(f"  [canon] {p.name}: already canonical")
        return False
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = -R @ c + c
    scene = bake_transform(scene, T)
    p.write_bytes(scene.export(file_type="glb"))
    if verbose:
        print(f"  [canon] {p.name}: flat (thin/mid {ext[0]/ext[1]:.2f}) — rotated {ang:.1f}° "
              f"to normal +Z, edges vertical/horizontal (in-plane {np.degrees(a):+.1f}°)")
    return True


def fix_front(glb_path: str | Path, ref_img: str | Path, phrase: str, verbose: bool = True) -> bool:
    """After canonicalize_flat the face is +Z or -Z.  Show the VLM the mesh from both
    sides (+ the edges) next to the photo crop; if the photo's visible face is -Z,
    turn the mesh 180 deg about the vertical, so +Z (the side placement turns toward
    the room) is the real front.  Returns True if the mesh was turned."""
    if os.environ.get("SCENEWEAVE_CANON_FLAT", "1") == "0":
        return False
    import trimesh
    from object_placement.decorations import place_decorations as _pd
    p = Path(glb_path)
    front = _pd._detect_decoration_front(p, Path(ref_img), phrase)     # local unit vector or None
    if front is None:
        return False
    if float(front[2]) < -0.7:                            # the photo shows the -Z face
        scene = trimesh.load(str(p), force="scene")
        c = scene.bounds.mean(0)
        T = np.eye(4); T[0, 0] = T[2, 2] = -1.0; T[:3, 3] = [2 * c[0], 0.0, 2 * c[2]]
        scene = bake_transform(scene, T)
        p.write_bytes(scene.export(file_type="glb"))
        if verbose:
            print(f"  [canon] {p.name}: front was the -Z side — turned 180° so it faces the room")
        return True
    if verbose:
        print(f"  [canon] {p.name}: front is +Z — kept")
    return False
