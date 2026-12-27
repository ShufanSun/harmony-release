"""Coarse procedural stand-in meshes, for testing segmentation, detection and placement
without image editing or image-to-3D.

SCENEWEAVE_PROXY_MESH=1 makes _generate_hunyuan() build one of these instead of calling
Hunyuan3D: a few primitives in the object's rough shape (a table is a top and four legs,
a sofa a seat, back and arms, a lamp a pole and shade ...), coloured with the object's
median colour from its crop.  Conventions follow Hunyuan's output: Y up, the front
facing +Z, centred at the origin, largest extent 1 (placement rescales to the size it
estimates, so only proportions matter).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from object_placement.object_traits import any_trait, trait, typical_size_m


def _box(w, h, d, x=0.0, y=0.0, z=0.0):
    import trimesh
    m = trimesh.creation.box(extents=(w, h, d))
    m.apply_translation((x, y, z))
    return m


def _cyl(r, h, x=0.0, y=0.0, z=0.0, sections=24):
    import trimesh
    m = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))  # axis → Y
    m.apply_translation((x, y, z))
    return m


def _cone(r, h, x=0.0, y=0.0, z=0.0):
    import trimesh
    m = trimesh.creation.cone(radius=r, height=h, sections=24)
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))
    m.apply_translation((x, y, z))
    return m


def _sphere(r, x=0.0, y=0.0, z=0.0):
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=2, radius=r)
    m.apply_translation((x, y, z))
    return m


def _legs(w, d, h, t=0.05, inset=0.04):
    return [_box(t, h, t, sx * (w / 2 - inset), h / 2, sz * (d / 2 - inset))
            for sx in (-1, 1) for sz in (-1, 1)]


# Shapes in metres-ish proportions, base on y=0; recentred and normalised afterwards.
def _table(w=1.2, h=0.75, d=0.7):
    return [_box(w, 0.05, d, y=h - 0.025)] + _legs(w, d, h - 0.05)


def _low_table(w=1.0, h=0.45, d=0.6):
    return _table(w, h, d)


def _cabinet(w=1.0, h=0.8, d=0.5):
    return [_box(w, h - 0.06, d, y=0.06 + (h - 0.06) / 2),
            _box(w * 0.98, 0.02, 0.01, y=h * 0.55, z=d / 2 + 0.005)] + _legs(w, d, 0.06, t=0.04)


def _shelf(w=0.9, h=1.8, d=0.35):
    parts = [_box(0.03, h, d, -w / 2 + 0.015, h / 2), _box(0.03, h, d, w / 2 - 0.015, h / 2),
             _box(w, h, 0.02, y=h / 2, z=-d / 2 + 0.01)]
    parts += [_box(w, 0.03, d, y=y) for y in np.linspace(0.015, h - 0.015, 5)]
    return parts


def _sofa(w=2.0, h=0.85, d=0.9):
    return [_box(w, 0.42, d, y=0.21),                                  # seat base
            _box(w, h - 0.42, 0.2, y=0.42 + (h - 0.42) / 2, z=-d / 2 + 0.1),  # back
            _box(0.18, 0.62, d, -w / 2 + 0.09, 0.31), _box(0.18, 0.62, d, w / 2 - 0.09, 0.31)]


def _armchair():
    return _sofa(w=0.95, h=0.9, d=0.85)


def _chair(w=0.5, h=0.9, d=0.5):
    return [_box(w, 0.05, d, y=0.45), _box(w, h - 0.48, 0.05, y=0.48 + (h - 0.48) / 2, z=-d / 2 + 0.025)] \
        + _legs(w, d, 0.43, t=0.04)


def _stool(r=0.18, h=0.55):
    return [_cyl(r, 0.04, y=h - 0.02)] + [_box(0.035, h - 0.04, 0.035, r * 0.7 * np.cos(a), (h - 0.04) / 2,
                                                r * 0.7 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 4, endpoint=False)]


def _bed(w=1.6, h=1.0, d=2.0):
    return [_box(w, 0.5, d, y=0.25), _box(w, h, 0.08, y=h / 2, z=-d / 2 + 0.04)]


def _bathtub(w=1.6, h=0.6, d=0.75):
    t = 0.06
    return [_box(w, 0.08, d, y=0.04), _box(w, h, t, y=h / 2, z=d / 2 - t / 2), _box(w, h, t, y=h / 2, z=-d / 2 + t / 2),
            _box(t, h, d, -w / 2 + t / 2, h / 2), _box(t, h, d, w / 2 - t / 2, h / 2)]


def _toilet():
    return [_cyl(0.19, 0.4, y=0.2, z=0.08), _box(0.4, 0.4, 0.18, y=0.6, z=-0.2)]


def _sink():
    return [_box(0.5, 0.15, 0.4, y=0.075), _box(0.04, 0.15, 0.04, y=0.22, z=-0.15)]


def _lamp(h=1.6, shade=0.4):
    return [_cyl(0.15, 0.03, y=0.015), _cyl(0.015, h - shade * 0.8, y=(h - shade * 0.8) / 2),
            _cyl(shade / 2, shade * 0.7, y=h - shade * 0.35)]


def _table_lamp():
    return _lamp(h=0.55, shade=0.3)


def _pendant():
    return [_cyl(0.005, 0.8, y=0.6), _sphere(0.15, y=0.05)]


def _plant(h=1.0):
    return [_cyl(0.18, 0.3, y=0.15), _sphere(h * 0.35, y=0.3 + h * 0.3)]


def _small_plant():
    return _plant(h=0.35)


def _cylinder_obj(r=0.15, h=0.35):
    return [_cyl(r, h, y=h / 2)]


def _flat(w=0.6, h=0.8, d=0.04):
    return [_box(w, h, d, y=h / 2)]


def _tv():
    return [_box(1.2, 0.7, 0.05, y=0.45), _box(0.4, 0.04, 0.25, y=0.02), _box(0.05, 0.1, 0.05, y=0.07)]


def _books():
    return [_box(0.04, 0.24, 0.17, x=-0.1 + 0.045 * i, y=0.12) for i in range(5)]


def _kw(*keys):
    """Label contains one of these words (shapes no trait tells apart)."""
    return lambda n: any(re.search(rf"\b{re.escape(k)}", n) for k in keys)


def _lamp_h(lo, hi):
    """A light source whose typical height is in [lo, hi) metres."""
    def test(n):
        if not trait(n, "light_source"):
            return False
        sz = typical_size_m(n)
        h = sz[2] if sz else 1.5
        return lo <= h < hi
    return test


_RULES = [  # (test on the label, builder) — first match wins
    (lambda n: trait(n, "multi_seat"), _sofa),
    # an upholstered seat with arms is armchair-shaped; a seat with no back stool-shaped
    (lambda n: trait(n, "seating") and trait(n, "has_arms") and trait(n, "upholstered"), _armchair),
    (lambda n: trait(n, "seating") and trait(n, "backless_seat"), _stool),
    (lambda n: trait(n, "seating"), _chair),
    (lambda n: trait(n, "bed"), _bed),
    (lambda n: trait(n, "open_vessel"), _bathtub),
    (_kw("curtain rod", "rod", "rail", "towel rack", "towel bar"), lambda: [_box(1.4, 0.04, 0.04, y=0.02)]),
    (_kw("toilet paper", "paper roll", "paper holder"), _cylinder_obj),
    (_kw("toilet"), _toilet),
    (_kw("sink", "basin"), _sink),
    (lambda n: trait(n, "light_source") and trait(n, "ceiling_mounted"), _pendant),
    (_lamp_h(0.3, 1.0), _table_lamp),
    (_lamp_h(1.0, 1e9), _lamp),
    # a plant whose typical height is under 0.4 m (a succulent, a small pot) gets
    # the small shape; the proxy is only a stand-in, so a rough cut is enough
    (lambda n: trait(n, "plant") and (typical_size_m(n) or (0, 0, 1.0))[2] < 0.4, _small_plant),
    (lambda n: trait(n, "plant"), _plant),
    (lambda n: trait(n, "low_table") or trait(n, "small_side_table"), _low_table),
    (lambda n: trait(n, "table"), _table),
    (lambda n: trait(n, "open_shelving"), _shelf),
    (lambda n: trait(n, "storage_box"), _cabinet),
    (lambda n: trait(n, "screen"), _tv),
    (_kw("book"), _books),
    (lambda n: any_trait(n, "flat_on_wall", "framed_art", "window_covering"), _flat),
    (lambda n: trait(n, "small_decor") and trait(n, "no_clear_front"), _cylinder_obj),
]


def _builder(name: str):
    n = name.lower().replace("_", " ")
    for test, fn in _RULES:
        if test(n):
            return fn
    return lambda: [_box(0.5, 0.5, 0.5, y=0.25)]


def _colour(image_path: Path) -> tuple[int, int, int]:
    """Median colour of the object's pixels (anything not the flat background)."""
    from PIL import Image
    a = np.asarray(Image.open(image_path).convert("RGB")).astype(np.int32)
    bg = np.median(np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3),
                                   a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)]), 0)
    fg = a[np.abs(a - bg).sum(-1) > 40]
    if len(fg) < 50:
        return (150, 150, 150)
    return tuple(int(v) for v in np.median(fg, 0))


def name_from_glb(glb_path: Path) -> str:
    """'inpaint_03_vanity_cabinet' / 'decor_05_photo_frame' -> 'vanity cabinet' / 'photo frame'."""
    stem = Path(glb_path).stem
    return re.sub(r"^(inpaint|decor|crop)_\d+_", "", stem).replace("_", " ")


def build_proxy(image_path: Path, glb_path: Path, name: str | None = None) -> bool:
    import trimesh
    name = name or name_from_glb(glb_path)
    parts = _builder(name)()
    m = trimesh.util.concatenate(parts)
    lo, hi = m.bounds
    m.apply_translation(-(lo + hi) / 2)
    m.apply_scale(1.0 / float(max(hi - lo)))
    # The orientation/mesh-check previews draw a mesh's VERTICES as points; Hunyuan meshes
    # are dense enough to read as surfaces, a few primitives are not (only rings showed).
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=0.02, max_iter=12)
    m = trimesh.Trimesh(v, f, process=False)
    rgb = _colour(image_path) if image_path and Path(image_path).exists() else (150, 150, 150)
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.tile([*rgb, 255], (len(m.vertices), 1)))
    Path(glb_path).parent.mkdir(parents=True, exist_ok=True)
    m.export(str(glb_path))
    print(f"  [proxy] {name!r}: coarse {_builder(name).__name__.strip('_') or 'box'} mesh, colour {rgb} → {Path(glb_path).name}")
    return True
