"""The software rasterizers used for composite renders must draw a dense mesh of
a small object about as large as a coarse mesh of the same object: sub-pixel
triangles may not be dropped.  No GPU: pure numpy."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from object_placement.wall_mounted.placements.fill_openings import _rasterize_vc_tri  # noqa: E402
from object_placement.wall_mounted.wall_mounted_object_placement import _rasterize_tri  # noqa: E402


def _project(mesh, radius_px: float, centre=(64.0, 64.0)):
    v = mesh.vertices / np.abs(mesh.vertices).max() * radius_px
    pts = np.c_[v[:, 0] + centre[0], v[:, 1] + centre[1], 5.0 + v[:, 2] * 0.01]
    return pts[mesh.faces]


def _covered_vc(mesh, radius_px):
    buf = np.zeros((128, 128, 3), np.uint8)
    zbuf = np.full((128, 128), np.inf, np.float32)
    col = np.full((3, 3), 255, np.uint8)
    for tri in _project(mesh, radius_px):
        _rasterize_vc_tri(buf, zbuf, tri, col)
    return int((buf[..., 0] > 0).sum())


def _covered_flat(mesh, radius_px):
    buf = np.zeros((128, 128, 3), np.uint8)
    for tri in _project(mesh, radius_px):
        _rasterize_tri(buf, tri[:, :2], np.array([255.0, 255.0, 255.0]), 1.0)
    return int((buf[..., 0] > 0).sum())


class SmallTriangles(unittest.TestCase):
    def setUp(self):
        self.coarse = trimesh.creation.icosphere(subdivisions=2)   # 320 faces
        self.dense = trimesh.creation.icosphere(subdivisions=6)    # ~82k faces

    def test_dense_mesh_draws_like_coarse_vertex_colour(self):
        a, b = _covered_vc(self.coarse, 15), _covered_vc(self.dense, 15)
        self.assertGreater(a, 500)
        self.assertGreater(b, 0.8 * a)

    def test_dense_mesh_draws_like_coarse_flat(self):
        a, b = _covered_flat(self.coarse, 15), _covered_flat(self.dense, 15)
        self.assertGreater(a, 500)
        self.assertGreater(b, 0.8 * a)

    def test_degenerate_triangle_draws_nothing(self):
        buf = np.zeros((16, 16, 3), np.uint8)
        zbuf = np.full((16, 16), np.inf, np.float32)
        tri = np.array([[4.0, 4.0, 1.0], [8.0, 8.0, 1.0], [12.0, 12.0, 1.0]])
        _rasterize_vc_tri(buf, zbuf, tri, np.full((3, 3), 255, np.uint8))
        self.assertEqual(int(buf.sum()), 0)


if __name__ == "__main__":
    unittest.main()
