"""Furniture placement: a converged VLM size, a photo-matched fine yaw and the
side-wall geometry survive the later geometric passes.  No model, GPU or VLM."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trimesh  # noqa: E402

import object_placement.furniture.place_furniture_vggt as PF  # noqa: E402
from object_placement.wall_mounted.wall_mounted_object_placement import _project_vertex  # noqa: E402


def _cam():
    return {"position_m": [2.0, 1.5, 6.0], "look_at_m": [2.0, 0.6, 0.0],
            "up": [0, 1, 0], "hfov_deg": 60.0, "width_px": 1024, "height_px": 1024}


def _axes(cam):
    cp = np.array(cam["position_m"], float)
    r, u, f = PF._camera_axes(cp, np.array(cam["look_at_m"], float), np.array([0.0, 1.0, 0.0]))
    fx = cam["width_px"] / (2.0 * np.tan(np.radians(cam["hfov_deg"] / 2.0)))
    return cp, r, u, f, fx


def _bbox(verts, cam):
    cp, r, u, f, fx = _axes(cam)
    q = np.array([_project_vertex(v, cp, r, u, f, fx, 512.0, 512.0)[:2] for v in verts])
    return q.min(0), q.max(0)


class TestDominantSizeRatio(unittest.TestCase):
    def test_largest_dimension_is_matched(self):
        # squat mesh (wide shade) asked to be a 1.6 m lamp: height wins
        f = PF._dominant_size_ratio((0.45, 0.97, 0.48), (0.45, 1.6, 0.45))
        self.assertAlmostEqual(0.97 * f, 1.6, places=6)

    def test_width_and_depth_pair_by_size(self):
        # the critique gives a car's length as depth; the mesh carries it as width
        f = PF._dominant_size_ratio((3.49, 2.25, 2.21), (1.65, 1.50, 3.60))
        self.assertAlmostEqual(3.49 * f, 3.60, places=6)

    def test_band_around_dominant(self):
        lo, hi = PF._vlm_scale_band((2.0, 2.0, 2.0), [1.0, 1.0, 1.0], tol=0.15)
        self.assertAlmostEqual(lo, 0.425)
        self.assertAlmostEqual(hi, 0.575)
        self.assertIsNone(PF._vlm_scale_band((2.0, 2.0, 2.0), None))
        self.assertIsNone(PF._vlm_scale_band((2.0, 2.0, 2.0), [1.0, 0.0, 1.0]))


class TestSmallHelpers(unittest.TestCase):
    def test_side_wall_half_extents_swap(self):
        self.assertEqual(PF._room_half_extents_xz(2.6, 0.4, "left"), (0.2, 1.3))
        self.assertEqual(PF._room_half_extents_xz(2.6, 0.4, "right"), (0.2, 1.3))
        self.assertEqual(PF._room_half_extents_xz(2.6, 0.4, "back"), (1.3, 0.2))
        self.assertEqual(PF._room_half_extents_xz(2.6, 0.4, "centre"), (1.3, 0.2))

    def test_bbox_touches_frame(self):
        self.assertTrue(PF._bbox_touches_frame((559, 492, 1023, 1023), 1024, 1024))
        self.assertTrue(PF._bbox_touches_frame((0, 100, 200, 300), 1024, 1024))
        self.assertFalse(PF._bbox_touches_frame((537, 446, 784, 667), 1024, 1024))

    def test_photo_fine_yaw(self):
        self.assertAlmostEqual(PF._photo_fine_yaw_rad({"_fine_rotation_total_deg": 12.0}),
                               np.radians(12.0))
        self.assertAlmostEqual(PF._photo_fine_yaw_rad({"_fine_rotation_total_deg": 10.0,
                                                       "_post_fine_rotation_deg": -4.0}),
                               np.radians(6.0))
        self.assertEqual(PF._photo_fine_yaw_rad({}), 0.0)
        self.assertEqual(PF._photo_fine_yaw_rad({"_fine_rotation_total_deg": 90.0}), 0.0)
        with mock.patch.dict(os.environ, {"SCENEWEAVE_KEEP_FINE_YAW": "0"}):
            self.assertEqual(PF._photo_fine_yaw_rad({"_fine_rotation_total_deg": 12.0}), 0.0)

    def test_size_key_and_converged_size(self):
        self.assertEqual(PF._placement_size_key(
            {"size_m": {"width_m": 1.8, "height_m": 1.4, "depth_m": 4.7}, "scale": [2.0] * 3}), 4.7)
        self.assertEqual(PF._placement_size_key({"scale": [1.5, 1.5, 1.5]}), 1.5)
        self.assertEqual(PF._converged_vlm_size(
            {"_vlm_size_converged": True, "_vlm_size_m": [0.75, 0.8, 0.8]}), (0.75, 0.8, 0.8))
        self.assertIsNone(PF._converged_vlm_size({"_vlm_size_m": [0.75, 0.8, 0.8]}))


class TestPreviewPose(unittest.TestCase):
    """The review preview must pose a mesh like the final render does."""

    def test_centred_mesh_rests_on_the_floor(self):
        mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))     # origin at its centre
        pl = {"scale": [0.5, 0.5, 0.5], "rotation_3x3": np.eye(3).tolist(),
              "position_m": [2.0, 0.0, 2.0], "wall_affinity": "centre", "type": "pouf",
              "glb_path": "/nonexistent/x.glb"}
        v = PF._placed_world_verts(pl, mesh, _cam())
        self.assertAlmostEqual(float(v[:, 1].min()), -0.015, places=3)
        self.assertAlmostEqual(float(v[:, 1].max()), 0.985, places=3)
        self.assertAlmostEqual(float(v[:, 0].mean()), 2.0, places=6)
        self.assertAlmostEqual(float(v[:, 2].mean()), 2.0, places=6)

    def test_rotation_override(self):
        mesh = trimesh.creation.box(extents=(2.0, 1.0, 0.5))
        pl = {"scale": [1.0, 1.0, 1.0], "rotation_3x3": np.eye(3).tolist(),
              "position_m": [2.0, 0.0, 2.0], "wall_affinity": "centre", "type": "pouf",
              "glb_path": "/nonexistent/x.glb"}
        v = PF._placed_world_verts(pl, mesh, _cam(), rotation=PF._rotation_y(np.pi / 2))
        ext = v.max(0) - v.min(0)
        self.assertAlmostEqual(float(ext[0]), 0.5, places=4)
        self.assertAlmostEqual(float(ext[2]), 2.0, places=4)


class TestMaskAlignKeepsConvergedSize(unittest.TestCase):
    """A mask smaller than the converged VLM size (the visible part of an
    occluded piece) moves the piece but no longer shrinks it past the band."""

    def _run(self, locked):
        cam = _cam()
        cp, r, u, f, fx = _axes(cam)
        mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
        v = np.asarray(mesh.vertices, float)
        bounds = np.asarray(mesh.bounds, float)
        pos = np.array([2.0, 0.0, 2.5])
        # target: what a 0.6 m cube at the same spot projects to
        small = (v - [0.0, -1.0, 0.0]) * 0.3 + pos
        (x1, y1), (x2, y2) = _bbox(small, cam)
        _, scale, *_ = PF._align_and_scale_to_mask(
            v, bounds, np.array([0.5, 0.5, 0.5]), np.eye(3), pos.copy(),
            x1, y1, x2, y2, cp, r, u, f, fx, 512.0, 512.0,
            "centre", False, 5.0, 6.0, n_passes=4,
            vlm_size_locked=locked, vlm_size_m=[1.0, 1.0, 1.0],
            local_front=np.array([0.0, 0.0, 1.0]))
        return np.asarray(scale, float)

    def test_locked_size_stays_in_band(self):
        s = self._run(True)
        self.assertTrue(np.all(s >= 0.425 - 1e-9), s)

    def test_unlocked_size_follows_mask(self):
        s = self._run(False)
        self.assertLess(float(s[0]), 0.425)


class TestBottomClippedDepth(unittest.TestCase):
    def test_bound_when_top_ray_is_level(self):
        cam = np.array([4.5, 0.74, 5.7])
        fp = np.array([3.84, 0.0, 3.0])
        level = np.array([0.1, 0.0005, -1.0])          # top edge at camera height
        q, how = PF._bottom_clipped_floor_point(fp, cam, level, 0.8, 0.9)
        self.assertEqual(how, "bound")
        d0 = np.hypot(*(fp - cam)[[0, 2]])
        d1 = np.hypot(*(q - cam)[[0, 2]])
        self.assertAlmostEqual(d0 - d1, 0.45, places=6)

    def test_top_edge_locates_piece(self):
        cam = np.array([0.0, 1.6, 0.0])
        # piece top (0.8 m) seen 2 m away along -Z; frame-edge floor point 4 m away
        top = np.array([0.0, 0.8 - 1.6, -2.0])
        q, how = PF._bottom_clipped_floor_point(np.array([0.0, 0.0, -4.0]), cam, top, 0.8, 0.6)
        self.assertEqual(how, "top")
        self.assertAlmostEqual(float(q[2]), -2.0, places=6)


class TestFixedContext(unittest.TestCase):
    def test_saved_pieces_kept_and_restored(self):
        import json, tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "furniture" / "objects").mkdir(parents=True)
            glb = root / "furniture" / "objects" / "a.glb"
            glb.write_bytes(b"x")
            saved = [
                {"index": 1, "type": "sofa", "glb_path": str(glb), "position_m": [1, 0, 1],
                 "rotation_3x3": np.eye(3).tolist(), "scale": [1, 1, 1]},
                {"index": 2, "type": "chair", "glb_path": str(glb), "position_m": [2, 0, 2],
                 "rotation_3x3": np.eye(3).tolist(), "scale": [1, 1, 1]},
                {"index": 3, "type": "rug", "is_carpet": True, "position_m": [0, 0, 0]},
                {"index": 4, "type": "lamp", "glb_path": str(root / "missing.glb"),
                 "position_m": [3, 0, 3]},
            ]
            (root / "furniture" / "furniture_placements.json").write_text(json.dumps(saved))
            kept = PF._previous_fixed_placements(root, [2], False)
            self.assertEqual([k["index"] for k in kept], [1])
            self.assertEqual(PF._previous_fixed_placements(root, None, False), [])
            k = kept[0]
            k["position_m"][0] = 9.0
            k["scale"] = [2, 2, 2]
            self.assertEqual(PF._restore_kept_poses(kept), 1)
            self.assertEqual(k["position_m"], [1, 0, 1])
            self.assertEqual(k["scale"], [1, 1, 1])
            self.assertEqual(PF._restore_kept_poses(kept), 0)


if __name__ == "__main__":
    unittest.main()
