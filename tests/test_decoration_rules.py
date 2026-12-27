"""Decoration placement decision rules that need no model, GPU or VLM:
image-direction mapping, mask-blob instance counting, VGGT-vs-VLM height."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import object_placement.decorations.place_decorations as PD  # noqa: E402
from object_placement.wall_mounted.wall_mounted_object_placement import (  # noqa: E402
    _camera_axes, _project_vertex,
)


def _cam(pos, look):
    return {"position_m": list(pos), "look_at_m": list(look), "up": [0, 1, 0], "hfov_deg": 70.0}


def _px(cam, w, W=1000):
    rv, uv, fv = _camera_axes(np.array(cam["position_m"], float),
                              np.array(cam["look_at_m"], float), np.array([0.0, 1.0, 0.0]))
    fx = W / (2.0 * np.tan(np.radians(cam["hfov_deg"] / 2.0)))
    return _project_vertex(np.asarray(w, float), np.array(cam["position_m"], float),
                           rv, uv, fv, fx, W / 2.0, W * 0.375)[0]


CAMS = [_cam([0, 1.2, 0], [0, 1.0, -3]),        # looking down -Z
        _cam([0, 1.2, 0], [0, 1.0, 3]),         # looking down +Z
        _cam([2.3, 1.2, 4.0], [1.2, 0.8, 0.0]),  # oblique
        _cam([0, 1.5, 0], [3, 0.5, 0])]         # looking down +X


class TestImageRight(unittest.TestCase):
    def test_moves_right_in_the_image(self):
        for cam in CAMS:
            p = np.array(cam["look_at_m"], float)
            r = PD._image_right_horizontal(cam)
            self.assertAlmostEqual(float(r[1]), 0.0)
            self.assertGreater(_px(cam, p + 0.2 * r), _px(cam, p), cam)

    def test_arm_rest_answer_is_direction_of_travel(self):
        self.assertEqual(PD._arm_rest_move_sign({"overlap": True, "move": "right"}), 1.0)
        self.assertEqual(PD._arm_rest_move_sign({"overlap": True, "move": "left"}), -1.0)
        # older key, same meaning (the prompt always asked which way to move)
        self.assertEqual(PD._arm_rest_move_sign({"overlap": True, "direction": "right"}), 1.0)
        self.assertEqual(PD._arm_rest_move_sign({"overlap": True, "direction": "up"}), 0.0)
        self.assertEqual(PD._arm_rest_move_sign(None), 0.0)

    def test_arm_rest_move_right_increases_image_x(self):
        for cam in CAMS:
            p = np.array(cam["look_at_m"], float)
            s = PD._arm_rest_move_sign({"move": "right"})
            moved = p + s * 0.15 * PD._image_right_horizontal(cam)
            self.assertGreater(_px(cam, moved), _px(cam, p))
            s = PD._arm_rest_move_sign({"move": "left"})
            moved = p + s * 0.15 * PD._image_right_horizontal(cam)
            self.assertLess(_px(cam, moved), _px(cam, p))

    def test_nudge_loop_axes_agree(self):
        for cam in CAMS:
            _, rh, fh = PD._cam_project_fn(cam, 1000, 750)
            np.testing.assert_allclose(rh, PD._image_right_horizontal(cam), atol=1e-9)
            # "away" moves along the view direction, i.e. deeper
            p = np.array(cam["look_at_m"], float)
            c = np.array(cam["position_m"], float)
            self.assertGreater(np.linalg.norm(p + 0.3 * fh - c), np.linalg.norm(p - c))


class TestInstanceBlobs(unittest.TestCase):
    def _two_blobs(self, w2=20):
        m = np.zeros((100, 120), bool)
        m[20:80, 10:40] = True                 # blob A
        m[20:80, 50:50 + w2] = True            # blob B
        return m

    def test_two_equal_piles(self):
        self.assertEqual(PD._instance_blob_count(self._two_blobs(30)), 2)

    def test_small_fragment_is_not_a_copy(self):
        self.assertEqual(PD._instance_blob_count(self._two_blobs(5)), 1)

    def test_split_by_object_in_front_is_one(self):
        m = self._two_blobs(30)
        occ = np.zeros_like(m)
        occ[10:90, 40:50] = True               # crosses the gap
        self.assertEqual(PD._instance_blob_count(m, [occ]), 1)
        # an unrelated object elsewhere does not merge them
        far = np.zeros_like(m)
        far[90:100, 100:120] = True
        self.assertEqual(PD._instance_blob_count(m, [far]), 2)

    def test_reconcile_vlm_wins(self):
        self.assertEqual(PD._reconcile_instance_count(1, 2), 1)
        self.assertEqual(PD._reconcile_instance_count(3, 1), 3)
        self.assertEqual(PD._reconcile_instance_count(None, 2), 2)
        self.assertEqual(PD._reconcile_instance_count(0, 2), 1)


class TestVggtHeight(unittest.TestCase):
    def test_agreeing_heights_use_vggt(self):
        r, mode, _ = PD._reconcile_vggt_height(0.28, 0.32, 0.30, 0.9)
        self.assertEqual(mode, "vggt-height")
        self.assertAlmostEqual(r, 0.28 / 0.32)

    def test_occluded_shrink_rejected_when_ours_is_typical(self):
        # visible extent far below the VLM height, which is the typical one
        r, mode, _ = PD._reconcile_vggt_height(0.13, 0.32, 0.30, 0.5)
        self.assertEqual(mode, "vggt-rejected")
        self.assertAlmostEqual(r, 0.85)        # partial-mask band, not the 2-D fit
        r, mode, _ = PD._reconcile_vggt_height(0.20, 0.32, 0.30, 1.1)
        self.assertAlmostEqual(r, 1.1)

    def test_vggt_wins_when_ours_is_implausible(self):
        r, mode, _ = PD._reconcile_vggt_height(0.30, 0.80, 0.30, 1.0)
        self.assertEqual(mode, "vggt-height")
        self.assertAlmostEqual(r, 0.6)         # same clamp as before

    def test_no_typical_size(self):
        _, mode, _ = PD._reconcile_vggt_height(0.10, 0.40, None, 1.0)
        self.assertEqual(mode, "vggt-rejected")
        r, mode, _ = PD._reconcile_vggt_height(0.80, 0.40, None, 1.0)
        self.assertEqual(mode, "vggt-height")
        self.assertAlmostEqual(r, 1.6)

    def test_bleed_inflated_vggt_rejected(self):
        # a thin throw whose VGGT extent picked up the sofa behind it
        _, mode, _ = PD._reconcile_vggt_height(0.34, 0.036, 0.02, 1.0)
        self.assertEqual(mode, "vggt-rejected")


if __name__ == "__main__":
    unittest.main()
