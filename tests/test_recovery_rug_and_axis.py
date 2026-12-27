"""Offline checks (VLM mocked) for two placement fixes: a rug whose mask is
partial takes the VLM footprint; a long free-standing piece takes a room
axis instead of facing the camera."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import object_placement.furniture.place_furniture_vggt as PF  # noqa: E402

class TestCarpetVlmFootprint(unittest.TestCase):
    VLM = {"centre_x_m": 2.1, "centre_z_m": 3.1, "width_m": 2.4, "depth_m": 3.2,
           "rotation_deg": 0.0}

    def test_unreliable_mask(self):
        self.assertTrue(PF.carpet_mask_unreliable(True, 0.9))
        self.assertTrue(PF.carpet_mask_unreliable(False, 0.26))
        self.assertFalse(PF.carpet_mask_unreliable(False, 0.6))
        self.assertFalse(PF.carpet_mask_unreliable(False, None))

    def test_long_side_along_edge_and_inside_room(self):
        fp = PF.carpet_vlm_footprint(self.VLM, 4.2, 5.17, typical=(2.4, 1.7, 0.01),
                                     mask_wd=(3.42, 3.15))
        self.assertEqual(fp, (2.1, 3.1, 3.2, 2.4, 0.0))
        fp = PF.carpet_vlm_footprint({**self.VLM, "centre_x_m": 0.2}, 4.2, 5.17)
        self.assertAlmostEqual(fp[0], 1.6)              # clamped so the rug stays inside
        fp = PF.carpet_vlm_footprint({**self.VLM, "width_m": 5, "depth_m": 6}, 4.2, 5.17)
        self.assertLessEqual(fp[2], 0.95 * 4.2 + 1e-9)

    def test_implausible_answers_rejected(self):
        self.assertIsNone(PF.carpet_vlm_footprint({}, 4, 5))
        self.assertIsNone(PF.carpet_vlm_footprint({**self.VLM, "depth_m": 9.0}, 10, 10,
                                                  typical=(2.4, 1.7, 0.01)))
        self.assertIsNone(PF.carpet_vlm_footprint({**self.VLM, "width_m": 0.6, "depth_m": 0.8},
                                                  4, 5, mask_wd=(3.4, 3.1)))

    def test_mask_align_leaves_vlm_footprint(self):
        cp = {"_mask_bbox": (0, 600, 1023, 1023), "_carpet_source": "vlm",
              "world_corners": [[0.5, 0, 1.9]] * 4}
        self.assertIs(PF._carpet_mask_align(cp, {}), cp)


class TestCentreAxisSnap(unittest.TestCase):
    def test_elongated_typical_size(self):
        with mock.patch.object(PF, "typical_size_m", return_value=(1.7, 0.75, 0.6)):
            self.assertIsNotNone(PF.centre_axis_snap_reason("bathtub", (0.8, 0.8)))

    def test_square_type_keeps_camera_yaw_even_if_mesh_looks_long(self):
        with mock.patch.object(PF, "typical_size_m", return_value=(0.5, 0.5, 1.2)):
            self.assertIsNone(PF.centre_axis_snap_reason("plant", (0.32, 0.66)))

    def test_measured_footprint_when_type_unknown(self):
        with mock.patch.object(PF, "typical_size_m", return_value=None):
            self.assertIsNotNone(PF.centre_axis_snap_reason("thing", (1.6, 0.5)))
            self.assertIsNone(PF.centre_axis_snap_reason("thing", (0.6, 0.5)))

    def test_vlm_says_parallel_to_wall(self):
        with mock.patch.object(PF, "typical_size_m", return_value=(0.8, 0.8, 0.8)):
            self.assertIsNotNone(PF.centre_axis_snap_reason(
                "tub", (0.8, 0.8), ("Its long axis runs parallel to the right wall.",)))
            self.assertIsNone(PF.centre_axis_snap_reason(
                "tub", (0.8, 0.8), ("It is not parallel to any wall.",)))
            self.assertIsNone(PF.centre_axis_snap_reason("tub", (0.8, 0.8), (None, "")))

    def test_camera_facing_yaw_snaps_to_room_axis(self):
        # the bathroom tub: at (2.61, 3.51) with the camera at (1.57, 5.77) the
        # old camera-facing base yaw was ~-25 deg; a centre piece's base is now
        # the room axis toward the camera side, so it starts square (front +Z
        # = local +Z here -> yaw 0) and the cardinal snap leaves it.
        R = PF._rotation_for_affinity("centre", np.array([2.61, 0, 3.514]),
                                      np.array([1.571, 2.511, 5.774]),
                                      local_front=np.array([0.0, 0.0, 1.0]))
        yaw = np.degrees(np.arctan2(R[0][2], R[0][0]))
        self.assertAlmostEqual(yaw, round(yaw / 90.0) * 90, delta=1e-6)
        np.testing.assert_allclose(R @ np.array([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
