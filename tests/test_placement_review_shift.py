"""Furniture placement rules that need no model, GPU or VLM: the scene review's
image-shift -> world-move conversion, a targeted re-run keeping a saved rug,
and the centre-piece base yaw."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import object_placement.furniture.place_furniture_vggt as PF  # noqa: E402
from object_placement.wall_mounted.wall_mounted_object_placement import (  # noqa: E402
    _camera_axes, _project_vertex,
)

# A camera yawed ~38 deg, standing in the front-right of the room and looking
# toward the back-left (the livingroom case where the sign flipped).
YAWED = {"position_m": [3.95, 1.31, 4.83], "look_at_m": [2.43, 0.90, 2.86], "up": [0, 1, 0],
         "hfov_deg": 54.0, "width_px": 1024, "height_px": 1024}
FRONTAL = {"position_m": [2.0, 1.4, 5.0], "look_at_m": [2.0, 1.0, 0.0], "up": [0, 1, 0],
           "hfov_deg": 60.0, "width_px": 1000, "height_px": 1000}


def _px(cam, w):
    rv, uv, fv = _camera_axes(np.array(cam["position_m"], float),
                              np.array(cam["look_at_m"], float), np.array([0.0, 1.0, 0.0]))
    W = float(cam["width_px"])
    fx = W / (2.0 * np.tan(np.radians(cam["hfov_deg"] / 2.0)))
    q = _project_vertex(np.asarray(w, float), np.array(cam["position_m"], float),
                        rv, uv, fv, fx, W / 2.0, float(cam["height_px"]) / 2.0)
    return np.array(q[:2])


def _moved_px(cam, pos, mv):
    a = np.asarray(pos, float)
    return _px(cam, a + np.array([mv["dx"], 0.0, mv["dz"]])) - _px(cam, a)


class ImageShiftToWorld(unittest.TestCase):
    def test_right_shift_moves_right_with_yawed_camera(self):
        pos = [2.0, 0.0, 0.26]
        for wa in ("centre", "back"):
            mv = PF._image_shift_to_world({"position_m": pos}, (145, 0), YAWED, wa, 5.0)
            d = _moved_px(YAWED, pos, mv)
            self.assertAlmostEqual(d[0], 145.0, delta=3.0, msg=wa)
            self.assertGreater(mv["dx"], 0.0, msg=wa)

    def test_back_wall_piece_keeps_wall_distance_and_lr_part(self):
        # right-and-up request (the lamp, 0024): the up part is into the wall
        pos = [2.0, 0.0, 0.26]
        mv = PF._image_shift_to_world({"position_m": pos}, (145, -170), YAWED, "back", 5.0)
        self.assertEqual(mv["dz"], 0.0)
        self.assertGreater(mv["dx"], 0.5)
        self.assertAlmostEqual(_moved_px(YAWED, pos, mv)[0], 145.0, delta=3.0)

    def test_side_wall_piece_slides_along_its_wall(self):
        pos = [0.3, 0.0, 2.0]
        mv = PF._image_shift_to_world({"position_m": pos}, (0, 60), FRONTAL, "left", 5.0)
        self.assertEqual(mv["dx"], 0.0)
        self.assertGreater(mv["dz"], 0.0)            # down in the image = nearer
        d = _moved_px(FRONTAL, pos, mv)
        # a diagonal wall track: the request's part along the track is made
        tr = _px(FRONTAL, [0.3, 0.0, 2.05]) - _px(FRONTAL, pos)
        u = tr / np.linalg.norm(tr)
        self.assertAlmostEqual(float(d @ u), 60.0 * u[1], delta=2.0)

    def test_vertical_shift_is_depth_for_floor_piece(self):
        pos = [2.0, 0.0, 2.5]
        up = PF._image_shift_to_world({"position_m": pos}, (0, -50), FRONTAL, "centre", 5.0)
        dn = PF._image_shift_to_world({"position_m": pos}, (0, 50), FRONTAL, "centre", 5.0)
        self.assertLess(up["dz"], -0.1)
        self.assertGreater(dn["dz"], 0.1)
        self.assertAlmostEqual(up["dx"], 0.0, delta=1e-6)
        self.assertAlmostEqual(_moved_px(FRONTAL, pos, dn)[1], 50.0, delta=1.0)

    def test_cap(self):
        mv = PF._image_shift_to_world({"position_m": [2.0, 0.0, 0.26]}, (145, 0), YAWED,
                                      "back", 0.4)
        self.assertAlmostEqual(np.hypot(mv["dx"], mv["dz"]), 0.4, places=6)
        self.assertGreater(mv["raw_m"], 0.4)


class KeptCarpet(unittest.TestCase):
    def _dir(self, entries):
        d = Path(tempfile.mkdtemp())
        (d / "furniture").mkdir()
        img = d / "furniture" / "rug.png"
        img.write_bytes(b"x")
        for e in entries:
            if e.get("carpet_img") == "IMG":
                e["carpet_img"] = str(img)
        (d / "furniture" / "furniture_placements.json").write_text(json.dumps(entries))
        return d

    def test_targeted_rerun_keeps_saved_rug(self):
        rug = {"index": 9, "is_carpet": True, "carpet_img": "IMG", "_tex_rotation_deg": -90,
               "world_corners": [[0.5, 0, 1.7], [3.8, 0, 1.7], [3.8, 0, 4.2], [0.5, 0, 4.2]],
               "position_m": [2.15, 0, 2.95]}
        d = self._dir([rug, {"index": 0, "type": "floor_lamp", "position_m": [1, 0, 1]}])
        kept = PF._previous_carpet_placements(d, [0, 8], False)
        self.assertEqual(set(kept), {9})
        self.assertEqual(kept[9]["_tex_rotation_deg"], -90)
        self.assertEqual(kept[9]["world_corners"][1], [3.8, 0, 1.7])
        self.assertTrue(kept[9]["_kept_placement"])

    def test_full_or_carpet_runs_lay_rugs_afresh(self):
        rug = {"index": 9, "is_carpet": True, "carpet_img": "IMG",
               "world_corners": [[0, 0, 0]] * 4}
        d = self._dir([rug])
        self.assertEqual(PF._previous_carpet_placements(d, None, False), {})
        self.assertEqual(PF._previous_carpet_placements(d, [], True), {})
        self.assertEqual(PF._previous_carpet_placements(d, [9], False), {})


class CentreBaseYaw(unittest.TestCase):
    def test_centre_front_faces_plus_z_wherever_the_camera_is(self):
        for cam_x in (-1.0, 2.0, 5.0):
            R = PF._rotation_for_affinity("centre", np.array([1.0, 0.0, 2.0]),
                                          np.array([cam_x, 1.4, 5.0]),
                                          local_front=np.array([0.0, 0.0, -1.0]))
            front = R @ np.array([0.0, 0.0, -1.0])
            np.testing.assert_allclose(front, [0.0, 0.0, 1.0], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
