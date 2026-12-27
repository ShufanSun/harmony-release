"""Mesh-shape guards that need no model, GPU or VLM (all calls mocked): a
rejected edit falls back to the clean cut-out, and one malformed horizontal
axis of a placed mesh is capped alone."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import object_placement.furniture.inpaint_furniture as IF  # noqa: E402
import object_placement.furniture.place_furniture_vggt as PF  # noqa: E402


def _canvas(fill: float) -> Image.Image:
    """A grey canvas whose top `fill` share of rows is foreground."""
    a = np.full((100, 100, 3), IF._BG_GREY, np.uint8)
    a[: int(round(100 * fill))] = (40, 30, 20)
    return Image.fromarray(a)


class TestFailedEditFallback(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("SCENEWEAVE_FAILED_EDIT", None)

    def tearDown(self):
        self.env.stop()

    def test_cutout_wins_and_extra_kwargs_are_ignored(self):
        cut, best = _canvas(0.16), _canvas(0.5)
        self.assertIs(IF.failed_edit_fallback(best, 1, cut), cut)
        self.assertIs(IF.failed_edit_fallback(best, 1, cut, obj_type="vanity",
                                              description="oak vanity", kind="decoration",
                                              crop=cut, describe=lambda: "x"), cut)
        self.assertIsNone(IF.failed_edit_fallback(best, 1, None))

    def test_failed_edit_best_still_wins(self):
        os.environ["SCENEWEAVE_FAILED_EDIT"] = "best"
        best = _canvas(0.5)
        self.assertIs(IF.failed_edit_fallback(best, 2, _canvas(0.1), obj_type="vanity"), best)


class TestMalformedAxis(unittest.TestCase):
    F = 1.8

    def test_deep_cube_bookcase_depth_capped(self):
        # placed 1.34 w x 1.57 d x 1.36 h vs typical 1.0 w x 0.35 d x 1.5 h
        self.assertEqual(PF._malformed_axis((1.34, 1.57, 1.36), (1.0, 0.35, 1.5),
                                            self.F, "depth"), "depth")
        self.assertEqual(PF._malformed_axis((1.34, 1.57, 1.36), (1.0, 0.35, 1.5),
                                            self.F, None), "depth")

    def test_width_depth_swap_is_orientation_not_malformed(self):
        # a tub with its front on the short side: 0.88 w x 1.49 d vs 1.7 x 0.75
        self.assertIsNone(PF._malformed_axis((0.88, 1.49, 0.63), (1.7, 0.75, 0.6),
                                             self.F, "depth"))

    def test_uniformly_big_or_other_axis_off_is_left_alone(self):
        self.assertIsNone(PF._malformed_axis((2.0, 0.8, 2.8), (1.0, 0.35, 1.5),
                                             self.F, "depth"))   # height also off
        self.assertIsNone(PF._malformed_axis((1.0, 0.5, 1.4), (1.0, 0.35, 1.5),
                                             self.F, "depth"))   # in range

    def test_only_the_line_of_sight_axis(self):
        # a long piece whose width the photo measured: not capped
        self.assertIsNone(PF._malformed_axis((4.0, 0.9, 0.85), (2.0, 0.9, 0.85),
                                             self.F, "depth"))
        self.assertEqual(PF._malformed_axis((4.0, 0.9, 0.85), (2.0, 0.9, 0.85),
                                            self.F, "width"), "width")
        self.assertIsNone(PF._malformed_axis((4.0, 0.9, 0.85), (2.0, 0.9, 0.85),
                                             self.F, None))

    def test_height_is_never_capped(self):
        self.assertIsNone(PF._malformed_axis((0.6, 0.6, 2.6), (0.6, 0.6, 1.2),
                                             self.F, "depth"))


class TestCapPlacements(unittest.TestCase):
    """_cap_malformed_axis on a synthetic deep box placed like the real case:
    front on mesh +X, turned so the front faces the camera."""

    def setUp(self):
        import trimesh
        self.tmp = tempfile.TemporaryDirectory()
        # mesh X = depth 2.0, Y = height 1.7, Z = width 1.7 (scale 0.8 -> 1.6/1.36/1.36)
        self.glb = Path(self.tmp.name) / "box.glb"
        trimesh.creation.box(extents=(2.0, 1.7, 1.7)).export(str(self.glb))
        self.R = [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]   # mesh +X -> world +Z
        self.cam = {"position_m": [1.5, 2.5, 5.8], "look_at_m": [1.6, 1.1, 2.0]}
        self.typ = {"bookcase": (1.0, 0.35, 1.5)}
        self.p_ts = mock.patch.object(PF, "typical_size_m", side_effect=lambda t: self.typ.get(t))
        self.p_tr = mock.patch.object(PF, "trait", return_value=False)
        self.p_ts.start()
        self.p_tr.start()

    def tearDown(self):
        self.p_ts.stop()
        self.p_tr.stop()
        self.tmp.cleanup()

    def _p(self, **kw):
        p = {"index": 0, "type": "bookcase", "glb_path": str(self.glb),
             "scale": [0.8, 0.8, 0.8], "rotation_3x3": self.R, "_local_front": [1.0, 0.0, 0.0],
             "position_m": [2.6, 0.0, 1.0], "wall_affinity": "right",
             "size_m": {"width_m": 1.36, "height_m": 1.36, "depth_m": 1.6}}
        p.update(kw)
        return p

    def test_depth_capped_along_mesh_x_only(self):
        p = self._p()
        PF._cap_malformed_axis([p], self.cam)
        self.assertAlmostEqual(p["scale"][0] * 2.0, 0.35, places=3)   # depth = mesh X
        self.assertEqual(p["scale"][1:], [0.8, 0.8])
        self.assertAlmostEqual(p["size_m"]["depth_m"], 0.35)
        self.assertEqual(p["_axis_capped"]["axis"], "depth")
        # axis runs along the right wall: the centre stays
        self.assertEqual(p["position_m"], [2.6, 0.0, 1.0])
        before = list(p["scale"])
        PF._cap_malformed_axis([p], self.cam)          # idempotent
        self.assertEqual(p["scale"], before)

    def test_wall_piece_keeps_its_wall_face(self):
        p = self._p(wall_affinity="back")              # depth runs into the back wall
        PF._cap_malformed_axis([p], self.cam)
        self.assertAlmostEqual(p["position_m"][2], 1.0 - (1.6 - 0.35) / 2.0, places=3)

    def test_skips(self):
        for kw in ({"is_carpet": True}, {"type": "unknown_thing"}):
            p = self._p(**kw)
            PF._cap_malformed_axis([p], self.cam)
            self.assertEqual(p["scale"], [0.8, 0.8, 0.8])
        with mock.patch.dict(os.environ, {"SCENEWEAVE_AXIS_CAP": "0"}):
            p = self._p()
            PF._cap_malformed_axis([p], self.cam)
            self.assertEqual(p["scale"], [0.8, 0.8, 0.8])
        with mock.patch.object(PF, "trait", side_effect=lambda t, n: n == "floor_covering"):
            p = self._p()
            PF._cap_malformed_axis([p], self.cam)
            self.assertEqual(p["scale"], [0.8, 0.8, 0.8])


if __name__ == "__main__":
    unittest.main()
