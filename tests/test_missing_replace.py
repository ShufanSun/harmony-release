"""check_missing: an item that matches an EXISTING object is checked for a
misplacement (placement_check) and re-placed when misplaced, left when it is
placed right and only hidden; plus the VLM box-unit rule.  Offline (mocks)."""
from __future__ import annotations

import json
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

import object_placement.object_traits as OT  # noqa: E402
from object_placement import only_segments as OS  # noqa: E402
from object_placement.missing_items import placement_check as PC  # noqa: E402
from object_placement.missing_items import recover_missing as RM  # noqa: E402

_F = dict.fromkeys(OT.TRAITS, False)
TRAITS = {"floor_lamp": {**_F, "floor_furniture": True, "light_source": True},
          "armchair": {**_F, "floor_furniture": True, "seating": True},
          "stick_vacuum": {**_F, "floor_furniture": True},
          "area_rug": {**_F, "floor_covering": True}}
SIZE = (200, 200)
CAM = {"position_m": [2.0, 1.5, 6.0], "look_at_m": [2.0, 0.6, 0.0], "up": [0, 1, 0],
       "hfov_deg": 60.0, "width_px": SIZE[0], "height_px": SIZE[1]}


def _piece(i, t, x, z, w=0.4, d=0.4, h=1.4):
    return {"index": i, "type": t, "position_m": [x, 0.0, z], "rotation_3x3": np.eye(3).tolist(),
            "size_m": {"width_m": w, "depth_m": d, "height_m": h}, "wall_affinity": "centre"}


def _hull_mask(entry, frac=1.0):
    """The photo mask of a piece standing at `entry`: its projected box hull
    (top `frac` of it only, as when its lower part is hidden in the photo)."""
    uv = PC.project_points(CAM, PC.box_corners(entry), SIZE)
    m = PC._poly_mask(PC._hull(uv), SIZE)
    if frac < 1.0:
        ys = np.nonzero(m.any(1))[0]
        cut = int(ys.min() + frac * (ys.max() - ys.min()))
        m[cut:] = False
    return m


class _Scene:
    def __init__(self, root: Path):
        self.d = root
        Image.new("RGB", SIZE, "white").save(root / "photo.png")
        (root / "camera_vggt.json").write_text(json.dumps(CAM))
        (root / "furniture" / "segmented").mkdir(parents=True)
        (root / "decorations" / "placements").mkdir(parents=True)
        self.write("decorations/segment_results.json", {"segments": []})
        self.write("decorations/placements/decoration_placements.json", [])
        (root / "scene_full.glb").write_bytes(b"old-scene")

    def write(self, rel, data):
        p = self.d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2))

    def read(self, rel):
        return json.loads((self.d / rel).read_text())

    def setup(self, placements, photo):
        """placements: placed entries; photo: {index: (type, mask)} as segmented."""
        segs = []
        for i, (t, m) in photo.items():
            mf = f"segment_{i:02d}_{t}_mask.png"
            a = np.zeros((SIZE[1], SIZE[0], 4), np.uint8); a[m] = 255
            Image.fromarray(a, "RGBA").save(self.d / "furniture" / "segmented" / mf)
            segs.append({"index": i, "type": t, "label": t.replace("_", " "),
                         "box_px": [int(v) for v in PC.mask_box(m)], "mask_file": mf})
        self.write("furniture/segment_results.json",
                   {"detected_types": [s["type"] for s in segs], "segments": segs})
        self.write("furniture/furniture_placements.json", placements)
        return {s["index"]: s for s in segs}


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        tf = root / "traits.json"
        tf.write_text(json.dumps(TRAITS))
        self.env = mock.patch.dict(os.environ, {"SCENEWEAVE_TRAITS_FILE": str(tf)}, clear=False)
        self.env.start()
        os.environ.pop(OS.ENV, None)
        os.environ.pop("SCENEWEAVE_MISSING_REPLACE", None)
        OT._loaded_from = None; OT._cache.clear(); OT._failed.clear()
        (root / "scene").mkdir()
        self.s = _Scene(root / "scene")

    def tearDown(self):
        self.env.stop()
        OT._loaded_from = None; OT._cache.clear()
        self.tmp.cleanup()


class TestPlacementCheck(_Base):
    def test_right_place_visible(self):
        lamp = _piece(0, "floor_lamp", 3.0, 1.0)
        self.s.setup([lamp], {0: ("floor_lamp", _hull_mask(lamp))})
        c = PC.assess(self.s.d, "furniture", 0)
        self.assertEqual(c["verdict"], "visible", c)
        self.assertGreater(c["cover"], 0.9)

    def test_projects_elsewhere_is_misplaced(self):
        true = _piece(0, "floor_lamp", 3.2, 1.0)
        placed = _piece(0, "floor_lamp", 1.2, 1.0)     # landed ~2 m to the left
        self.s.setup([placed], {0: ("floor_lamp", _hull_mask(true, frac=0.4))})  # only the shade shows
        c = PC.assess(self.s.d, "furniture", 0)
        self.assertEqual(c["verdict"], "misplaced", c)
        self.assertIn("left", c["reason"])
        self.assertLess(c["centre_offset_px"][0], 0)

    def test_shade_only_photo_but_right_place_is_not_misplaced(self):
        # the base hidden in the photo must not read as a misplacement
        lamp = _piece(0, "floor_lamp", 3.0, 1.0)
        self.s.setup([lamp], {0: ("floor_lamp", _hull_mask(lamp, frac=0.35))})
        self.assertNotEqual(PC.assess(self.s.d, "furniture", 0)["verdict"], "misplaced")

    def test_hidden_as_in_photo_is_occluded(self):
        vac = _piece(8, "stick_vacuum", 2.0, 0.4, w=0.25, d=0.25, h=1.1)
        chair = _piece(5, "armchair", 2.0, 1.4, w=1.0, d=0.8, h=1.3)   # in front of it
        vis = _hull_mask(vac, frac=0.15)                  # the photo shows only its top too
        self.s.setup([vac, chair], {8: ("stick_vacuum", vis), 5: ("armchair", _hull_mask(chair))})
        c = PC.assess(self.s.d, "furniture", 8)
        self.assertEqual(c["verdict"], "occluded", c)
        self.assertEqual(c["occluder"]["index"], 5)

    def test_hidden_in_render_but_seen_in_photo_is_misplaced(self):
        # right image column, wrong depth: behind the chair in the render, in
        # front of it in the photo (fully visible there)
        vac = _piece(8, "stick_vacuum", 2.0, 0.4, w=0.25, d=0.25, h=1.1)
        chair = _piece(5, "armchair", 2.0, 1.4, w=1.0, d=0.8, h=1.3)
        self.s.setup([vac, chair], {8: ("stick_vacuum", _hull_mask(vac)),
                                    5: ("armchair", _hull_mask(chair))})
        c = PC.assess(self.s.d, "furniture", 8)
        self.assertEqual(c["verdict"], "misplaced", c)
        self.assertIn("depth", c["reason"])

    def test_not_placed_and_no_camera(self):
        lamp = _piece(0, "floor_lamp", 3.0, 1.0)
        self.s.setup([], {0: ("floor_lamp", _hull_mask(lamp))})
        self.assertEqual(PC.assess(self.s.d, "furniture", 0)["verdict"], "not_placed")
        self.s.setup([lamp], {0: ("floor_lamp", _hull_mask(lamp))})
        (self.s.d / "camera_vggt.json").unlink()
        self.assertEqual(PC.assess(self.s.d, "furniture", 0)["verdict"], "unknown")

    def test_wall_object(self):
        self.s.write("wall_mounted/segment_results.json",
                     {"segments": [{"index": 1, "type": "art", "box_px": [50, 20, 80, 60]}]})
        self.s.write("wall_mounted/placements/object_placements.json",
                     [{"segment_index": 1, "type": "art", "bbox_px": [120, 20, 150, 60]}])
        self.assertEqual(PC.assess(self.s.d, "wall", 1)["verdict"], "misplaced")
        self.s.write("wall_mounted/placements/object_placements.json",
                     [{"segment_index": 1, "type": "art", "bbox_px": [51, 20, 80, 61]}])
        self.assertEqual(PC.assess(self.s.d, "wall", 1)["verdict"], "visible")


class TestReplaceRound(_Base):
    TRUE = _piece(0, "floor_lamp", 3.2, 1.0)
    WRONG = _piece(0, "floor_lamp", 1.2, 1.0)
    CHAIR = _piece(5, "armchair", 2.0, 2.5, w=1.0, d=0.8, h=0.9)

    def _scene(self):
        self.segs = self.s.setup([dict(self.WRONG), dict(self.CHAIR)],
                                 {0: ("floor_lamp", _hull_mask(self.TRUE, frac=0.4)),
                                  5: ("armchair", _hull_mask(self.CHAIR))})
        b = self.segs[0]["box_px"]
        return [{"type": "floor lamp", "domain": "furniture", "box_px": b, "confidence": 0.9}]

    def _fns(self, calls):
        def mk(n):
            return lambda: calls.append((n, os.environ.get(OS.ENV)))
        return {n: mk(n) for n in ["inpaint_furniture", "furniture_placement_analysis",
                                   "furniture_object_generation", "furniture_materials",
                                   "place_decorations", "decoration_materials",
                                   "ceiling_placement", "lighting", "assemble_scene",
                                   "wall_mounted_placement"]}

    def _place_to(self, where):
        def place(out_dir, only, carpet_only, use_vlm, base):
            # the real stage rewrites the file with only what it placed
            self.place_calls.append((list(only), carpet_only, os.environ.get(OS.ENV)))
            self.s.write("furniture/furniture_placements.json",
                         [dict(where, index=i) for i in only])
        return place

    def test_misplaced_piece_is_re_placed_alone(self):
        found = self._scene()
        calls, self.place_calls, rebakes = [], [], []
        summ = RM.recover(self.s.d, self.s.d / "photo.png", found, self._fns(calls),
                          place_furniture_fn=self._place_to(self.TRUE),
                          rebake_furniture_fn=lambda o, p, b=None: rebakes.append(p))
        self.assertFalse(summ["rolled_back"], summ)
        self.assertEqual(summ["recovered"], [])
        self.assertEqual([(r["index"], r["status"]) for r in summ["re_placed"]], [(0, "re-placed")])
        self.assertEqual(summ["skipped"][0]["placement_check"]["verdict"], "misplaced")
        self.assertEqual(self.place_calls, [([0], False, "furniture:0")])   # that index only
        pl = {e["index"]: e for e in self.s.read("furniture/furniture_placements.json")}
        self.assertEqual(pl[5], self.CHAIR)                                   # others fixed
        self.assertAlmostEqual(pl[0]["position_m"][0], 3.2)
        names = [c[0] for c in calls]
        self.assertNotIn("inpaint_furniture", names)            # its GLB/inpainting are kept
        self.assertNotIn("furniture_object_generation", names)
        # nothing rests on the lamp: the decorations are kept as placed
        self.assertEqual(names, ["decoration_materials",
                                 "ceiling_placement", "lighting", "assemble_scene"])
        self.assertEqual(len(rebakes), 1)
        self.assertEqual(RM._read_json(self.s.d / "_missing_recovery" / "summary.json")["re_placed"][0]["index"], 0)

    def test_re_placed_piece_takes_its_decorations_along(self):
        found = self._scene()
        self.s.write("decorations/segment_results.json", {"segments": [
            {"seg_index": 0, "furniture_index": 0, "phrase": "shade", "box_px": [1, 1, 2, 2]}]})
        calls, self.place_calls = [], []
        summ = RM.recover(self.s.d, self.s.d / "photo.png", found, self._fns(calls),
                          place_furniture_fn=self._place_to(self.TRUE),
                          rebake_furniture_fn=lambda o, p, b=None: None)
        self.assertFalse(summ["rolled_back"], summ)
        self.assertEqual([c[0] for c in calls][0], "place_decorations")

    def test_re_placement_not_closer_keeps_the_old_one(self):
        found = self._scene()
        calls, self.place_calls, rebakes = [], [], []
        still_wrong = _piece(0, "floor_lamp", 1.0, 1.2)
        summ = RM.recover(self.s.d, self.s.d / "photo.png", found, self._fns(calls),
                          place_furniture_fn=self._place_to(still_wrong),
                          rebake_furniture_fn=lambda o, p, b=None: rebakes.append(p))
        self.assertEqual(summ["re_placed"], [])
        self.assertIn("kept the old placement", summ["re_place_kept"][0]["status"])
        pl = {e["index"]: e for e in self.s.read("furniture/furniture_placements.json")}
        self.assertEqual(pl[0], self.WRONG)
        self.assertTrue(summ["rolled_back"])           # nothing changed → scene restored as it was
        self.assertNotIn("lighting", [c[0] for c in calls])

    def test_occluded_piece_is_left(self):
        vac = _piece(8, "stick_vacuum", 2.0, 0.4, w=0.25, d=0.25, h=1.1)
        chair = _piece(5, "armchair", 2.0, 1.4, w=1.0, d=0.8, h=1.3)
        segs = self.s.setup([vac, chair], {8: ("stick_vacuum", _hull_mask(vac, frac=0.15)),
                                           5: ("armchair", _hull_mask(chair))})
        before = (self.s.d / "furniture" / "furniture_placements.json").read_text()
        found = [{"type": "vacuum", "domain": "furniture", "box_px": segs[8]["box_px"],
                  "confidence": 0.9}]
        calls, self.place_calls = [], []
        summ = RM.recover(self.s.d, self.s.d / "photo.png", found, self._fns(calls),
                          place_furniture_fn=self._place_to(vac))
        self.assertEqual(summ["skipped"][0]["placement_check"]["verdict"], "occluded")
        self.assertEqual(summ["re_placed"], [])
        self.assertEqual(self.place_calls, [])
        self.assertEqual(calls, [])
        self.assertEqual((self.s.d / "furniture" / "furniture_placements.json").read_text(), before)

    def test_switch_off_and_failure_rolls_back(self):
        found = self._scene()
        with mock.patch.dict(os.environ, {"SCENEWEAVE_MISSING_REPLACE": "0"}):
            self.place_calls = []
            summ = RM.recover(self.s.d, self.s.d / "photo.png", found, self._fns([]),
                              place_furniture_fn=self._place_to(self.TRUE))
            self.assertEqual(self.place_calls, [])
            self.assertNotIn("placement_check", summ["skipped"][0])
        before = (self.s.d / "furniture" / "furniture_placements.json").read_text()
        fns = self._fns([])
        fns["lighting"] = lambda: (_ for _ in ()).throw(RuntimeError("lighting broke"))
        self.place_calls = []
        summ = RM.recover(self.s.d, self.s.d / "photo.png", found, fns,
                          place_furniture_fn=self._place_to(self.TRUE),
                          rebake_furniture_fn=lambda o, p, b=None: None)
        self.assertTrue(summ["rolled_back"])
        self.assertEqual(summ["re_placed"], [])
        self.assertEqual((self.s.d / "furniture" / "furniture_placements.json").read_text(), before)

    def test_mocked_assess_decides(self):
        found = self._scene()
        seen = []
        def assess(out_dir, dom, idx, box):
            seen.append((dom, idx))
            return {"verdict": "occluded", "reason": "mock"}
        self.place_calls = []
        summ = RM.recover(self.s.d, self.s.d / "photo.png", found, self._fns([]),
                          assess_fn=assess, place_furniture_fn=self._place_to(self.TRUE))
        self.assertEqual(seen, [("furniture", 0)])
        self.assertEqual(self.place_calls, [])
        self.assertEqual(summ["skipped"][0]["existing"]["index"], 0)


class TestReplaceWall(_Base):
    _fns = TestReplaceRound._fns
    def _wall(self, placed_box):
        self.s.setup([], {})
        self.s.write("wall_mounted/segment_results.json",
                     {"segments": [{"index": 1, "type": "art", "box_px": [50, 20, 80, 60]}]})
        self.s.write("wall_mounted/placements/object_placements.json",
                     [{"segment_index": 1, "type": "art", "bbox_px": placed_box}])
        return [{"type": "framed art", "domain": "wall", "box_px": [50, 20, 80, 60],
                 "confidence": 0.9}]

    def _fns_wall(self, calls, new_box):
        fns = self._fns(calls)
        def wall():
            calls.append(("wall_mounted_placement", None))
            self.s.write("wall_mounted/placements/object_placements.json",
                         [{"segment_index": 1, "type": "art", "bbox_px": new_box}])
        fns["wall_mounted_placement"] = wall
        return fns

    def test_misplaced_wall_object_re_placed(self):
        found = self._wall([120, 20, 150, 60])
        calls = []
        summ = RM.recover(self.s.d, self.s.d / "photo.png", found,
                          self._fns_wall(calls, [50, 20, 80, 60]),
                          rebake_furniture_fn=lambda o, p, b=None: None)
        self.assertEqual([r["index"] for r in summ["re_placed"]], [1])
        self.assertEqual([c[0] for c in calls][:2], ["wall_mounted_placement", "place_decorations"])

    def test_wall_not_closer_is_put_back(self):
        found = self._wall([120, 20, 150, 60])
        summ = RM.recover(self.s.d, self.s.d / "photo.png", found,
                          self._fns_wall([], [130, 20, 160, 60]),
                          rebake_furniture_fn=lambda o, p, b=None: None)
        self.assertEqual(summ["re_placed"], [])
        self.assertEqual(self.s.read("wall_mounted/placements/object_placements.json")[0]["bbox_px"],
                         [120, 20, 150, 60])


class TestBoxUnits(unittest.TestCase):
    def test_pixels_on_a_1024_photo_are_not_stretched(self):
        from object_placement.missing_items import place_missing_items as P
        self.assertEqual(P._sanitise_box([860, 345, 962, 548], 1024, 1024), [860, 345, 962, 548])
        # a clearly larger photo: an all-<=1000 box is the 0-1000 grid
        self.assertEqual(P._sanitise_box([500, 500, 600, 700], 2000, 1600), [1000, 800, 1200, 1120])
        self.assertEqual(P._sanitise_box([500, 500, 600, 700], 2000, 1600, grid=False),
                         [500, 500, 600, 700])

    def test_one_unit_per_answer(self):
        from object_placement.missing_items import place_missing_items as P
        ans = {"missing": [{"type": "rug", "domain": "furniture", "box_px": [0, 625, 1900, 1010],
                            "confidence": .9},
                           {"type": "lamp", "domain": "furniture", "box_px": [860, 345, 962, 548],
                            "confidence": .8}]}
        with mock.patch.object(P, "_vlm_call_json", return_value=ans):
            out = P._vlm_detect_missing(Image.new("RGB", (2000, 1600)), Image.new("RGB", (64, 64)), set())
        self.assertEqual(out[1]["box_px"], [860, 345, 962, 548])     # pixels: x=1900 says so

    def test_box_recovery_rule(self):
        from object_placement import vlm_box_recovery as V
        self.assertEqual(V._sane_box([860, 345, 962, 548], 1024, 1024)[:2], [860, 345])


if __name__ == "__main__":
    unittest.main()
