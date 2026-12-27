"""check_missing recovery: routing, append-only contracts, the only-segments
switch and the never-fatal rollback.  Offline: no GPU, no servers (every stage,
SAM2 and the placement are mocks)."""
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
from object_placement.missing_items import recover_missing as RM  # noqa: E402

_F = dict.fromkeys(OT.TRAITS, False)
TRAITS = {
    "area_rug":     {**_F, "floor_covering": True},
    "sofa":         {**_F, "floor_furniture": True, "seating": True, "multi_seat": True},
    "coffee_table": {**_F, "floor_furniture": True, "table": True},
    "side_table":   {**_F, "floor_furniture": True, "table": True},
    "floor_lamp":   {**_F, "floor_furniture": True, "light_source": True},
    "vase":         {**_F, "small_decor": True},
    "framed_picture": {**_F, "wall_mounted": True, "framed_art": True},
    "chandelier":   {**_F, "ceiling_mounted": True, "light_source": True},
}


def _mask(path: Path, box, size=(200, 100)):
    a = np.zeros((size[1], size[0], 4), np.uint8)
    x0, y0, x1, y1 = box
    a[y0:y1, x0:x1] = 255
    Image.fromarray(a, "RGBA").save(path)


class _Scene:
    """A tiny finished scene: furniture 0..2 placed, one decoration."""

    def __init__(self, root: Path):
        self.d = root
        Image.new("RGB", (200, 100), "white").save(root / "photo.png")
        (root / "furniture" / "segmented").mkdir(parents=True)
        (root / "decorations" / "placements").mkdir(parents=True)
        segs = []
        for i, (t, b) in enumerate([("sofa", [10, 30, 60, 70]),
                                    ("coffee_table", [80, 60, 120, 90]),
                                    ("floor_lamp", [150, 10, 170, 80])]):
            mf = f"segment_{i:02d}_{t}_mask.png"
            _mask(root / "furniture" / "segmented" / mf, b)
            segs.append({"index": i, "type": t, "label": t.replace("_", " "),
                         "box_px": b, "mask_file": mf})
        self.write("furniture/segment_results.json",
                   {"detected_types": [s["type"] for s in segs], "segments": segs})
        self.write("decorations/segment_results.json", {"segments": [
            {"seg_index": 0, "furniture_index": 1, "phrase": "vase", "box_px": [95, 50, 105, 60]}]})
        self.placements = [
            {"index": 0, "type": "sofa", "position_m": [1.0, 0.0, 1.0],
             "rotation_3x3": np.eye(3).tolist(), "size_m": {"width_m": 2.0, "depth_m": 0.9},
             "wall_affinity": "centre"},
            {"index": 1, "type": "coffee_table", "position_m": [2.5, 0.0, 2.5],
             "rotation_3x3": np.eye(3).tolist(), "size_m": {"width_m": 1.0, "depth_m": 0.6},
             "wall_affinity": "centre"}]
        self.write("furniture/furniture_placements.json", self.placements)
        self.write("decorations/placements/decoration_placements.json",
                   [{"seg_index": 0, "phrase": "vase", "glb_path": "x.glb"}])
        (root / "scene_full.glb").write_bytes(b"old-scene")

    def write(self, rel, data):
        p = self.d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2))

    def read(self, rel):
        return json.loads((self.d / rel).read_text())


def _fake_sam2(request, result):
    """Stands in for sam2_add_segments.py: writes the named files, every item ok."""
    req = json.loads(Path(request).read_text())
    out = []
    for it in req["items"]:
        sd = Path(it["seg_dir"]); sd.mkdir(parents=True, exist_ok=True)
        rec = {"key": it["key"], "ok": True, "sam_score": 0.9, "coverage": 0.2,
               "mask_file": f"{it['stem']}_mask.png", "canvas_file": f"{it['stem']}_canvas.png"}
        _mask(sd / rec["mask_file"], it["box_px"])
        (sd / rec["canvas_file"]).write_bytes(b"png")
        if it.get("crop"):
            rec["crop_file"] = f"{it['stem']}_crop.png"
            (sd / rec["crop_file"]).write_bytes(b"png")
        out.append(rec)
    Path(result).write_text(json.dumps({"items": out}))
    _fake_sam2.requests.append(req)


_fake_sam2.requests = []


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        tf = root / "traits.json"
        tf.write_text(json.dumps(TRAITS))
        self.env = mock.patch.dict(os.environ, {"SCENEWEAVE_TRAITS_FILE": str(tf)}, clear=False)
        self.env.start()
        os.environ.pop(OS.ENV, None)
        OT._loaded_from = None; OT._cache.clear(); OT._failed.clear()
        (root / "scene").mkdir()
        self.s = _Scene(root / "scene")
        _fake_sam2.requests.clear()

    def tearDown(self):
        self.env.stop()
        OT._loaded_from = None; OT._cache.clear()
        self.tmp.cleanup()


class TestRouting(_Base):
    def test_domains_threshold_and_duplicates(self):
        found = [
            {"type": "area rug", "domain": "decoration", "box_px": [0, 60, 200, 100], "confidence": 0.95},
            {"type": "framed picture", "domain": "wall", "box_px": [80, 5, 120, 30], "confidence": 0.9},
            {"type": "chandelier", "domain": "ceiling", "box_px": [90, 0, 110, 10], "confidence": 0.8},
            {"type": "vase", "domain": "decoration", "box_px": None, "confidence": 0.7},
            {"type": "side table", "domain": "furniture", "box_px": [170, 60, 190, 90], "confidence": 0.4},
            # same place as the existing floor lamp: present but hidden → not re-added
            {"type": "floor lamp", "domain": "furniture", "box_px": [149, 12, 172, 82], "confidence": 0.9},
            {"type": "side table", "domain": "furniture", "box_px": None, "confidence": 0.9},
        ]
        plan, skipped = RM.route(found, self.s.d, min_conf=0.6)
        self.assertEqual([i["type"] for i in plan["furniture"]], ["area rug"])  # floor covering → furniture
        self.assertEqual([i["type"] for i in plan["wall"]], ["framed picture"])
        self.assertEqual([i["type"] for i in plan["ceiling"]], ["chandelier"])
        self.assertEqual([i["type"] for i in plan["decoration"]], ["vase"])     # placer may find it itself
        reasons = {(s["type"], s["reason"].split()[0]) for s in skipped}
        self.assertIn(("side table", "confidence"), reasons)
        self.assertIn(("floor lamp", "already"), reasons)
        self.assertIn(("side table", "no"), reasons)

    def test_default_threshold_from_env(self):
        with mock.patch.dict(os.environ, {"SCENEWEAVE_MISSING_MIN_CONF": "0.9"}):
            self.assertEqual(RM.min_confidence(), 0.9)
        os.environ.pop("SCENEWEAVE_MISSING_MIN_CONF", None)
        self.assertEqual(RM.min_confidence(), 0.6)


class TestAppendOnly(_Base):
    def test_append_never_renumbers(self):
        p = self.s.d / "furniture" / "segment_results.json"
        before = self.s.read("furniture/segment_results.json")["segments"]
        added = RM.append_segments(p, [{"index": 1, "type": "area_rug"}, {"type": "vase"}])
        after = self.s.read("furniture/segment_results.json")["segments"]
        self.assertEqual(after[:3], before)                    # untouched, same order
        self.assertEqual(added, [3, 4])                       # taken index 1 → next free
        RM.remove_segments(p, [3])
        self.assertEqual([s["index"] for s in self.s.read("furniture/segment_results.json")["segments"]],
                         [0, 1, 2, 4])

    def test_segment_new_appends_with_next_index_and_exclusive_masks(self):
        idx = RM.segment_new(self.s.d, self.s.d / "photo.png", "furniture",
                             [{"type": "area rug", "box_px": [0, 60, 200, 100], "description": "rug"}],
                             runner=_fake_sam2)
        self.assertEqual(idx, [3])
        seg = self.s.read("furniture/segment_results.json")["segments"][-1]
        self.assertEqual((seg["index"], seg["type"], seg["source"]), (3, "area_rug", "check_missing"))
        self.assertEqual(seg["mask_file"], "segment_03_area_rug_mask.png")
        self.assertIn("crop_file", seg)
        req = _fake_sam2.requests[-1]["items"][0]
        self.assertEqual(len(req["exclude_masks"]), 3)        # every existing mask


class TestOnlySegments(_Base):
    def test_parse_and_keep(self):
        self.assertIsNone(OS.selected("furniture"))
        with OS.scoped({"furniture": [9, 10], "decoration": []}):
            self.assertEqual(OS.selected("furniture"), {9, 10})
            self.assertEqual(OS.selected("decorations"), set())   # restricted to nothing
            self.assertIsNone(OS.selected("wall_mounted"))         # not named → not restricted
            self.assertTrue(OS.keep("furniture", 9))
            self.assertFalse(OS.keep("furniture", 2))
        self.assertIsNone(os.environ.get(OS.ENV))
        with mock.patch.dict(os.environ, {OS.ENV: "4,5"}):
            self.assertEqual(OS.selected("ceiling"), {4, 5})
        self.assertEqual(OS.index_in_name("inpaint_09_area_rug.glb"), 9)
        self.assertEqual(OS.index_in_name("decor_03_vase"), 3)

    def test_furniture_materials_only_new_and_sidecar_merged(self):
        from object_placement.furniture import material_properties as FM
        fd = self.s.d / "furniture"
        (fd / "objects").mkdir(); (fd / "inpainted").mkdir()
        for stem in ("inpaint_00_sofa", "inpaint_03_side_table"):
            (fd / "objects" / f"{stem}.glb").write_bytes(b"glb")
            (fd / "inpainted" / f"{stem}.png").write_bytes(b"png")
        (fd / "material_properties.json").write_text(json.dumps({"inpaint_00_sofa.glb": {"old": 1}}))
        props = {"material_category": "wood", "roughness": .5, "metallic": 0., "ior": 1.45,
                 "transmission": 0., "weight_kg": 3., "elasticity": .1}
        seen = []
        with mock.patch.object(FM, "estimate_material",
                               side_effect=lambda img, t, size_m=None: (seen.append(t), dict(props))[1]), \
                mock.patch.object(FM, "apply_to_glb", return_value=True), \
                OS.scoped({"furniture": [3]}):
            FM.run(self.s.d)
        self.assertEqual(seen, ["side_table"])
        side = json.loads((fd / "material_properties.json").read_text())
        self.assertEqual(side["inpaint_00_sofa.glb"], {"old": 1})
        self.assertIn("inpaint_03_side_table.glb", side)


class TestPlacement(_Base):
    def test_new_piece_pushed_out_of_fixed_ones(self):
        fixed = [dict(self.s.placements[0], position_m=[1.0, 0.0, 1.0])]
        new = [{"index": 3, "type": "side_table", "position_m": [1.5, 0.0, 1.0],
                "rotation_3x3": np.eye(3).tolist(), "size_m": {"width_m": 0.5, "depth_m": 0.5},
                "wall_affinity": "centre"}]
        moves = RM.resolve_against_fixed(new, fixed, 5.0, 5.0)
        self.assertTrue(moves)
        self.assertEqual(fixed[0]["position_m"], [1.0, 0.0, 1.0])      # never moves
        from object_placement import geometry_audit as ga
        self.assertLessEqual(ga._overlap_area(ga.footprint(new[0]), ga.footprint(fixed[0])),
                             ga._OVERLAP_TOL_M2)


class TestRecoverRound(_Base):
    FOUND = [{"type": "area rug", "domain": "furniture", "box_px": [0, 60, 200, 100],
              "confidence": 0.95, "description": "rug"}]

    def _fns(self, calls, fail=None):
        def mk(n):
            def f():
                calls.append((n, os.environ.get(OS.ENV)))
                if n == fail:
                    raise RuntimeError(f"{n} broke")
            return f
        names = ["inpaint_furniture", "furniture_placement_analysis", "furniture_object_generation",
                 "furniture_materials", "place_decorations", "decoration_materials",
                 "ceiling_placement", "lighting", "assemble_scene"]
        return {n: mk(n) for n in names}

    def _place(self, out_dir, only, carpet_only, use_vlm, base):
        # the real stage rewrites the file with only what it placed
        segs = self.s.read("furniture/segment_results.json")["segments"]
        rug = [s for s in segs if s["type"] == "area_rug"][-1]
        self.s.write("furniture/furniture_placements.json",
                     [{"index": rug["index"], "type": "area_rug", "is_carpet": True,
                       "world_corners": [[0, 0, 0]] * 4}])
        self.place_calls.append((only, carpet_only))

    def test_floor_covering_round(self):
        calls, self.place_calls, rebakes = [], [], []
        summ = RM.recover(self.s.d, self.s.d / "photo.png", self.FOUND, self._fns(calls),
                          segment_fn=lambda *a: RM.segment_new(*a, runner=_fake_sam2),
                          place_furniture_fn=self._place,
                          rebake_furniture_fn=lambda o, p, b=None: rebakes.append(p))
        self.assertFalse(summ["rolled_back"], summ)
        self.assertEqual(summ["recovered"], [{"domain": "furniture", "index": 3, "type": "area_rug"}])
        self.assertEqual(self.place_calls, [([], True)])        # rug path, nothing else re-placed
        names = [c[0] for c in calls]
        self.assertNotIn("furniture_placement_analysis", names)   # floor coverings are not ordered
        self.assertNotIn("place_decorations", names)               # a rug carries no decorations
        self.assertEqual(names[-4:], ["decoration_materials", "ceiling_placement",
                                      "lighting", "assemble_scene"])
        self.assertEqual(dict(calls)["inpaint_furniture"], "furniture:3")
        self.assertEqual(dict(calls)["decoration_materials"], "decoration:")
        pl = self.s.read("furniture/furniture_placements.json")
        self.assertEqual([p["index"] for p in pl], [3, 0, 1])       # existing kept, unchanged
        self.assertEqual(pl[1:], self.s.placements)
        self.assertEqual(len(rebakes), 1)
        self.assertIsNone(os.environ.get(OS.ENV))

    def test_failure_restores_the_scene(self):
        before_seg = (self.s.d / "furniture" / "segment_results.json").read_text()
        before_pl = (self.s.d / "furniture" / "furniture_placements.json").read_text()
        calls, self.place_calls = [], []
        summ = RM.recover(self.s.d, self.s.d / "photo.png", self.FOUND,
                          self._fns(calls, fail="lighting"),
                          segment_fn=lambda *a: RM.segment_new(*a, runner=_fake_sam2),
                          place_furniture_fn=self._place,
                          rebake_furniture_fn=lambda o, p, b=None: None)
        self.assertTrue(summ["rolled_back"])
        self.assertEqual(summ["recovered"], [])
        self.assertTrue(any("lighting broke" in f.get("error", "") for f in summ["failed"]))
        self.assertEqual((self.s.d / "furniture" / "segment_results.json").read_text(), before_seg)
        self.assertEqual((self.s.d / "furniture" / "furniture_placements.json").read_text(), before_pl)
        self.assertEqual((self.s.d / "scene_full.glb").read_bytes(), b"old-scene")
        self.assertTrue((self.s.d / "_missing_recovery" / "summary.json").exists())

    def test_nothing_placed_leaves_scene(self):
        before_seg = (self.s.d / "furniture" / "segment_results.json").read_text()
        calls = []
        summ = RM.recover(self.s.d, self.s.d / "photo.png", self.FOUND, self._fns(calls),
                          segment_fn=lambda *a: RM.segment_new(*a, runner=_fake_sam2),
                          place_furniture_fn=lambda *a: None,
                          rebake_furniture_fn=lambda o, p, b=None: None)
        self.assertTrue(summ["rolled_back"])
        self.assertEqual((self.s.d / "furniture" / "segment_results.json").read_text(), before_seg)
        self.assertNotIn("lighting", [c[0] for c in calls])

    def test_segmentation_crash_is_not_fatal(self):
        def boom(*a):
            raise OSError("lang-sam env missing")
        summ = RM.recover(self.s.d, self.s.d / "photo.png", self.FOUND, self._fns([]),
                          segment_fn=boom)
        self.assertTrue(summ["rolled_back"])
        self.assertEqual(summ["recovered"], [])

    def test_decoration_items_merged_into_placements(self):
        calls = []
        found = [{"type": "vase", "domain": "decoration", "box_px": [20, 20, 30, 30],
                  "confidence": 0.9}]
        summ = RM.recover(self.s.d, self.s.d / "photo.png", found, self._fns(calls),
                          decoration_placer_fn=lambda o, specs: [
                              {"type": "vase", "glb_path": "vase/objects/vase_00.glb",
                               "position_m": [1, 0.4, 1], "scale": [.2] * 3,
                               "rotation_3x3": np.eye(3).tolist()}])
        self.assertFalse(summ["rolled_back"], summ)
        dp = self.s.read("decorations/placements/decoration_placements.json")
        self.assertEqual(dp[0], {"seg_index": 0, "phrase": "vase", "glb_path": "x.glb"})
        self.assertTrue(dp[1]["is_missing_item"])
        self.assertEqual(dp[1]["seg_index"], RM.MISSING_SEG_BASE)
        self.assertNotIn("place_decorations", [c[0] for c in calls])
        self.assertIn("assemble_scene", [c[0] for c in calls])


if __name__ == "__main__":
    unittest.main()
