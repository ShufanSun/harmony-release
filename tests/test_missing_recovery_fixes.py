"""check_missing recovery: the existing pieces keep their analysis entries, the
new pieces are ordered by their relations (supports before side relations),
decorations are re-placed only when one is affected, the decoration placer's
scene caches are dropped after a re-bake, and the missing-item placer keeps
the upright turn through its yaw search and meshes a clean image.  Offline."""
from __future__ import annotations

import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from object_placement import only_segments as OS  # noqa: E402
from object_placement.missing_items import recover_missing as RM  # noqa: E402
from object_placement.missing_items import place_missing_items as PMI  # noqa: E402
from test_missing_recovery import _Base, _fake_sam2, _mask  # noqa: E402


def _e(i, t, **rel):
    return {"index": i, "type": t, **{k: rel.get(k) for k in
                                      ("on_top_of", "in_front_of", "behind", "facing_toward")}}


class TestOrderNewEntries(unittest.TestCase):
    def test_cycle_gives_way_on_side_relations_not_supports(self):
        # plant on the table; table in front of the chair; chair facing the table
        entries = [_e(1, "plant", on_top_of=5), _e(4, "armchair", facing_toward=5),
                   _e(5, "coffee_table", in_front_of=4)]
        order = [e["index"] for e in RM.order_new_entries(entries, fixed=[])]
        self.assertLess(order.index(5), order.index(1))     # support first
        self.assertEqual(sorted(order), [1, 4, 5])

    def test_relations_to_fixed_pieces_are_met(self):
        entries = [_e(8, "lounge_chair", facing_toward=5), _e(7, "sofa")]
        order = [e["index"] for e in RM.order_new_entries(entries, fixed=[5])]
        self.assertEqual(order, [8, 7])                     # given order kept

    def test_dangling_reference_does_not_block(self):
        order = RM.order_new_entries([_e(3, "lamp", behind=42)], fixed=[])
        self.assertEqual([e["index"] for e in order], [3])


class TestKeepExistingAnalysis(_Base):
    def test_existing_entries_kept_new_ones_taken(self):
        before = {"scene_summary": "old", "placement_order": [
            _e(0, "sofa"), _e(1, "coffee_table"), _e(2, "floor_lamp")]}
        fresh = {"scene_summary": "new", "placement_order": [
            _e(9, "plant", on_top_of=10), _e(1, "coffee_table", on_top_of=0),
            _e(10, "side_table"), _e(0, "sofa", facing_toward=9)]}
        self.s.write("furniture/placement_analysis.json", fresh)
        self.assertTrue(RM.keep_existing_analysis(self.s.d, before, [9, 10]))
        got = self.s.read("furniture/placement_analysis.json")
        self.assertEqual(got["placement_order"][:3], before["placement_order"])
        self.assertEqual([e["index"] for e in got["placement_order"][3:]], [10, 9])
        self.assertEqual(got["scene_summary"], "old")

    def test_no_previous_analysis_leaves_the_file(self):
        fresh = {"placement_order": [_e(0, "sofa")]}
        self.s.write("furniture/placement_analysis.json", fresh)
        self.assertFalse(RM.keep_existing_analysis(self.s.d, None, [0]))
        self.assertEqual(self.s.read("furniture/placement_analysis.json"), fresh)


class TestDecorationSupports(_Base):
    def _new_host(self, idx, box, typ="side_table"):
        segs = self.s.read("furniture/segment_results.json")
        mf = f"segment_{idx:02d}_{typ}_mask.png"
        _mask(self.s.d / "furniture" / "segmented" / mf, box)
        segs["segments"].append({"index": idx, "type": typ, "box_px": box, "mask_file": mf})
        self.s.write("furniture/segment_results.json", segs)

    def test_decoration_hosted_elsewhere_moves_to_the_piece_it_stands_on(self):
        # the vase was given the coffee table (#1, mask x 80-120, y 60-90) but
        # its base (x 30, y 40) is on the new side table
        self.s.write("decorations/segment_results.json", {"segments": [
            {"seg_index": 0, "furniture_index": 1, "phrase": "vase", "box_px": [25, 20, 35, 40]},
            {"seg_index": 1, "furniture_index": 1, "phrase": "bowl", "box_px": [95, 50, 105, 62]}]})
        self._new_host(3, [15, 38, 50, 60])
        moved = RM.reassign_decoration_supports(self.s.d, [3])
        self.assertEqual(moved, [0])
        segs = {d["seg_index"]: d for d in self.s.read("decorations/segment_results.json")["segments"]}
        self.assertEqual(segs[0]["furniture_index"], 3)
        self.assertEqual(segs[1]["furniture_index"], 1)     # on its own support: kept

    def test_unsupported_decoration_gets_the_new_piece(self):
        self.s.write("decorations/segment_results.json", {"segments": [
            {"seg_index": 0, "furniture_index": None, "phrase": "vase", "box_px": [25, 20, 35, 40]}]})
        self._new_host(3, [15, 38, 50, 60])
        self.assertEqual(RM.reassign_decoration_supports(self.s.d, [3]), [0])

    def test_decorations_on(self):
        self.assertEqual(RM.decorations_on(self.s.d, [1]), [0])
        self.assertEqual(RM.decorations_on(self.s.d, [2]), [])


class TestRoundDecorations(_Base):
    FOUND = [{"type": "side table", "domain": "furniture", "box_px": [130, 40, 145, 80],
              "confidence": 0.95, "description": "small side table"}]

    def _fns(self, calls):
        def mk(n):
            return lambda: calls.append(n)
        fns = {n: mk(n) for n in ["inpaint_furniture", "furniture_object_generation",
                                  "furniture_materials", "place_decorations",
                                  "decoration_materials", "ceiling_placement",
                                  "lighting", "assemble_scene"]}

        def analysis():
            calls.append("furniture_placement_analysis")
            # a fresh whole-scene answer that contradicts the existing pieces
            self.s.write("furniture/placement_analysis.json", {"placement_order": [
                _e(0, "sofa", on_top_of=1), _e(1, "coffee_table", in_front_of=0),
                _e(3, "side_table", in_front_of=0)]})
        fns["furniture_placement_analysis"] = analysis
        return fns

    def _place(self, out_dir, only, carpet_only, use_vlm, base):
        self.s.write("furniture/furniture_placements.json", [
            {"index": i, "type": "side_table", "position_m": [4.0, 0.0, 4.0],
             "rotation_3x3": np.eye(3).tolist(), "size_m": {"width_m": 0.4, "depth_m": 0.4},
             "wall_affinity": "centre"} for i in only])

    def test_new_piece_with_nothing_on_it_keeps_decorations_and_old_analysis(self):
        old = {"placement_order": [_e(0, "sofa"), _e(1, "coffee_table")]}
        self.s.write("furniture/placement_analysis.json", old)
        mod = types.ModuleType("object_placement.decorations.place_decorations")
        mod._FURN_ZBUF_CACHE = {"scene": "stale z-buffer"}
        mod._SUPPORT_CACHE = {("scene", 1): {"mesh": "stale"}}
        mod.KEEP = {"not": "a cache"}
        calls = []
        with mock.patch.dict(sys.modules, {mod.__name__: mod}):
            summ = RM.recover(self.s.d, self.s.d / "photo.png", self.FOUND, self._fns(calls),
                              segment_fn=lambda *a: RM.segment_new(*a, runner=_fake_sam2),
                              place_furniture_fn=self._place,
                              rebake_furniture_fn=lambda o, p, b=None: None)
        self.assertFalse(summ["rolled_back"], summ)
        self.assertEqual([r["index"] for r in summ["recovered"]], [3])
        self.assertNotIn("place_decorations", calls)
        got = self.s.read("furniture/placement_analysis.json")["placement_order"]
        self.assertEqual(got[:2], old["placement_order"])
        self.assertEqual([e["index"] for e in got], [0, 1, 3])
        self.assertEqual(mod._FURN_ZBUF_CACHE, {})
        self.assertEqual(mod._SUPPORT_CACHE, {})
        self.assertEqual(mod.KEEP, {"not": "a cache"})
        self.assertIsNone(os.environ.get(OS.ENV))


class TestMissingItemPose(unittest.TestCase):
    def test_upright_axis_follows_the_photo_box(self):
        # a wide mesh (projector-like) in a wide box stays on its own up axis
        self.assertEqual(PMI._upright_axis((1.96, 0.9, 1.2), [0, 0, 46, 30]), 1)
        # a mesh lying on its side (long axis Z) in a tall box is stood up
        self.assertEqual(PMI._upright_axis((0.9, 0.9, 1.96), [0, 0, 30, 60]), 2)
        self.assertEqual(PMI._upright_axis((1.96, 0.9, 0.9), [0, 0, 30, 60]), 0)
        self.assertEqual(PMI._upright_axis((0.9, 1.96, 0.9), [0, 0, 60, 30]), 1)
        self.assertEqual(PMI._upright_axis((0.9, 0.9, 1.96), None), 1)

    def test_turns_put_the_axis_up(self):
        for k, R in PMI._TO_Y.items():
            v = np.zeros(3); v[k] = 1.0
            np.testing.assert_allclose(np.asarray(R) @ v, [0, 1, 0], atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0)

    def test_yaw_keeps_the_upright_turn(self):
        up = PMI._TO_Y[2]
        for yaw in (0.0, 30.0, -60.0):
            R = np.asarray(PMI._yawed(yaw, up))
            np.testing.assert_allclose(R @ [0, 0, 1], [0, 1, 0], atol=1e-12)   # still standing
        np.testing.assert_allclose(PMI._yawed(0.0, np.eye(3).tolist()), np.eye(3), atol=1e-12)


class TestMissingItemInpaint(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        a = np.full((40, 40, 3), 185, np.uint8); a[10:30, 10:30] = (200, 40, 40)
        Image.fromarray(a).save(self.d / "crop.png")

    def tearDown(self):
        self.tmp.cleanup()

    def test_edit_that_passes_is_used(self):
        seen = []

        def edit(img, phrase, desc, text_only, cfg_scale=5.0):
            seen.append((phrase, desc, text_only))
            return Image.new("RGB", (64, 64), "red")
        out = PMI._inpaint_optional(
            self.d / "crop.png", self.d / "mask.png", self.d / "ip" / "cup.png",
            phrase="cup", description="Small ceramic cup on the right side of the coffee table, "
                                      "in front of the boxes", scene_labels=["coffee_table"],
            edit_fn=edit, check_fn=lambda *a, **k: {"ok": True, "score": 5})
        self.assertEqual(out, self.d / "ip" / "cup.png")
        self.assertTrue(out.exists())
        self.assertFalse(seen[0][2])                         # image-led, not text-only
        self.assertNotIn("coffee", seen[0][1])               # placement words dropped
        self.assertIn("cup", seen[0][1])
        # an existing clean image is reused, not edited again
        self.assertEqual(PMI._inpaint_optional(self.d / "crop.png", None, out,
                                               edit_fn=lambda *a, **k: 1 / 0), out)

    def test_rejected_edits_fall_back_to_the_cut_out(self):
        out = PMI._inpaint_optional(
            self.d / "crop.png", None, self.d / "cup.png", phrase="cup",
            edit_fn=lambda *a, **k: Image.new("RGB", (8, 8)),
            check_fn=lambda *a, **k: {"ok": False, "score": 1})
        self.assertIsNone(out)
        self.assertFalse((self.d / "cup.png").exists())


if __name__ == "__main__":
    unittest.main()
