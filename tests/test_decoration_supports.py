"""Decoration support rules: drawable photo boxes, which pieces can hold an
item, the height of a support's top, the nudge staying on that top, and a
Hunyuan mesh write that survives its folder going missing.  No GPU, VLM or
real scene: meshes are small trimesh boxes and the traits come from a file."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import object_placement.object_traits as OT  # noqa: E402
import object_placement.decorations.place_decorations as PD  # noqa: E402
import object_placement.furniture.object_generation as OG  # noqa: E402
import object_placement.decorations.generate_decoration_3d as GD  # noqa: E402

TRAITS = {
    "cabinet": {"storage_box": True, "holds_items": True, "floor_furniture": True},
    "tap": {"floor_furniture": True},
    "plinth": {"floor_furniture": True},
    "stool": {"seating": True, "backless_seat": True, "holds_items": True},
    "armchair": {"seating": True, "has_arms": True},
    "bookcase": {"open_shelving": True, "holds_items": True},
    "floor lamp": {"light_source": True},
}


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    m = trimesh.creation.box(extents=hi - lo)
    m.apply_translation((lo + hi) / 2.0)
    return m


def _lidless_cabinet():
    """1.0 × 0.4 m body, 0.65 m tall: sides and front rise to the top, an inner
    shelf at 0.2 m, no back and no lid (what a reconstruction often gives)."""
    parts = [_box([-0.5, 0, -0.2], [-0.48, 0.65, 0.2]),      # left side
             _box([0.48, 0, -0.2], [0.5, 0.65, 0.2]),         # right side
             _box([-0.5, 0, 0.18], [0.5, 0.65, 0.2]),         # front
             _box([-0.48, 0.18, -0.2], [0.48, 0.2, 0.18])]    # inner shelf
    return trimesh.util.concatenate(parts)


def _furn(index, ftype, w, d, h, pos=(0.0, 0.0, 0.0), front=(0.0, 0.0, 1.0)):
    return {"index": index, "type": ftype, "position_m": list(pos),
            "size_m": {"width_m": w, "depth_m": d, "height_m": h}, "eff_h": h,
            "rotation_3x3": np.eye(3).tolist(), "_local_front": list(front)}


class _SceneCase(unittest.TestCase):
    """Puts the given meshes in the place_decorations caches for a temp run dir."""

    meshes: list = []

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        tf = self.out / "traits.json"
        tf.write_text(json.dumps(TRAITS))
        self.env = mock.patch.dict(os.environ, {"SCENEWEAVE_TRAITS_FILE": str(tf)})
        self.env.start()
        OT._loaded_from = None; OT._cache.clear(); OT._failed.clear()
        PD._SUPPORT_CACHE.clear()
        PD._SCENE_PARTS_CACHE[str(self.out)] = list(self.meshes)
        PD._FURN_SCENE_MESH_CACHE[str(self.out)] = (
            trimesh.util.concatenate(self.meshes) if self.meshes else None)

    def tearDown(self):
        PD._SCENE_PARTS_CACHE.pop(str(self.out), None)
        PD._FURN_SCENE_MESH_CACHE.pop(str(self.out), None)
        PD._SUPPORT_CACHE.clear()
        self.env.stop()
        OT._loaded_from = None; OT._cache.clear()
        self.tmp.cleanup()


class TestDrawableBox(unittest.TestCase):
    def test_box_scaled_off_the_image_is_clamped_not_inverted(self):
        # a right-hand box scaled by the furniture render's factor on the photo
        x1, y1, x2, y2 = PD._clamp_box_px([731, 579, 827, 645], 1024, 1024, 1.465)
        self.assertLessEqual(x1, x2); self.assertLessEqual(y1, y2)
        self.assertTrue(0 <= x1 <= 1023 and 0 <= x2 <= 1023)

    def test_corners_given_in_the_wrong_order_are_sorted(self):
        self.assertEqual(PD._clamp_box_px([50, 60, 10, 20], 100, 100), (10, 20, 50, 60))

    def test_highlight_and_overlay_accept_such_boxes(self):
        img = Image.new("RGB", (1024, 768))
        out = PD._highlight_bbox(img, [731, 579, 827, 645], scale=1.465)
        self.assertEqual(out.size, img.size)
        out = PD._overlay_mask_on_ref(img, None, box_px=[900, 700, 2000, 900], orig_ref_w=1024)
        self.assertEqual(out.size, img.size)


class TestPlausibleSupport(_SceneCase):
    meshes = [_box([2.0, 0, 0.0], [2.05, 0.45, 0.05]),         # a tap: a thin post
              _box([4.0, 0, 0.0], [4.6, 0.5, 0.6])]            # a plinth with a flat top

    def test_trait_says_it_holds_items(self):
        self.assertTrue(PD._plausible_support(_furn(1, "cabinet", 1.0, 0.4, 0.65), self.out))

    def test_thin_post_is_not_a_surface(self):
        tap = _furn(5, "tap", 0.05, 0.05, 0.45, pos=(2.025, 0, 0.025))
        self.assertFalse(PD._plausible_support(tap, self.out))

    def test_flat_top_counts_when_no_trait_vouches(self):
        plinth = _furn(6, "plinth", 0.6, 0.6, 0.5, pos=(4.3, 0, 0.3))
        self.assertTrue(PD._plausible_support(plinth, self.out))

    def test_no_mesh_keeps_the_old_permissive_answer(self):
        self.assertTrue(PD._plausible_support(_furn(7, "tap", 0.1, 0.1, 0.4, pos=(9, 0, 9)), self.out))

    def test_seats(self):
        self.assertTrue(PD._seat_offers_top("stool"))
        self.assertFalse(PD._seat_offers_top("armchair"))
        self.assertTrue(PD._plausible_support(_furn(2, "stool", 0.3, 0.3, 0.45), None))
        self.assertFalse(PD._plausible_support(_furn(3, "armchair", 0.8, 0.8, 0.9), None))
        self.assertFalse(PD._plausible_support(_furn(4, "floor lamp", 0.3, 0.3, 1.5), None))


class TestLidlessTop(_SceneCase):
    meshes = [_lidless_cabinet()]

    def setUp(self):
        super().setUp()
        self.cab = _furn(1, "cabinet", 1.0, 0.4, 0.65)

    def test_old_scene_raycast_lands_on_the_inner_shelf(self):
        self.assertAlmostEqual(PD._actual_surface_height(self.out, 0.1, 0.0, 0.65), 0.2, places=2)

    def test_item_stands_on_the_top_not_inside(self):
        y = PD._actual_surface_height(self.out, 0.1, 0.0, 0.65, furn=self.cab)
        self.assertAlmostEqual(y, 0.65, delta=0.02)

    def test_open_shelving_keeps_its_lower_shelf(self):
        shelf = dict(self.cab, type="bookcase")
        y = PD._actual_surface_height(self.out, 0.1, 0.0, 0.65, furn=shelf)
        self.assertAlmostEqual(y, 0.2, places=2)

    def test_penetration(self):
        self.assertTrue(PD._penetrates_support(self.out, self.cab, [0.1, 0.2, 0.0], 0.05, 0.05, 0.2))
        self.assertFalse(PD._penetrates_support(self.out, self.cab, [0.1, 0.65, 0.0], 0.05, 0.05, 0.2))


class TestOpenFrontLowerSurface(_SceneCase):
    """A desk top under a raised back hutch: the lower hit IS the place to stand."""
    meshes = [trimesh.util.concatenate([
        _box([-0.6, 0.72, -0.3], [0.6, 0.75, 0.3]),               # desk top
        _box([-0.6, 0.0, -0.3], [-0.56, 0.72, 0.3]),              # legs / side panels
        _box([0.56, 0.0, -0.3], [0.6, 0.72, 0.3]),
        _box([-0.6, 0.75, -0.3], [0.6, 1.2, -0.2]),               # hutch at the back
        _box([-0.6, 0.75, -0.3], [-0.56, 1.2, 0.3]),              # hutch sides
        _box([0.56, 0.75, -0.3], [0.6, 1.2, 0.3])])]

    def test_desk_surface_is_kept(self):
        desk = _furn(1, "cabinet", 1.2, 0.6, 1.2)
        y = PD._actual_surface_height(self.out, 0.0, 0.1, 1.2, furn=desk)
        self.assertAlmostEqual(y, 0.75, delta=0.01)


class TestNudgeStaysOnTop(_SceneCase):
    meshes = [_lidless_cabinet()]

    def _run_nudge(self, start_y):
        cab = _furn(1, "cabinet", 1.0, 0.4, 0.65)
        entry = {"seg_index": 3, "phrase": "figurine", "furniture_index": 1,
                 "placement_type": "on_surface", "position_m": [0.1, start_y, 0.0],
                 "size_m": {"width_m": 0.1, "height_m": 0.2, "depth_m": 0.08},
                 "rotation_3x3": np.eye(3).tolist()}
        answers = iter([{"correct": False, "depth": "away", "side": "none", "amount": "small"},
                        {"correct": True}])

        def render(out_dir, placements, dst, inpaint_dir=None):
            Image.new("RGB", (200, 200)).save(dst)

        def proj_fn(camera, W, H):
            return (lambda p: (100.0 + 100 * float(p[0]), 100.0 - 100 * float(p[1]))), \
                np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])

        with mock.patch.object(PD, "_do_render", render), \
                mock.patch.object(PD, "_cam_project_fn", proj_fn), \
                mock.patch.object(PD, "_vlm_call_json", lambda *a, **k: next(answers)):
            PD._deco_nudge_loop(self.out, [entry], self.out, None, {}, Image.new("RGB", (200, 200)),
                                {1: cab}, {1: [40, 80, 160, 140]}, {3: [90, 60, 110, 80]})
        return entry

    def test_moved_item_keeps_its_base_on_the_top(self):
        e = self._run_nudge(0.65)
        self.assertLess(e["position_m"][2], 0.0)                 # moved away from the viewer
        self.assertAlmostEqual(e["position_m"][1], 0.65, delta=0.02)

    def test_item_left_inside_is_lifted_onto_the_top(self):
        e = self._run_nudge(0.2)
        self.assertAlmostEqual(e["position_m"][1], 0.65, delta=0.02)


class TestCorrectionGuard(unittest.TestCase):
    def test_rect_distance(self):
        self.assertEqual(PD._point_rect_d2(5, 5, (0, 0, 10, 10)), 0.0)
        self.assertEqual(PD._point_rect_d2(13, 14, (0, 0, 10, 10)), 25.0)
        self.assertEqual(PD._point_rect_d2(1, 1, None), float("inf"))

    def test_projected_rect_skips_points_behind_the_camera(self):
        proj = lambda p: (float(p[0]), float(p[1]), float(p[2]))  # noqa: E731
        self.assertEqual(PD._projected_rect([[1, 2, 1], [3, 4, 1], [99, 99, -1]], proj), (1, 2, 3, 4))
        self.assertIsNone(PD._projected_rect([[1, 2, -1]], proj))

    def test_item_inside_the_new_outline_is_not_far_fetched(self):
        # far from the tall unit's top centre but inside its outline
        self.assertFalse(PD._correction_is_far_fetched(0.0, 0.0, 1500))
        self.assertFalse(PD._correction_is_far_fetched(100.0, 0.0, 1500))   # within slack

    def test_item_well_outside_the_new_outline_is(self):
        self.assertTrue(PD._correction_is_far_fetched(200.0 ** 2, 0.0, 1500))
        self.assertFalse(PD._correction_is_far_fetched(200.0 ** 2, 150.0 ** 2, 1500))

    def test_box_corners(self):
        c = PD._furn_box_corners(_furn(1, "cabinet", 1.0, 0.4, 0.65, pos=(1, 0, 2)))
        self.assertEqual(c.shape, (8, 3))
        np.testing.assert_allclose(c.min(axis=0), [0.5, 0.0, 1.8])
        np.testing.assert_allclose(c.max(axis=0), [1.5, 0.65, 2.2])


class TestMeshWrite(unittest.TestCase):
    def test_write_survives_a_vanished_folder(self):
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "objects" / "decor_00_x.glb"
            real = Path.write_bytes
            calls = {"n": 0}

            def flaky(self, data):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise FileNotFoundError(2, "No such file or directory", str(self))
                return real(self, data)

            with mock.patch.object(Path, "write_bytes", flaky):
                OG._write_mesh_bytes(glb, b"mesh")
            self.assertEqual(glb.read_bytes(), b"mesh")
            self.assertFalse(glb.with_name(glb.name + ".part").exists())

    def test_generate_writes_the_received_mesh(self):
        resp = mock.Mock(status_code=200, content=b"glbdata")
        resp.raise_for_status = lambda: None
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "a.png"; Image.new("RGB", (4, 4)).save(img)
            glb = Path(td) / "objects" / "a.glb"
            with mock.patch.object(OG.requests, "post", return_value=resp), \
                    mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SCENEWEAVE_PROXY_MESH", None)
                os.environ.pop("SCENEWEAVE_HUNYUAN_ONLY", None)
                self.assertTrue(OG._generate_hunyuan(img, glb))
            self.assertEqual(glb.read_bytes(), b"glbdata")

    def test_decoration_generation_retries_a_one_off_failure(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td); dd = out / "decorations"; (dd / "inpainted").mkdir(parents=True)
            Image.new("RGB", (4, 4)).save(dd / "inpainted" / "inpaint_00_books.png")
            (dd / "segment_results.json").write_text(json.dumps({"segments": [
                {"seg_index": 0, "phrase": "books", "inpaint_file": "inpaint_00_books.png"}]}))
            calls = []

            def gen(src, glb, texture=True):
                calls.append(glb.name)
                if len(calls) == 1:
                    return False
                glb.parent.mkdir(parents=True, exist_ok=True); glb.write_bytes(b"m")
                return True

            with mock.patch.object(GD, "_generate_hunyuan", gen), \
                    mock.patch.object(GD, "_hunyuan_available", lambda: True):
                GD.run(out)
            self.assertEqual(len(calls), 2)
            seg = json.loads((dd / "segment_results.json").read_text())["segments"][0]
            self.assertEqual(seg.get("glb_file"), "decorations/objects/decor_00_books.glb")


if __name__ == "__main__":
    unittest.main()
