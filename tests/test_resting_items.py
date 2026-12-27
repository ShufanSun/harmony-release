"""Items resting on furniture: either part of it or cut out of its edit (offline).

stays_with_support() decides; the furniture edit greys the other items out of
the piece's reference (they are placed again as decorations)."""
from __future__ import annotations

import base64
import io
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
import object_placement.furniture.inpaint_furniture as IF  # noqa: E402

_NO = {k: False for k in OT.TRAITS}
_TRAITS = {
    "throw_pillow": {**_NO, "soft_textile": True},
    "sofa": {**_NO, "seating": True, "multi_seat": True},
    "bed": {**_NO, "bed": True},
    "tub": {**_NO},
    "tray": {**_NO, "small_decor": True},
    "bottle": {**_NO, "small_decor": True},
}


class _TraitsFile:
    """Point object_traits at a fixed answer file for the test's duration."""

    def __enter__(self):
        self.d = tempfile.TemporaryDirectory()
        p = Path(self.d.name) / "traits.json"
        p.write_text(json.dumps(_TRAITS))
        OT._loaded_from = None; OT._cache.clear(); OT._failed.clear()
        self.patch = mock.patch.dict(os.environ, {"SCENEWEAVE_TRAITS_FILE": str(p)})
        self.patch.start()
        return self

    def __exit__(self, *a):
        self.patch.stop()
        OT._loaded_from = None; OT._cache.clear()
        self.d.cleanup()


def _rgba_mask(shape, region, rgb=(20, 20, 20)) -> Image.Image:
    """An RGBA cut-out mask as sam2_scene writes it (alpha = mask, rgb = pixels)."""
    a = np.zeros((*shape, 4), np.uint8)
    a[region] = (*rgb, 255)
    return Image.fromarray(a, "RGBA")


def _b64(img) -> str:
    buf = io.BytesIO(); img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


class TestStaysWithSupport(unittest.TestCase):
    def test_rule(self):
        with _TraitsFile():
            self.assertTrue(OT.stays_with_support("throw pillow", "sofa"))
            self.assertTrue(OT.stays_with_support("throw pillow", "bed"))
            self.assertFalse(OT.stays_with_support("throw pillow", "tub"))   # not a seat
            self.assertFalse(OT.stays_with_support("tray", "tub"))
            self.assertFalse(OT.stays_with_support("bottle", "sofa"))        # not a textile
            self.assertFalse(OT.stays_with_support("tray", None))


class TestRestingDecorations(unittest.TestCase):
    def setUp(self):
        self.t = _TraitsFile().__enter__()
        self.d = tempfile.TemporaryDirectory()
        self.root = Path(self.d.name)
        (self.root / "decorations" / "segmented").mkdir(parents=True)
        shape = (40, 40)
        _rgba_mask(shape, np.s_[5:10, 5:30]).save(self.root / "decorations/segmented/tray_mask.png")
        _rgba_mask(shape, np.s_[2:5, 10:13]).save(self.root / "decorations/segmented/bottle_mask.png")
        segs = [
            {"furniture_index": 1, "furniture_type": "tub", "phrase": "tray", "mask_file": "tray_mask.png"},
            {"furniture_index": 1, "furniture_type": "tub", "phrase": "bottle", "mask_file": "bottle_mask.png"},
            {"furniture_index": 1, "furniture_type": "tub", "phrase": "bottle", "mask_file": "missing.png"},
            {"furniture_index": 2, "furniture_type": "sofa", "phrase": "throw pillow", "mask_file": "x.png"},
            {"furniture_index": 2, "furniture_type": "sofa", "phrase": "bottle", "mask_file": None},
            {"furniture_index": 1, "furniture_type": "bed", "phrase": "tray", "mask_file": "tray_mask.png"},
        ]
        (self.root / "decorations" / "segment_results.json").write_text(json.dumps({"segments": segs}))

    def tearDown(self):
        self.t.__exit__(); self.d.cleanup()

    def test_lists_only_separate_items_of_this_piece(self):
        tub = IF.resting_decorations(self.root, {"index": 1, "type": "tub"})
        self.assertEqual([r["name"] for r in tub], ["tray", "bottle", "bottle"])
        self.assertIsNone(tub[2]["mask_path"])            # missing file: name only
        sofa = IF.resting_decorations(self.root, {"index": 2, "type": "sofa"})
        self.assertEqual([r["name"] for r in sofa], ["bottle"])   # the pillow stays

    def test_no_decorations_file(self):
        self.assertEqual(IF.resting_decorations(self.root / "nope", {"index": 1, "type": "tub"}), [])

    def test_union_mask_reads_alpha(self):
        m = IF.resting_mask(IF.resting_decorations(self.root, {"index": 1, "type": "tub"}))
        # Dark RGB pixels: a grey-level read would have lost them all.
        self.assertEqual(int(m.sum()), 5 * 25 + 3 * 3)


class TestReferenceMasking(unittest.TestCase):
    """The furniture's dilated band must not paste the items back in."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.seg_dir = Path(self.d.name)
        H = W = 100
        img = np.zeros((H, W, 3), np.uint8); img[:] = (200, 50, 50)    # "photo"
        own = np.zeros((H, W), bool); own[30:90, 20:80] = True
        item = np.zeros((H, W), bool); item[30:45, 30:70] = True      # sits on its top
        own &= ~item                                                  # exclusive masks
        _rgba_mask((H, W), own, rgb=(10, 10, 10)).save(self.seg_dir / "m.png")
        self.own, self.item = own, item
        self.box = [10, 20, 90, 95]
        x1, y1, x2, y2 = self.box
        self.crop = Image.fromarray(img[y1:y2, x1:x2])
        self.seg = {"mask_file": "m.png", "box_px": self.box}

    def tearDown(self):
        self.d.cleanup()

    def _grey(self, ref):
        return np.all(np.array(ref) == 185, axis=2)

    def test_items_greyed_out_own_pixels_kept(self):
        x1, y1, x2, y2 = self.box
        it, own = self.item[y1:y2, x1:x2], self.own[y1:y2, x1:x2]
        before = IF._build_hybrid_ref(self.seg, self.seg_dir, self.crop, None)
        self.assertFalse(self._grey(before)[it].any())    # old: band re-adds the item
        after = IF._build_hybrid_ref(self.seg, self.seg_dir, self.crop, None,
                                     exclude_mask=self.item)
        self.assertTrue(self._grey(after)[it].all())
        self.assertFalse(self._grey(after)[own].any())

    def test_wrong_shape_exclusion_ignored(self):
        ref = IF._build_hybrid_ref(self.seg, self.seg_dir, self.crop, None,
                                   exclude_mask=np.ones((5, 5), bool))
        self.assertIsNotNone(ref)

    def test_crop_fallback_also_masked(self):
        seg = {"box_px": self.box}                         # no mask file
        ref = IF._build_hybrid_ref(seg, self.seg_dir, self.crop, None, exclude_mask=self.item)
        x1, y1, x2, y2 = self.box
        self.assertTrue(self._grey(ref)[self.item[y1:y2, x1:x2]].all())


class TestCallEditQcSkip(unittest.TestCase):
    def setUp(self):
        self.t = _TraitsFile().__enter__()          # no VLM call for "tub"'s traits

    def tearDown(self):
        self.t.__exit__()

    def test_clear_reference_qc_still_skipped(self):
        edited = Image.new("RGB", (64, 64), "red")
        canvas = Image.new("RGB", (64, 64), (30, 120, 200))
        with mock.patch.object(IF, "_edit_image", return_value={"images": [_b64(edited)]}), \
             mock.patch.object(IF, "_vlm_describe_canvas", return_value="a tub"), \
             mock.patch.object(IF, "_skip_qc_if_good", return_value=True), \
             mock.patch.object(IF, "_strip_pillow_type", return_value=False), \
             mock.patch.object(IF, "_vlm_quality_check") as qc, \
             mock.patch.dict(os.environ, {"SCENEWEAVE_INPAINT_SHORT": "1"}):
            IF._call_edit(canvas, "tub", "tub", crop=canvas, masked_canvas=canvas)
        qc.assert_not_called()


if __name__ == "__main__":
    unittest.main()
