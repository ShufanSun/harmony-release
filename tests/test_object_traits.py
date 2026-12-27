"""object_traits: VLM-decided object properties, cached per run (no server needed)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REF = ROOT / "object_placement" / "data" / "object_traits_reference.json"

import object_placement.object_traits as OT  # noqa: E402


class _Resp:
    def __init__(self, content):
        self._c = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self._c}}]}


def _fresh(env):
    """Point the module at a new cache location."""
    OT._loaded_from = None
    OT._cache.clear()
    OT._warned = False
    OT._failed.clear()
    return mock.patch.dict(os.environ, env, clear=False)


class TestReferenceAnswers(unittest.TestCase):
    def setUp(self):
        self.p = _fresh({"SCENEWEAVE_TRAITS_FILE": str(REF)})
        self.p.start()

    def tearDown(self):
        self.p.stop()
        OT._loaded_from = None

    def test_label_normalisation(self):
        self.assertTrue(OT.trait("Coffee Table", "low_table"))
        self.assertTrue(OT.trait("coffee-table", "low_table"))

    def test_traits_follow_the_kind_of_object(self):
        self.assertTrue(OT.trait("loveseat", "multi_seat"))
        self.assertFalse(OT.trait("armchair", "multi_seat"))
        self.assertTrue(OT.trait("armchair", "seating"))
        self.assertTrue(OT.trait("rug", "floor_covering"))
        self.assertTrue(OT.trait("window", "wall_opening"))
        self.assertTrue(OT.trait("painting", "framed_art"))
        self.assertTrue(OT.trait("monitor", "screen"))
        self.assertEqual(OT.typical_size_m("sofa"), (2.2, 0.95, 0.85))

    def test_unknown_trait_name_is_an_error(self):
        with self.assertRaises(KeyError):
            OT.trait("sofa", "sofaness")

    def test_fixed_file_never_asks_the_vlm(self):
        with mock.patch("object_placement.vlm_backend.vlm_post") as post:
            self.assertFalse(OT.trait("zebra rocking horse", "seating"))
            post.assert_not_called()


class TestVlmAndCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ.pop("SCENEWEAVE_TRAITS_FILE", None)
        self.p = _fresh({"SCENEWEAVE_OUTPUT_DIR": self.tmp.name})
        self.p.start()

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()
        OT._loaded_from = None

    def test_new_label_is_asked_once_and_cached_on_disk(self):
        answer = {"banquette seat": {**{k: False for k in OT.TRAITS}, "seating": True,
                                     "multi_seat": True, "typical_size_m": [1.8, 0.6, 0.9]}}
        with mock.patch("object_placement.vlm_backend.vlm_post",
                        return_value=_Resp(json.dumps(answer))) as post:
            self.assertTrue(OT.trait("banquette seat", "multi_seat"))
            self.assertTrue(OT.trait("Banquette_Seat", "seating"))
            self.assertEqual(post.call_count, 1)
        saved = json.loads((Path(self.tmp.name) / "object_traits.json").read_text())
        self.assertIn("banquette_seat", saved)
        # a new process (cache cleared) reads the file instead of asking again
        OT._loaded_from = None
        OT._cache.clear()
        with mock.patch("object_placement.vlm_backend.vlm_post") as post:
            self.assertTrue(OT.trait("banquette seat", "multi_seat"))
            post.assert_not_called()

    def test_no_vlm_uses_reference_answers_and_caches_nothing(self):
        with mock.patch("object_placement.vlm_backend.vlm_post", side_effect=ConnectionError("down")):
            self.assertTrue(OT.trait("sofa", "seating"))             # in the reference answers
            self.assertTrue(OT.trait("window", "wall_opening"))
            self.assertFalse(OT.trait("zebra rocking horse", "seating"))   # unknown label
            self.assertIsNone(OT.typical_size_m("zebra rocking horse"))
        with mock.patch("object_placement.vlm_backend.vlm_post") as post:
            OT.trait("zebra rocking horse", "seating")     # failed once: not asked again
            post.assert_not_called()
        self.assertFalse((Path(self.tmp.name) / "object_traits.json").exists())

    def test_label_from_filename(self):
        self.assertEqual(OT.label_from_filename("inpaint_03_dining_chair.glb"), "dining_chair")
        self.assertEqual(OT.label_from_filename("segment_12_rug_crop.png"), "rug")


if __name__ == "__main__":
    unittest.main()
