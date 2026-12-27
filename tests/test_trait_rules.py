"""Object-type decisions made from VLM traits instead of fixed word lists
(no VLM server needed: traits come from a fixed answer file or a mock)."""
from __future__ import annotations

import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REF = ROOT / "object_placement" / "data" / "object_traits_reference.json"

import object_placement.object_traits as OT  # noqa: E402

_F = dict.fromkeys(OT.TRAITS, False)


class _Resp:
    def __init__(self, content):
        self._c = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self._c}}]}


def _reset():
    OT._loaded_from = None
    OT._cache.clear()
    OT._failed.clear()
    OT._warned = False


def _fixed(answers: dict):
    """Point object_traits at a fixed answer file holding `answers`."""
    tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(answers, tmp); tmp.close()
    _reset()
    p = mock.patch.dict(os.environ, {"SCENEWEAVE_TRAITS_FILE": tmp.name})
    p.start()
    return p, tmp.name


class TestStaleCache(unittest.TestCase):
    """A run cache written before a trait existed must keep working."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ.pop("SCENEWEAVE_TRAITS_FILE", None)
        _reset()
        self.p = mock.patch.dict(os.environ, {"SCENEWEAVE_OUTPUT_DIR": self.tmp.name})
        self.p.start()
        old = {k: v for k, v in {**_F, "seating": True, "multi_seat": True,
                                 "typical_size_m": [2, 1, 0.8]}.items()
               if k not in ("open_vessel", "building", "scene_surface")}
        (Path(self.tmp.name) / "object_traits.json").write_text(json.dumps({"sofa": old}))

    def tearDown(self):
        self.p.stop(); self.tmp.cleanup(); _reset()

    def test_missing_trait_is_asked_and_old_answers_kept(self):
        new = {"sofa": {**_F, "seating": False, "open_vessel": False, "building": False,
                        "typical_size_m": [2, 1, 0.8]}}
        with mock.patch("object_placement.vlm_backend.vlm_post",
                        return_value=_Resp(json.dumps(new))) as post:
            self.assertFalse(OT.trait("sofa", "open_vessel"))
            self.assertTrue(OT.trait("sofa", "seating"))        # earlier answer kept
            self.assertTrue(OT.trait("sofa", "multi_seat"))
            self.assertEqual(post.call_count, 1)
        saved = json.loads((Path(self.tmp.name) / "object_traits.json").read_text())
        self.assertIn("open_vessel", saved["sofa"])

    def test_missing_trait_without_vlm_uses_reference_never_crashes(self):
        with mock.patch("object_placement.vlm_backend.vlm_post", side_effect=ConnectionError("down")):
            self.assertFalse(OT.trait("sofa", "open_vessel"))   # reference: False
            self.assertTrue(OT.trait("sofa", "multi_seat"))     # cached answer
        (Path(self.tmp.name) / "object_traits.json").write_text(json.dumps(
            {"bathtub": {k: v for k, v in _F.items() if k != "open_vessel"}}))
        _reset()
        with mock.patch("object_placement.vlm_backend.vlm_post", side_effect=ConnectionError("down")):
            self.assertTrue(OT.trait("bathtub", "open_vessel"))  # filled from reference

    def test_fixed_file_missing_trait_reads_false(self):
        p, f = _fixed({"sofa": {"seating": True}})
        try:
            with mock.patch("object_placement.vlm_backend.vlm_post") as post:
                self.assertFalse(OT.trait("sofa", "open_vessel"))
                post.assert_not_called()
        finally:
            p.stop(); os.unlink(f)


class TestReferenceIndoorUnchanged(unittest.TestCase):
    """The new traits are False for ordinary room objects, so indoor rules that
    gained a trait behave as before on the reference answers."""

    def setUp(self):
        _reset()
        self.p = mock.patch.dict(os.environ, {"SCENEWEAVE_TRAITS_FILE": str(REF)})
        self.p.start()

    def tearDown(self):
        self.p.stop(); _reset()

    def test_new_traits_on_typical_labels(self):
        for lab in ("sofa", "bed", "rug", "coffee table", "dining table", "cabinet", "armchair",
                    "desk", "lamp", "window", "plant", "bookcase", "sink", "vanity"):
            for t in ("open_vessel", "building", "scene_surface"):
                self.assertFalse(OT.trait(lab, t), (lab, t))
        self.assertTrue(OT.trait("bathtub", "open_vessel"))
        self.assertTrue(OT.trait("tub", "open_vessel"))
        for lab in ("sky", "road", "parking lot", "pavement", "sidewalk"):
            self.assertTrue(OT.trait(lab, "scene_surface"), lab)
            self.assertFalse(OT.trait(lab, "building"), lab)
        for lab in ("building", "house", "storefront", "church"):
            self.assertTrue(OT.trait(lab, "building"), lab)

    def test_every_reference_entry_has_every_trait(self):
        ref = json.loads(REF.read_text())
        for lab, rec in ref.items():
            self.assertEqual(set(rec) - {"typical_size_m"}, set(OT.TRAITS), lab)


def _load_scene_boxes(outdoor: bool):
    """Import la_scene_boxes without the LocateAnything model (stubbed)."""
    stub = types.ModuleType("locateanything_worker")
    stub.LocateAnythingWorker = object
    workers = str(ROOT / "object_placement" / "la_sam2_workers")
    # only the stub is added to sys.modules (restoring the whole dict would drop
    # numpy's C modules, which cannot be imported twice in one process)
    sys.modules.setdefault("locateanything_worker", stub)
    with mock.patch.dict(os.environ, {"SCENEWEAVE_SCENE_OUTDOOR": "1" if outdoor else "0"}):
        sys.path.insert(0, workers)
        try:
            for m in ("la_scene_boxes", "la_pipeline_segment"):
                sys.modules.pop(m, None)
            return importlib.import_module("la_scene_boxes")
        finally:
            sys.path.remove(workers)
            sys.modules.pop("la_scene_boxes", None)


class TestSceneBoxesOutdoor(unittest.TestCase):
    def setUp(self):
        self.p, self.f = _fixed({
            "town hall": {**_F, "building": True},
            "lawn": {**_F, "scene_surface": True},
            "white sedan": {**_F, "floor_furniture": True},
            "sofa": {**_F, "seating": True, "multi_seat": True, "floor_furniture": True},
        })

    def tearDown(self):
        self.p.stop(); os.unlink(self.f); _reset()

    def test_outdoor_kinds_come_from_traits(self):
        B = _load_scene_boxes(outdoor=True)
        self.assertTrue(B._is_building("Town Hall"))           # no word list names it
        self.assertEqual(B._level_of("town hall", {}), "background")
        self.assertTrue(B._is_surroundings("lawn"))
        self.assertFalse(B._is_building("white sedan"))
        self.assertEqual(B._level_of("white sedan", {}), "furniture")

    def test_indoor_never_uses_outdoor_kinds(self):
        B = _load_scene_boxes(outdoor=False)
        self.assertFalse(B._is_building("town hall"))
        self.assertFalse(B._is_surroundings("lawn"))
        self.assertEqual(B._level_of("sofa", {}), "furniture")


class TestSeparateSeating(unittest.TestCase):
    def setUp(self):
        self.p, self.f = _fixed({
            "dining table": {**_F, "table": True, "chairs_tuck_under": True, "floor_furniture": True},
            "dining chair": {**_F, "seating": True, "matching_set": True},
            "armchair": {**_F, "seating": True, "has_arms": True, "upholstered": True},
            "sofa": {**_F, "seating": True, "multi_seat": True, "upholstered": True},
            "coffee table": {**_F, "table": True, "low_table": True},
            "stool": {**_F, "seating": True, "backless_seat": True},
        })
        from object_placement.furniture import seating_group as SG
        self.SG = SG

    def tearDown(self):
        self.p.stop(); os.unlink(self.f); _reset()

    def _sep(self, placements, entries, idx):
        groups = {e["index"]: e["group"] for e in entries if e.get("group")}
        ents = {e["index"]: e for e in entries}
        o = next(p for p in placements if p["index"] == idx)
        return self.SG._in_separate_seating(o, placements, groups, ents)

    def test_group_words_are_not_read(self):
        P = [{"index": 0, "type": "dining table"}, {"index": 1, "type": "dining chair"},
             {"index": 2, "type": "armchair"}, {"index": 3, "type": "sofa"},
             {"index": 4, "type": "dining chair"}]
        # names chosen so the old word rule would get every case wrong
        E = [{"index": 0, "group": "foreground armchair set"},
             {"index": 1, "group": "foreground armchair set"},
             {"index": 2, "group": "group b"}, {"index": 3, "group": "group b"},
             {"index": 4, "group": "chairs"}]
        self.assertFalse(self._sep(P, E, 1))    # its group holds the dining table
        self.assertTrue(self._sep(P, E, 2))     # grouped with a sofa: lounge
        self.assertFalse(self._sep(P, E, 4))    # plain chair set, table grouped alone

    def test_lone_armchair_and_facing(self):
        P = [{"index": 0, "type": "dining table"}, {"index": 1, "type": "armchair"},
             {"index": 2, "type": "armchair"}]
        E = [{"index": 0, "group": "t"}, {"index": 1, "group": "x"},
             {"index": 2, "group": "y", "facing_toward": 0}]
        self.assertTrue(self._sep(P, E, 1))     # upholstered armchair on its own
        self.assertFalse(self._sep(P, E, 2))    # faces the dining table
        self.assertFalse(self._sep(P, [{"index": 1}], 1))   # no group: kept


class TestDecorationDescription(unittest.TestCase):
    def setUp(self):
        from object_placement.decorations import inpaint_decorations as ID
        self.S = ID._strip_scene_context

    def test_scene_labels_and_definite_placement(self):
        labels = ["credenza", "reading chair", "coffee table"]
        cases = {
            "a ceramic vase on the credenza": "a ceramic vase",
            "small plant in credenza, with green leaves": "small plant, with green leaves",
            "framed photo leaning against the wall": "framed photo",
            "two books, stacked on top of the coffee table": "two books, stacked",
            "a knitted throw draped over a reading chair": "a knitted throw",
            "a lamp with a pleated shade": "a lamp with a pleated shade",
            "a pillow in blue velvet": "a pillow in blue velvet",
            "a vase in the style of art deco": "a vase in the style of art deco",
            "red apples in a bowl": "red apples in a bowl",
            "candle on the left armrest": "candle",
        }
        for src, want in cases.items():
            self.assertEqual(self.S(src, labels), want, src)

    def test_a_label_of_another_scene_is_not_special(self):
        # "bookcase" is not in this scene: only the definite form removes it
        self.assertEqual(self.S("books in bookcase", ["sofa"]), "books in bookcase")
        self.assertEqual(self.S("books in bookcase", ["bookcase"]), "books")


class TestOutdoorHeightPrompt(unittest.TestCase):
    def test_prompt_has_no_scene_specific_examples(self):
        from PIL import Image
        import floorplan.scale_fusion as SF
        seen = {}

        def _post(payload, timeout=0):
            seen["txt"] = payload["messages"][0]["content"][0]["text"]
            return _Resp("[]")
        with mock.patch("object_placement.vlm_backend.vlm_post", side_effect=_post):
            SF._vlm_heights(Image.new("RGB", (64, 64)),
                            [{"index": 0, "box_px": [1, 1, 30, 30], "phrase": "car"}], outdoor=True)
        txt = seen["txt"].lower()
        self.assertNotIn("kiosk", txt)
        self.assertNotIn("booth", txt)
        self.assertIn("typical", txt)


class TestProxyShapes(unittest.TestCase):
    """Proxy-mesh shapes follow traits: a label no list names gets the shape."""

    def setUp(self):
        self.p, self.f = _fixed({
            "wingback": {**_F, "seating": True, "has_arms": True, "upholstered": True},
            "pouf": {**_F, "seating": True, "backless_seat": True},
            "soaking tub": {**_F, "open_vessel": True, "floor_furniture": True},
            "monstera": {**_F, "plant": True, "typical_size_m": [0.8, 0.8, 1.4]},
            "air plant": {**_F, "plant": True, "small_decor": True, "typical_size_m": [0.1, 0.1, 0.15]},
            "etagere": {**_F, "open_shelving": True},
        })
        from object_placement import proxy_mesh as PM
        self.PM = PM

    def tearDown(self):
        self.p.stop(); os.unlink(self.f); _reset()

    def test_shapes(self):
        b = lambda n: self.PM._builder(n).__name__
        self.assertEqual(b("wingback"), "_armchair")
        self.assertEqual(b("pouf"), "_stool")
        self.assertEqual(b("soaking tub"), "_bathtub")
        self.assertEqual(b("monstera"), "_plant")
        self.assertEqual(b("air plant"), "_small_plant")
        self.assertEqual(b("etagere"), "_shelf")


if __name__ == "__main__":
    unittest.main()
