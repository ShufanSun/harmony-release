"""lighting_module: light-source sizes and the lit-preview base render (no server needed)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REF = ROOT / "object_placement" / "data" / "object_traits_reference.json"

import object_placement.object_traits as OT  # noqa: E402
from lighting_module import light_sources, render_lit  # noqa: E402


def _box_glb(path: Path, extents) -> None:
    import trimesh
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(extents=extents).export(str(path))


class TestLightSourceSizes(unittest.TestCase):
    def setUp(self):
        OT._loaded_from = None
        OT._cache.clear()
        self.p = mock.patch.dict(os.environ, {"SCENEWEAVE_TRAITS_FILE": str(REF)})
        self.p.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.p.stop()
        OT._loaded_from = None
        self.tmp.cleanup()

    def test_furniture_and_ceiling_sources_carry_their_placed_size(self):
        out = self.out
        _box_glb(out / "furniture" / "objects" / "inpaint_03_floor_lamp.glb", [1, 1, 1])
        (out / "furniture" / "furniture_placements.json").write_text(json.dumps([
            {"index": 3, "type": "floor_lamp", "position_m": [1, 0, 1],
             "size_m": {"width_m": 0.5, "height_m": 1.6, "depth_m": 0.4}}]))
        # the ceiling phase records only scale + rotation for a fixture
        _box_glb(out / "ceiling" / "objects" / "inpaint_00_chandelier.glb", [2.0, 1.0, 4.0])
        (out / "ceiling" / "segment_results.json").write_text(json.dumps({"segments": [
            {"index": 0, "type": "chandelier", "phrase": "chandelier",
             "glb_file": "objects/inpaint_00_chandelier.glb",
             "placement": {"position_m": [2, 2.5, 2], "scale": [0.25, 0.25, 0.25],
                           "rotation_3x3": np.eye(3).tolist()}}]}))
        by_src = {s["source"]: s for s in light_sources.collect(out)}
        self.assertEqual(by_src["furniture"]["size_m"]["height_m"], 1.6)
        sz = by_src["ceiling"]["size_m"]
        self.assertAlmostEqual(sz["width_m"], 0.5)
        self.assertAlmostEqual(sz["height_m"], 0.25)
        self.assertAlmostEqual(sz["depth_m"], 1.0)


class TestPreviewBase(unittest.TestCase):
    def test_newest_stage_composite_is_the_base(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            dec = out / "decorations" / "placements" / "render_decorations_placed.png"
            ceil = out / "ceiling" / "render_ceiling_placed.png"
            for p in (dec, ceil):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"")
            now = time.time()
            os.utime(dec, (now - 60, now - 60))
            os.utime(ceil, (now, now))
            self.assertEqual(render_lit._base_image(out), ceil)
            # a decorations re-run after the ceiling stage supersedes it
            os.utime(dec, (now + 60, now + 60))
            self.assertEqual(render_lit._base_image(out), dec)


if __name__ == "__main__":
    unittest.main()
