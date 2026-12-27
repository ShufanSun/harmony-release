"""Smoke tests that need no GPU, no model server and no API key.

Run from the repository root, in the ``scenegen`` environment:

    python -m unittest discover -s tests -v

They check that the code base is intact after an install or an edit: every
module compiles, the CLI starts, and a few decision rules behave as documented.
They do not judge reconstruction quality; for an end-to-end check with the
servers running, use ``scripts/smoke_run.sh``.
"""
from __future__ import annotations

import base64
import io
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Our own packages; the vendored model repos are checked by their own installs.
PACKAGES = ("floorplan", "object_placement", "lighting_module", "Qwen", "evaluation", "scripts")


def _b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


class TestCodeBase(unittest.TestCase):
    def test_every_module_compiles(self):
        files = [ROOT / "main.py", ROOT / "scene_mode.py"]
        for pkg in PACKAGES:
            files += sorted((ROOT / pkg).rglob("*.py"))
        self.assertGreater(len(files), 50)
        for f in files:
            with self.subTest(file=str(f.relative_to(ROOT))):
                compile(f.read_text(encoding="utf-8"), str(f), "exec")

    def test_cli_starts_and_rejects_unknown_stages(self):
        run = lambda *a: subprocess.run([sys.executable, str(ROOT / "main.py"), *a],
                                        capture_output=True, text=True, cwd=ROOT, timeout=120)
        out = run("--help")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("--image", out.stdout)
        bad = run("--image", "x.jpg", "--stages", "no_such_stage")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("invalid choice", bad.stderr)


class TestRejectedEditFallback(unittest.TestCase):
    """An image edit the quality check rejected on every attempt is never meshed."""

    def setUp(self):
        from PIL import Image
        import object_placement.furniture.inpaint_furniture as IF
        self.IF, self.Image = IF, Image
        self._saved = (IF._edit_image, IF._vlm_describe_canvas, IF._vlm_quality_check)
        edited = Image.new("RGB", (64, 64), "red")
        IF._edit_image = lambda payload, timeout=300: {"images": [_b64(edited)]}
        IF._vlm_describe_canvas = lambda *a, **k: "a test object"
        IF._vlm_quality_check = lambda *a, **k: {"ok": False, "score": 2, "reason": "rejected"}
        self._env = os.environ.get("SCENEWEAVE_FAILED_EDIT")

    def tearDown(self):
        self.IF._edit_image, self.IF._vlm_describe_canvas, self.IF._vlm_quality_check = self._saved
        if self._env is None:
            os.environ.pop("SCENEWEAVE_FAILED_EDIT", None)
        else:
            os.environ["SCENEWEAVE_FAILED_EDIT"] = self._env

    def _run(self):
        canvas = self.Image.new("RGB", (64, 64), "grey")
        cutout = self.Image.new("RGB", (64, 64), "blue")
        r = self.IF._call_edit(canvas, "test_object", "test object", crop=canvas,
                               masked_canvas=cutout)
        return None if r is None else r.getpixel((5, 5))

    def test_default_uses_the_clean_cutout(self):
        os.environ.pop("SCENEWEAVE_FAILED_EDIT", None)
        self.assertEqual(self._run(), (0, 0, 255))

    def test_best_mode_keeps_the_old_behaviour(self):
        os.environ["SCENEWEAVE_FAILED_EDIT"] = "best"
        self.assertEqual(self._run(), (255, 0, 0))


class TestHunyuanRequestDefaults(unittest.TestCase):
    """The mesh request asks for the release-quality settings unless overridden."""

    def test_defaults_and_override(self):
        import object_placement.furniture.object_generation as OG
        src = Path(OG.__file__).read_text()
        self.assertIn('"SCENEWEAVE_HUNYUAN_OCTREE", "256"', src)
        self.assertIn('"SCENEWEAVE_HUNYUAN_STEPS", "30"', src)


if __name__ == "__main__":
    unittest.main()
