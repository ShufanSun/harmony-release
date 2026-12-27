"""Decoration orientation hill-climb: a tie between the current orientation and
a 90-degree step must keep the current one.  No GPU or VLM: the VLM call is
mocked and the renders are small synthetic images."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import object_placement.decorations.place_decorations as PD  # noqa: E402


def _img(bar_vertical: bool) -> Image.Image:
    im = Image.new("RGB", (128, 128), (200, 200, 200))
    d = ImageDraw.Draw(im)
    if bar_vertical:
        d.rectangle([58, 20, 70, 108], fill=(20, 20, 20))
    else:
        d.rectangle([20, 58, 108, 70], fill=(20, 20, 20))
    return im


class CompareTwoRenders(unittest.TestCase):
    def setUp(self):
        self.ref = _img(False)

    def test_identical_renders_keep_current_without_vlm(self):
        same = _img(True)
        with mock.patch.object(PD, "_vlm_call_json") as vlm:
            pick = PD._vlm_compare_two_renders(self.ref, same, same.copy(), "remote")
        self.assertEqual(pick, "same")
        vlm.assert_not_called()

    def test_vlm_same_answer_is_a_tie(self):
        with mock.patch.object(PD, "_vlm_call_json",
                               return_value={"best": "same", "reasoning": "x"}):
            pick = PD._vlm_compare_two_renders(self.ref, _img(True), _img(False), "remote")
        self.assertEqual(pick, "same")

    def test_winner_letters_pass_through(self):
        for ans in ("A", "B"):
            with mock.patch.object(PD, "_vlm_call_json",
                                   return_value={"best": ans, "reasoning": "x"}):
                self.assertEqual(PD._vlm_compare_two_renders(
                    self.ref, _img(True), _img(False), "remote"), ans)

    def test_prompt_names_current_and_offers_same(self):
        p = PD._COMPARE_TWO_PROMPT.format(phrase="remote")
        self.assertIn("CURRENT", p)
        self.assertIn('"same"', p)

    def test_hill_climb_moves_only_on_b(self):
        # The call site passes the current render as A and the new step as B,
        # and advances only on "B".
        src = Path(PD.__file__).read_text()
        self.assertIn("_crop_img, _chain_curr_render, _new_render, phrase)", src)
        self.assertIn('if _w_pick == "B":   # new wins', src)


class NudgeRenderCrop(unittest.TestCase):
    def test_crop_grows_to_contain_the_item(self):
        # Photo crop around the support is at the top; the item renders lower.
        crop = PD._nudge_render_crop((100, 100, 300, 200), (1.0, 1.0),
                                     (150, 400, 200, 450), (640, 480))
        self.assertLessEqual(crop[1], 400)
        self.assertGreaterEqual(crop[3], 450)
        self.assertLessEqual(crop[0], 100)
        self.assertGreaterEqual(crop[2], 300)

    def test_crop_stays_inside_the_image(self):
        crop = PD._nudge_render_crop((0, 0, 640, 480), (1.0, 1.0),
                                     (600, 450, 700, 520), (640, 480))
        self.assertEqual(crop, (0, 0, 640, 480))

    def test_nudge_stops_when_a_move_changes_nothing(self):
        src = Path(PD.__file__).read_text()
        self.assertIn('last move changed nothing visible', src)



class FloorPointUnderBox(unittest.TestCase):
    CAM = {"position_m": [0.0, 1.5, 0.0], "look_at_m": [0.0, 1.0, 4.0], "hfov_deg": 60.0}

    def test_point_lies_on_the_floor_in_front(self):
        p = PD._floor_point_under_box(self.CAM, [300, 300, 340, 400], 640, 480)
        self.assertIsNotNone(p)
        self.assertAlmostEqual(float(p[1]), 0.0, places=6)
        self.assertGreater(float(p[2]), 0.0)

    def test_box_bottom_above_horizon_gives_none(self):
        self.assertIsNone(PD._floor_point_under_box(self.CAM, [300, 0, 340, 10], 640, 480))

    def test_vlm_floor_answer_is_kept(self):
        src = Path(PD.__file__).read_text()
        self.assertIn("_vlm_floor = (vlm_idx == -1)", src)
        self.assertIn("_vlm_invalid = not _vlm_floor and (", src)


if __name__ == "__main__":
    unittest.main()
