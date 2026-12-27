"""Prompt shortening and the furniture prompt prefix (offline, no servers)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from object_placement.prompt_text import shorten  # noqa: E402

_PROMPT = ("Extract the patterned black and brown wood coffee table shown and "
           "amodally complete it into a single, whole coffee table on a plain grey "
           "background. Keep its exact shape, colour, material and proportions — do "
           "not redesign it. Remove everything else (other furniture, room, people).")


class TestShorten(unittest.TestCase):
    def test_short_text_unchanged(self):
        self.assertEqual(shorten("a grey sofa", 50), "a grey sofa")

    def test_never_cuts_mid_word(self):
        for n in range(20, len(_PROMPT)):
            out = shorten(_PROMPT, n)
            self.assertLessEqual(len(out), n)
            self.assertTrue(out.endswith("…"))
            head = out[:-1]
            # Every word kept is a whole word of the original.
            self.assertTrue(_PROMPT.startswith(head))
            nxt = _PROMPT[len(head):len(head) + 1]
            self.assertIn(nxt, (" ", ",", ".", ""), msg=f"n={n}: {out!r}")

    def test_prefers_sentence_then_clause(self):
        out = shorten(_PROMPT, 160)
        self.assertTrue(out.endswith("background.…"), out)
        out = shorten("alpha beta gamma, delta epsilon zeta eta theta", 30)
        self.assertEqual(out, "alpha beta gamma…")

    def test_keeps_object_name_and_look(self):
        out = shorten(_PROMPT, 100)
        self.assertIn("patterned black and brown wood coffee table", out)
        self.assertNotIn("amoda…", out)

    def test_single_long_word_hard_cut(self):
        self.assertEqual(shorten("x" * 50, 10), "x" * 9 + "…")

    def test_whitespace_normalised(self):
        self.assertEqual(shorten("a\n  b\tc", 20), "a b c")


class TestFurniturePromptPrefix(unittest.TestCase):
    def test_add_style_false_has_no_prefix(self):
        import object_placement.furniture.inpaint_furniture as F
        p = F._build_prompt("coffee_table", "walnut coffee table",
                            colour="dark brown", material="wood",
                            prompt_override="Extract the dark brown wood coffee table shown.",
                            add_style=False)
        self.assertTrue(p.startswith("Extract the dark brown wood coffee table"), p)
        self.assertEqual(p.count("dark brown"), 1)

    def test_default_keeps_prefix(self):
        import object_placement.furniture.inpaint_furniture as F
        p = F._build_prompt("coffee_table", "x", colour="dark brown", material="wood",
                            prompt_override="Extract it.")
        self.assertTrue(p.startswith("wood, dark brown, Extract it."), p)


if __name__ == "__main__":
    unittest.main()
