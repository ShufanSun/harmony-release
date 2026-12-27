"""Furniture placement order: on a dependency cycle a support relation is kept
and only the side relations give way.  No GPU or VLM."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import object_placement.furniture.object_placement as OP  # noqa: E402


class OrderCycle(unittest.TestCase):
    def _order(self, entries):
        segs = [{"index": e["index"]} for e in entries]
        with mock.patch.object(OP, "_compute_camera_depth", return_value=1.0):
            return [e["index"] for e in OP._reorder_placement(entries, segs, {}, 4.0, 4.0)]

    def test_support_kept_when_side_relations_cycle(self):
        # plant on the table; table "facing" the plant -> cycle
        entries = [{"index": 1, "on_top_of": 2, "wall_affinity": "centre"},
                   {"index": 2, "facing_toward": 1, "wall_affinity": "centre"}]
        order = self._order(entries)
        self.assertLess(order.index(2), order.index(1))

    def test_every_entry_is_returned_once(self):
        entries = [{"index": 1, "on_top_of": 2}, {"index": 2, "on_top_of": 1},
                   {"index": 3}]
        order = self._order(entries)
        self.assertEqual(sorted(order), [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
