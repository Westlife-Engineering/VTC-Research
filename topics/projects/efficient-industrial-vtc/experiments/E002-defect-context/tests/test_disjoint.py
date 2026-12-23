from types import SimpleNamespace
import unittest

from diagnostics.receipts import DESIGN_SHA, independent_pairs


class OmitSharedPair(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(plan=dict(pair_id=v//2)) for v in range(8)]
        self.panel = SimpleNamespace(
            sealed=False, sha=DESIGN_SHA,
            images={v:dict(group_id=str(v), overlaps_s0_design=v==5) for v in range(8)},
            pairs={v:r["plan"] for v,r in enumerate(self.rows)},
            lock={"overlap_groups":{"design_s0":["5"]}})

    def test_drops_whole_pair_after_reading_the_complete_stream(self):
        consumed = []
        def rows():
            for i, row in enumerate(self.rows):
                consumed.append(i)
                yield row
        verified = list(independent_pairs(rows(), self.panel))
        self.assertEqual(verified, self.rows[:4]+self.rows[6:])
        self.assertEqual(consumed, list(range(8)))

    def test_missing_pair_wrong_metadata_and_sealed_panel_fail(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(independent_pairs(self.rows[:5], self.panel))
        self.panel.images[4]["overlaps_s0_design"] = True
        with self.assertRaisesRegex(ValueError, "intersection"):
            list(independent_pairs(self.rows, self.panel))
        self.panel.sealed = True
        with self.assertRaisesRegex(ValueError, "development"):
            list(independent_pairs([], self.panel))
