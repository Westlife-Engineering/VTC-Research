import unittest

from lt.scale_selection_gap import contrast, LOSSES, COUNTS


def example(t, chosen, status):
    return dict(study="3", arch="m512", mode="replay", step=str(t), selected=int(chosen),
                recheck_status=status, checkpoint_sha256=str(t)*8,
                recheck_n=576, recheck_visible=288, recheck_normal=144, recheck_invisible=144,
                **{k:1.0 if chosen else 1.1 for k in LOSSES}, **{k:t//4 for k in COUNTS})


class TestScaleSelectionGap(unittest.TestCase):
    def setUp(self):
        self.first = example(576, False, "fixed")
        self.parent = example(384, True, "parent")
        self.last = example(672, False, "fixed")

    def test_frozen_earlier_and_delta(self):
        got, = contrast([self.last, self.first, self.parent])
        self.assertEqual(got["direction"], "earlier")
        self.assertEqual(got["recheck_visible_singles_delta"], -48)
        self.assertAlmostEqual(got["recheck_ce_delta"], -.1)

    def test_frozen_later_and_same(self):
        for t, sign in ((672, "later"), (576, "same")):
            rows = [example(i, i == t, "fixed") for i in (576,672)]
            got, = contrast(rows)
            self.assertEqual(got["direction"], sign)

    def test_invalid_rows(self):
        a, b = self.first, self.parent
        for rows in ([a], [b], [a,b,b], [a,b,dict(self.last,selected=1)],
                     [a,dict(b,recheck_normal=140)], [a,dict(b,recheck_ce="nan")],
                     [a,dict(b,select_ce=2)], [a,dict(b,recheck_status="not_scheduled")],
                     [a,dict(b,checkpoint_sha256=a["checkpoint_sha256"])]):
            with self.assertRaises(ValueError):
                list(contrast(rows))

    def test_plot_contract(self):
        import csv
        from pathlib import Path
        import tempfile
        from xml.etree import ElementTree
        from lt.scale_selection_gap import plot
        source = Path(__file__).resolve().parents[1]/"results"/"scale_endpoints.csv"
        with source.open() as stream:
            rows = list(contrast(csv.DictReader(stream)))
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/"test.svg"
            plot(target, rows)
            root = ElementTree.parse(target)
            tags = root.findall(".//{*}rect/{*}title")
            self.assertEqual(len(tags), 39 * 5)
            self.assertEqual(len(set(t.text for t in tags)), len(tags))
            self.assertIn("Of 37 paths with lower held-out loss, 27", target.read_text())
            with self.assertRaises(FileExistsError):
                plot(target, rows)
            with self.assertRaises(ValueError):
                plot(target, [])
