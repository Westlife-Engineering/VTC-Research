"""Synthetic guard and comparison cases, plus a smoke-only E006 file check."""
import json
import unittest
from unittest.mock import patch

import historical as h


class Historical(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=str(i), role="A") for i in range(5)]
        self.pred = [dict(id=r["id"], arm=h.P61, score=1.25, branch="U", action="X_OO_8_FR", x=0,
                          maps_sha="0" * 64) for r in self.rows]
        self.ref = {p["id"]: {h.P61: {k: v for k, v in p.items() if k not in ("id", "arm")}}
                    for p in self.pred}

    def test_filtered_before_decode(self):
        # Unwanted lines are deliberately invalid apart from the ID.
        lines = [b'{"id":"excluded","arms":BROKEN}', b'{"id":"in"}']
        self.assertEqual(list(h.matching(lines, {"in"})), [("in", dict(id="in"))])
        for bad in ([], lines + lines):
            with self.assertRaises(ValueError):
                list(h.matching(bad, {"in"}))

    def test_no_targets(self):
        with patch.object(h, "historical_scores", side_effect=AssertionError):
            result = h.compare(self.rows, [dict(arm="merger-only")])
            self.assertEqual(result["checked"], 0)
            self.assertIsNone(result["ok"])

    def test_differences(self):
        with patch.object(h, "historical_scores", return_value=(self.ref, {})):
            self.assertTrue(h.compare(self.rows, reversed(self.pred))["ok"])
            self.pred[0]["x"] = None
            self.pred[1]["branch"] = "L"
            self.pred[2]["action"] = "X_OO_8_FO"
            self.pred[3]["maps_sha"] = "1" * 64
            self.pred[4]["score"] = 1.75
            out = h.compare(self.rows, iter(self.pred))
            self.assertFalse(out["ok"])
            self.assertEqual(out["mismatches"], 5)
            self.assertEqual(out["max_abs_error"], .5)
            self.assertEqual(out["arms"][h.P61]["fields"], {k: 1 for k in ("score", *h.ROUTE)})
            self.assertEqual(len(out["arms"][h.P61]["examples"]), 3)

    def test_reject_before_historical_access(self):
        with patch.object(h, "observations", side_effect=AssertionError):
            for rows, predictions in [
                (self.rows, self.pred[:-1]), (self.rows, self.pred + self.pred),
                (self.rows, [dict(self.pred[0], id="unknown")]),
                (self.rows, [dict(self.pred[0], score=float("nan"))]),
                ([dict(id="test", role="B")], []),
                ([dict(id="forged", role="A")], [dict(id="forged", arm="Full", score=1.)]),
            ]:
                with self.assertRaises(ValueError):
                    h.compare(rows, predictions)

    def test_smoke_sources(self):
        lock = json.loads(h.checked(h.HERE / "configs/split/lock.json", h.LOCK_SHA))
        meta = lock["files"]["smoke.jsonl"]
        samples = [json.loads(s) for s in h.checked(h.DATA / "smoke.jsonl", meta["sha256"]).splitlines()]
        self.assertEqual(len(samples), 6)
        expected, sources = h.historical_scores(samples)
        self.assertEqual(len(expected), 6)
        for tag in ("test-VisA", "test-MVTec"):
            self.assertEqual(sources[tag]["checked"], 3)
        # Synthetic identity check. This does not execute any model.
        simulated = (dict(id=i, arm=a, **p) for i, row in expected.items() for a, p in row.items())
        result = h.compare(samples, simulated)
        self.assertTrue(result["ok"])
        self.assertEqual(result["checked"], 18)
        self.assertEqual(result["max_abs_error"], 0)


if __name__ == "__main__":
    unittest.main()
