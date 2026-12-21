from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ivt.spec import digest, sha
import residual_readout as r


class CrossReplay(unittest.TestCase):
    def fixture(self):
        paths, questions = [], []
        for i in range(3):
            keep = list(range(i, i + 72))
            path = "r-" + digest(keep)
            text = "B" if i == 2 else "A"
            data = dict(raw_response=text, selected=keep, generated_ids=[32 + int(i == 2)],
                        option_logits=[1., 2.])
            q = dict(question_id="q", labels=["A", "B"], answers={path: data},
                     replays={path: [data]*3} if i else {})
            questions.append(q)
            paths.append(path)
        return paths, questions

    def test_trigger_one_missing_dedup(self):
        paths, qs = self.fixture()
        out, counts = {}, Counter()
        for _ in range(2):
            r.bind_paths("q", paths, qs, -.875, 0, counts, out)
        self.assertEqual(counts["triggered_slots"], 6)
        self.assertEqual(counts["additional_slots"], 2)
        self.assertEqual(len(out), 1)
        self.assertEqual(set(out["q", paths[0]]), {"keep", "question_id", "path", "expected_sha256"})

    def test_unstable_or_truncated(self):
        for mode in ("unstable", "short", "wrong-question", "wrong-keep"):
            paths, qs = self.fixture()
            if mode == "unstable":
                qs[1]["replays"][paths[1]][0] = {}
            elif mode == "short":
                qs[2]["replays"][paths[2]].pop()
            elif mode == "wrong-question":
                qs[1]["question_id"] = "other"
            else:
                qs[0]["answers"][paths[0]]["selected"] = []
            with self.assertRaises(ValueError):
                r.bind_paths("q", paths, qs, -.875, 0, Counter(), {})

    def test_complete_partitions(self):
        with TemporaryDirectory() as folder:
            listing = Path(folder)/"roster"
            rows = [f"{h} {i} 20261221T105319Z-gpu41-{j*16+i:032x} {'0'*64}\n"
                    for j,h in enumerate(("local", "global")) for i in range(16)]
            listing.write_text("".join(rows))
            expected = sha(listing)
            self.assertEqual(len(r.parse_runs(listing, expected)), 32)
            for incomplete in (rows[:16], rows+[rows[0]], rows[:-1]+[rows[0]]):
                listing.write_text("".join(incomplete))
                with self.assertRaises(ValueError):
                    r.parse_runs(listing, expected)
                with self.assertRaises(ValueError):
                    r.parse_runs(listing, sha(listing))

    def test_same_input_even_without_answer_change(self):
        paths, qs = self.fixture()
        q = qs[0]
        c = Counter()
        r.identical((q, q), c)
        self.assertEqual(c["same_input_checks"], 1)
        changed = q["answers"][paths[0]] | {"option_logits": [1., 2.01]}
        with self.assertRaises(ValueError):
            r.identical((q, q | {"answers": {paths[0]: changed}}), Counter())
