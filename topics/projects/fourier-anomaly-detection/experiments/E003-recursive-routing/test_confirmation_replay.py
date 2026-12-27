"""Only synthetic inputs, no registered study, environment or observation access."""
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import paired
import confirmation_replay as cr


def sample(i):
    return dict(id=i, role="A", sha256="hash-"+i, label=1, target=[[1, 300], [2, 3]])


def pred(i, arm):
    full = arm == "Full"
    return dict(id=i, role="A", sha256="hash-"+i, arm=arm, grid=[24, 24], n=576, text_rows=37,
                k=576 if full else 192, selected=[] if full else list(range(192)),
                order=[] if full else list(reversed(range(192))),
                hit=2 if full else 1, defect=2, coverage=1. if full else .4,
                visual_hash="v", position_hash_full="full", position_hash="full" if full else "part",
                ids_hash="i", mask_hash="mask", branch="single", yes=-1., no=-2., score=1.)


def check_row(row, source, j, a, k):
    paired.check((row["id"], row["arm"], row["pass_id"], k) == (source["id"], a, j, 192), "pairing")


def match(timed, ref, *, repeat):
    paired.check(timed["pass_id"] == int(repeat), "pass mismatch")
    for k in ("arm", "id", "branch", "role", "score", "position_hash", "selected"):
        paired.check(timed[k] == ref[k], "identity or branch mismatch")


def clock_rows():
    forward = [("x", "Full"), ("x", "candidate"), ("y", "candidate"), ("y", "Full")]
    return [dict(pred(i, a), request=20+s, pass_id=int(s >= len(forward)))
            for s, (i, a) in enumerate(forward+forward[::-1])]


class ConfirmationReplayTest(unittest.TestCase):
    def test_configs(self):
        for tag in ("TA03", "TA05"):
            spec = dict(name="S"+tag, program="paired.py", kind="score-only", parents=["R01", tag],
                        samples=list(cr.SAMPLES), timing=[tag], pred=["R01"], allow_extra=True,
                        design=f"configs/S{tag}_design.json")
            cfg = cr._config(tag, "DTA03c", spec)
            self.assertEqual(cfg["parents"], ["S"+tag, "R01", tag])
            self.assertEqual(cfg["name"], "D"+tag+"c")
            self.assertEqual(cfg["decision"], cr.DOC[tag])
            self.assertEqual("overlap_verify.py" in cfg["code"], tag == "TA05")
            for bad in (dict(allow_extra=False), dict(samples=["calibration"]), dict(timing=[])):
                with self.assertRaises(ValueError):
                    cr._config(tag, "x", dict(spec, **bad))
        with self.assertRaises(ValueError):
            cr.config("other")

    def test_cases(self):
        lines = ['{"id":"合成"}'+"\n", '{"x":2}'+"\n"]
        def compare(actual):
            sink = cr.Cases(BytesIO("".join(lines).encode()))
            for s in actual:
                sink.write(s)
            return sink.finish()
        self.assertEqual(compare(lines), 2)
        for bad in (lines[::-1], lines[:-1], lines+lines, ["".join(lines)], [lines[0].strip()]):
            with self.assertRaises(ValueError):
                compare(bad)

    def test_exact_outputs_and_audit(self):
        result = dict(quality=[dict(point=np.float64(1/7))], split="A", ignored_prediction_rows={})
        ignored = Counter(["extra2", "extra1", "extra1"])
        original = dict(result, ignored_prediction_rows=ignored)
        detail = dict(products=[dict(product="合成", x=-0.0)], leave_product=[])
        with TemporaryDirectory() as tmp:
            hashes = {}
            for k, value in (("summary.json", original), ("details.json", detail)):
                path = Path(tmp)/k
                paired.write(path, value)
                hashes[k] = paired.digest(path)["sha256"]
            cr._compare(result, detail, original, ignored, hashes)
            self.assertEqual(result["ignored_prediction_rows"], {})
            for summary, details, counts in (
                (result, detail, {}), (dict(result, quality=[dict(point=.142857)]), detail, ignored),
                (result, dict(detail, leave_product=[{}]), ignored)):
                with self.assertRaises(ValueError):
                    cr._compare(summary, details, original, counts, hashes)
            path = Path(tmp)/"summary.json"
            sha = {str(path.resolve()): hashes["summary.json"]}
            self.assertEqual(list(cr._records([path], sha)), [original])
            path.write_bytes(b"{}\n")
            with self.assertRaises(ValueError):
                list(cr._records([path], sha))

    def clock(self, rows):
        cfg = dict(arms=["Full", "candidate"], warmup=10, k=192)
        return cr._clock(cfg, [sample("x"), sample("y")], iter(rows), check_row, match)

    def test_clock(self):
        rows = clock_rows()
        first, ordered = self.clock(rows)
        self.assertEqual(ordered, rows)
        self.assertEqual(len(first), 4)
        for bad in (rows[:-1], rows+rows, rows[::-1], rows[:-1]+[dict(rows[-1], branch="other")],
                    rows[:-1]+[dict(rows[-1], arm="candidate")]):
            with self.assertRaises(ValueError):
                self.clock(bad)

    def test_sources(self):
        records = [pred(i, a) for i in ("x", "y") for a in ("Full", "extra")]
        other = [pred(i, "candidate") for i in ("y", "x")]
        def run(left, right, sources=None):
            first, _ = self.clock(clock_rows())
            samples = {i:sample(i) for i in ("x", "y")}
            ignored = Counter()
            result = list(cr._predictions([("run1", iter(left)), ("run2", iter(right))],
                {"run1":["Full", "extra"], "run2":["candidate"]},
                sources or {"Full":"run1", "candidate":"run2"}, samples, first, ignored,
                lambda: None, match))
            self.assertFalse(first)
            return result, ignored
        actual, ignored = run(records, other)
        self.assertEqual(ignored, {"extra":2})
        self.assertEqual(actual, records[::2]+other)
        with self.assertRaises(ValueError):
            run(records, other, {"Full":"run2", "candidate":"run2"})
        with self.assertRaises(ValueError):
            run(records[:-1], other)
        with self.assertRaises(ValueError):
            run(records, other+other)
        for change in (dict(branch="H"), dict(sha256="other"), dict(visual_hash="wrong"),
                       dict(role="calibration"), dict(score=2.), dict(hit=2),
                       dict(order=[0]*192), dict(coverage=.3999), dict(position_hash="drift")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                run(records, [dict(other[0], **change), other[1]])


if __name__ == "__main__":
    unittest.main()
