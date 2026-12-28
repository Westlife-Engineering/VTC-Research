import csv
import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from lt import specialist_plot as p
from lt.locks import digest


def example(blend=False):
    for a in p.NETS:
        for t, m, k in p.arms(blend):
            for r in p.ROUTES:
                for i, (metric, subset, n, *_) in enumerate(p.COLS):
                    v = 9 + i + int(r == "wide")
                    yield dict(panel="pooled", metric=metric, subset=subset, n=n,
                               arch=a, train=t, mode=m, step=k, route=r, k=16, products=24,
                               draws=2000, value=(.95 if not i else v/n), count=v if i else "")


class TestSpecialistPlot(unittest.TestCase):
    def test_both_deployments_and_mean(self):
        raw = list(example())
        base = p.extract(raw, False)
        full = p.extract(example(True), True)
        self.assertEqual(len(p.merge(base, full)), 28*6)
        for data, blend, size in [(base, False, 60), (full, True, 84)]:
            root = ET.fromstring(p.render(data, blend, ["d"*64]))
            self.assertEqual(len(root.findall(".//{*}circle")), size)
            self.assertEqual(len(root.findall(".//{*}path")), size)
        k = next(iter(base))
        full[k] += .02
        with self.assertRaisesRegex(ValueError, "shared"):
            p.merge(base, full)

    def test_counts_and_coverage(self):
        v = list(example())
        for r in [v[:-1], v+v[:1], [*v[:-1], dict(v[-1], n=192)],
                  [*v[:-1], dict(v[-1], count=0)], [dict(v[0], value="nan"), *v[1:]]]:
            with self.assertRaises(ValueError):
                p.extract(r, False)
        with self.assertRaises(ValueError):
            p.extract(v, True)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            c, s = d/"counts.csv", d/"summary.json"
            with c.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(next(example())))
                w.writeheader()
                w.writerows(example())
            s.write_text(json.dumps({"outputs": {"counts.csv": digest(c)}}))
            self.assertEqual(p.load(d, digest(s), False), p.extract(example(), False))
            with self.assertRaisesRegex(ValueError, "receipt"):
                p.load(d, "0"*64, False)
            c.write_bytes(c.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError, "digest"):
                p.load(d, digest(s), False)
