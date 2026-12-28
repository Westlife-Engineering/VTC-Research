"""Synthetic DScale12 exports only."""
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from lt import endpoint_plot as plot


def fixture():
    rows = []
    for s, (_, arms, fixed) in plot.ep.STUDIES.items():
        for a in (("m512","t320","m128","m1536") if s == 8 else ("m512","t320")):
            for m in arms:
                steps = range(672,1153,96) if s == 5 else range(384,673,96)
                for i, t in enumerate(steps):
                    owner = (3 if s == 5 else "A7" if s == 8 else "A6") if not i else s
                    mode = m if i else ("new" if s == 5 else "original")
                    h = hashlib.sha256(str((owner, a, mode, t)).encode()).hexdigest()
                    status = "parent" if not i else "fixed" if t in fixed else "chosen" if i == 1 else "not_scheduled"
                    row = dict.fromkeys(plot.ep.scale_account.FIELDS, 0)
                    row.update(study=s, arch=a, mode=m, step=t, fork=steps.start, metric_mode=mode,
                               checkpoint_sha256=h, selected=int(i == 1), recheck_status=status, trainable=7,
                               full_step_s=t, lr=2e-4 if s == 8 and a != "m1536" else 1e-4,
                               nonzero_lr=t, events=t*8, questions=t*24,
                               objects=(t if m == "new" else steps.start)*8,
                               images=(t if m in ("camera","new") else steps.start)*8)
                    for prefix, n in (("train_",192),("select_",576),("recheck_",576)):
                        ce = 1-t/2000 if prefix == "train_" else t/1000
                        scores = (n, n//2, n//4, n//4, ce, ce, ce, ce, .5, 2+t//96, 22, 15-t//96, 3)
                        if status == "not_scheduled" and prefix == "recheck_":
                            scores = ("",)*len(scores)
                        row.update(zip((prefix+f for f in plot.ep.METRICS), scores))
                    rows.append({k:str(v) for k,v in row.items()})
    return rows


class PlotTest(unittest.TestCase):
    def setUp(self):
        self.rows = fixture()

    def test_fixed_step_only(self):
        items = plot.extract(self.rows[::-1])
        self.assertEqual(len(items),40)
        for s, start, end in [(3,384,576),(4,384,576),(5,672,1056),(7,384,576),(8,384,576),(9,384,672)]:
            for (study, a, m), (objects, images, values) in items.items():
                if study != s:
                    continue
                self.assertEqual(objects, (end-start)*8 if m == "new" else 0)
                self.assertEqual(images, (end-start)*8 if m in ("camera","new") else 0)
                self.assertAlmostEqual(values[0], -(end-start)/2000)
                self.assertAlmostEqual(values[1], (end-start)/1000)
                self.assertEqual(values[2:], [(end-start)//96,0,-((end-start)//96),0])

    def test_panel_and_grid(self):
        for change in (dict(recheck_status="chosen"),dict(train_n="576"),dict(train_normal="4"),
                       dict(recheck_ce="nan"),dict(recheck_visible_singles="289"),dict(questions="5"),
                       dict(images="3200"),dict(metric_mode="camera")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                plot.extract(self.rows[:2]+[dict(self.rows[2],**change)]+self.rows[3:])
        for bad in (self.rows[:-1], self.rows+[self.rows[0]]):
            with self.assertRaises(ValueError):
                plot.extract(bad)

    def test_reuse(self):
        parent = next(r for r in self.rows if r["study"] == "5" and r["recheck_status"] == "parent")
        for field, value in (("checkpoint_sha256","a"*64),("train_ce","1.0"),("recheck_visible_singles","0")):
            with patch.dict(parent,{field:value}), self.assertRaisesRegex(ValueError,"shared"):
                plot.extract(self.rows)
        with patch.dict(self.rows[1],checkpoint_sha256=self.rows[2]["checkpoint_sha256"]):
            with self.assertRaisesRegex(ValueError,"unrelated weight reuse"):
                plot.extract(self.rows)

    def test_cli(self):
        with TemporaryDirectory() as directory:
            source, out = Path(directory)/"fixture.csv", Path(directory)/"view.svg"
            with source.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=self.rows[0])
                w.writeheader()
                w.writerows(self.rows)
            sha = plot.digest(source)
            args = ["lt.endpoint_plot","--source",str(source),"--out",str(out),"--sha256"]
            with patch("sys.argv",args+["a"*64]), self.assertRaisesRegex(ValueError,"SHA-256"):
                plot.main()
            self.assertFalse(out.exists())
            with patch("sys.argv",args+[sha]):
                plot.main()
                with self.assertRaises(FileExistsError):
                    plot.main()
            body = out.read_text()
            ET.fromstring(body)
            self.assertEqual(body, plot.render(plot.extract(self.rows[::-1]),sha))
            for label in [sha,"MLP-128","MLP-1536","Transformer-320","+Images","−0.0960","+0.1920"]:
                self.assertIn(label, body)
