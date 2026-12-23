"""Test plot contracts against the lightweight design publication and intentional corruption."""
import csv
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest import TestCase

import choice_figures as fig

PATH = Path(__file__).resolve().parents[1] / "results/design-choice"
PIN = "68f513d141f85194669b2a5914d57ad65642eda577b70dba5288332543e36dde"


class ChoicePlotTests(TestCase):
    def test_budgets_and_both_charts(self):
        rows, arms, name = fig.load(PATH, PIN)
        self.assertEqual(len(arms), 22)
        self.assertEqual(len(rows), 112)
        self.assertEqual(fig.label("resize-0.8"), ("缩图 × 0.8", 361))
        for mode in (True, False):
            image = fig.chart(rows, arms, name, mode)
            self.assertEqual(len(image.axes), 1)
            fig.plt.close(image)
        self.assertIsNone(fig.interval({"n": 0}, "correct"))
        with self.assertRaises(ValueError):
            fig.interval(dict(n=1, delta_correct_lo=1., delta_correct=0., delta_correct_hi=0.,
                              ref_correct=0., correct=0.), "correct")

    def test_missing_data_and_stale_digest(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "tables"
            copytree(PATH, folder)
            file = folder / "choices.csv"
            with file.open(newline="", encoding="utf8") as f:
                rows = list(csv.reader(f))
            with file.open("w", newline="", encoding="utf8") as f:
                csv.writer(f).writerows([rows[0], rows[2], *rows[2:]])
            with self.assertRaises(ValueError):
                fig.load(folder, PIN)
            info = folder / "evidence.json"
            evidence = json.loads(info.read_text())
            evidence["files"][file.name].update(bytes=file.stat().st_size, sha256=fig.sha(file))
            info.write_text(json.dumps(evidence))
            with self.assertRaises(ValueError):
                fig.load(folder, fig.sha(info))

    def test_hypothetical_review_has_no_e001_arms(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "tables"
            copytree(PATH, folder)
            info = folder / "evidence.json"
            evidence = json.loads(info.read_text())
            evidence.update(rows=48, split="sealed-review", prelock_sha256="a"*64,
                            e001_sha256=None, e001_quality=None)
            for file in folder.glob("*.csv"):
                with file.open(encoding="utf8", newline="") as stream:
                    rows = list(csv.reader(stream))
                with file.open("w", encoding="utf8", newline="") as stream:
                    csv.writer(stream).writerows([rows[0], *(r for r in rows[1:] if r[0] in fig.SHORT)])
                evidence["files"][file.name].update(rows=48, bytes=file.stat().st_size, sha256=fig.sha(file))
            info.write_text(json.dumps(evidence))
            rows, arms, name = fig.load(folder, fig.sha(info))
            self.assertEqual((len(rows), arms, name), (48, fig.SHORT, "复核组"))
