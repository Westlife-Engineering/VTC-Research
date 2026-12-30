"""A missing type is valid only with a locked, view-specific gap."""
import json
from pathlib import Path
import tempfile
import unittest

from e002.config import digest
from e002.inc_bias import labels


class TypeGap(unittest.TestCase):
    def load(self, gap, include=False):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            data = src / "data"
            data.mkdir()
            records = {
                "pairs.jsonl": [dict(pair_id="p", normal=dict(view_id="n"), visible=dict(view_id="v"))],
                "questions.jsonl": [dict(question_id="n::type", pair_id="p", role="normal", kind="type")],
                "gaps.jsonl": gap,
            }
            if include:
                records["questions.jsonl"].append(dict(question_id="v::type", pair_id="p", role="visible", kind="type"))
            manifest = data / "MANIFEST.sha256"
            with manifest.open("w") as stream:
                for name, rows in records.items():
                    path = data / name
                    path.write_text("".join(json.dumps(row)+"\n" for row in rows))
                    stream.write(digest(path)+"  "+name+"\n")
            return labels(src, dict(n=1, manifest=digest(manifest), source=str(src)), {})

    def test_only_exact_visible_gap(self):
        gap = dict(kind="type", pair_id="p", view_id="v", role="visible",
                   reason="view-code-differs-from-object-code")
        self.assertEqual(set(self.load([gap])[0]), {"n::type"})
        self.assertEqual(len(self.load([], True)[0]), 2)
        with self.assertRaisesRegex(KeyError,"v::type"):
            self.load([])
        for bad in ([gap, gap], [dict(gap, reason="other")], [dict(gap, view_id="n")]):
            with self.assertRaises(AssertionError):
                self.load(bad)
        with self.assertRaises(AssertionError):
            self.load([gap], True)
