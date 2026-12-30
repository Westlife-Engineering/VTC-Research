"""A9 CPU-only checks for replication, coordinates, provenance and scoring inputs."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from e002 import inc_context
from e002 import inc_surround as worker
from e002 import inc_surround_check as check
from e002.features import TAPS
from e002.lm import LM
from e002.config import IMAGE_TOKEN, VISION_START, VISION_END
from e002.runlog import tensor_digest

GRID = list(range(576))
CORE = [1, 3, 55, 60, 65, 201, 250, 292, 389, 410, 504, 551]


class Surround(unittest.TestCase):
    def test_capacity_ties_and_independent_reconstruction(self):
        for core in (CORE, list(range(12)), list(range(564, 576)), list(range(0, 576, 48))):
            donors = worker.assignment(core)
            self.assertTrue(all(donors[j] == j and donors.count(j) == 48 for j in core))
            expected, geo = check.independent_map(core)
            self.assertEqual(donors, expected)
            self.assertEqual(worker.geometry(core, donors), geo)
            self.assertTrue(0 <= geo["inversion_rate"] <= 1)
        # Recipient 2 is equidistant from 1 and 3.
        self.assertEqual(worker.assignment(CORE)[2], 1)

    def test_forbid_ambiguous_or_outside_slots(self):
        for invalid in (CORE[:-1], [1]*12, CORE[::-1], [-1]+CORE[1:], CORE[:-1]+[576]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                worker.assignment(invalid)

    def test_consensus_stable_ties(self):
        gen = torch.Generator().manual_seed(21)
        for d in (torch.ones(len(TAPS), 576), torch.randint(0, 47, (len(TAPS), 576), generator=gen).float()):
            x = {"dev": d, "z": torch.empty(576, 1)}
            self.assertEqual(check.consensus(d), inc_context.context_rows("core12", x, None).tolist())
        with self.assertRaises(ValueError):
            check.consensus(torch.ones(4, 576))

    def test_content_and_coordinates_are_independent(self):
        # Exercise the actual LM packing code with a small CPU embedding table.
        lm = object.__new__(LM)
        lm.device = torch.device("cpu")
        lm.vl = SimpleNamespace(get_input_embeddings=lambda: lambda ids: torch.zeros((*ids.shape, 4), dtype=torch.bfloat16))
        lm.text_spans = lambda ids, prompt: None
        image = [VISION_START] + [IMAGE_TOKEN]*576 + [VISION_END]
        ids = torch.tensor([[0]*14 + image*2 + [0]*38])
        pos = check.positions(GRID, GRID, 56)
        z = torch.randn(576, 4, generator=torch.Generator().manual_seed(17), dtype=torch.bfloat16)
        d = torch.tensor(worker.assignment(CORE))
        for ref in worker.REFS:
            anchors = torch.arange(576) if ref == "full" else torch.arange(576).view(24, 24)[::6, ::6].reshape(-1)
            for m in worker.MODES:
                actual = torch.tensor(CORE if m == "core12" else GRID)
                base = (-z[anchors], anchors, z[actual], actual, {})
                p, s = worker.pack(SimpleNamespace(lm=lm), {"body": "binary"}, ids, pos, base, m, d)
                c = d if m in ("cc", "cp") else actual
                coord = d if m in ("cc", "pc") else actual
                self.assertTrue(torch.equal(z[c], p.embeds[0, p.query_rows]))
                self.assertTrue(torch.equal(-z[anchors], p.embeds[0, p.ref_rows]))
                self.assertTrue(torch.equal(p.pos, check.positions(anchors, coord, 56)))
                self.assertEqual(s["pos_sha256"], tensor_digest(p.pos))
                self.assertEqual(s["content_cells"], c.tolist())
                self.assertEqual(s["query_cells"], coord.tolist())
                self.assertEqual(check.coverage_cells(m, CORE), sorted(set(c.tolist())))
                self.assertEqual(s["row_hashes"][2:], [tensor_digest(z[c]), tensor_digest(coord)])
                self.assertEqual(p.input_ids.tolist(), ids.tolist())
        self.assertTrue(torch.equal(pos, check.positions(GRID, GRID, 56)))

    def test_unchanged_donor_rows_fail_closed(self):
        z = torch.ones(576, 4)
        fake = SimpleNamespace(embeds=z[None], query_rows=torch.arange(576),
                               pos=check.positions(GRID, GRID, 56))
        from unittest.mock import patch
        with patch.object(worker.inc_native, "assemble", return_value=fake):
            with self.assertRaisesRegex(ValueError, "content"):
                worker.pack(None, None, None, fake.pos, (z, None, z, None, {}), "cp", torch.tensor(CORE*48))

    def test_endpoint_replay_vs_reuse(self):
        parent = {k:k for k in ("input", "answer", "scores", "margin", "question_id", "support",
                                  "body_sha256", "variant", "asked_id", "pair_id", "view_id", "key")}
        link = {"line":1, "key":"key"}
        row = dict(parent, parent=link, replay=True)
        prior = (parent, link)
        self.assertEqual(check.check_lineage(row, prior, True), "replays")
        reused = dict(row, replay=False, reused_from="key", seconds=0.)
        self.assertEqual(check.check_lineage(reused, prior, False), "reused")
        for bad in (dict(reused, seconds=1.), dict(reused, answer="different"),
                    dict(reused, parent=None), dict(reused, replay=True)):
            with self.assertRaises(ValueError):
                check.check_lineage(bad, prior, False)

    def test_missing_wrong_or_duplicated_answers_rejected(self):
        rows = [json.dumps(dict(key=[a, "r2", "q"], arm=a, variant="r2", question_id="q",
                                status="passed", test="inc-surround", fingerprint="fp", support="R2"))
                for a in worker.ARMS]
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"answers.jsonl"
            def read_lines(recs):
                file.write_text("\n".join(recs)+"\n")
                return list(check.ordered_rows(file, ["q"], "R2", "fp"))
            self.assertEqual(len(read_lines(rows)[0][1]), 10)
            for bad in (rows[:-1], rows[::-1], rows+rows[:1], rows[:1]+rows[:-1]):
                with self.assertRaises(ValueError):
                    read_lines(bad)


if __name__ == "__main__":
    unittest.main()
