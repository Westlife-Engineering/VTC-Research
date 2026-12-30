"""CPU tests for native query permutations and exact coordinate preservation."""
import unittest

import torch

from e002 import inc_order as order
from e002.lm import Packed


class Permutations(unittest.TestCase):
    def test_stable_groups_and_inverted_edges(self):
        ranking = torch.randperm(576, generator=torch.Generator().manual_seed(7))[:72].tolist()
        result = order.permutations(ranking, "synthetic")
        self.assertEqual(list(result), list(order.MODES))
        self.assertEqual(order.permutations(ranking, "synthetic"), result)
        self.assertEqual(result["raster"], list(range(72)))
        for kind in ("top", "random"):
            a, b = (result[kind+"-"+x] for x in ("first", "last"))
            self.assertEqual(a[:24], sorted(a[:24]))
            self.assertEqual(a[24:], sorted(a[24:]))
            self.assertEqual(a[:24], b[48:])
            self.assertEqual(a[24:], b[:48])
            if kind == "top":
                self.assertEqual([sorted(ranking)[i] for i in a[:24]], sorted(ranking[:24]))
            flips = sum((a.index(i)-a.index(j))*(b.index(i)-b.index(j)) < 0
                        for i in range(72) for j in range(i))
            self.assertEqual(flips, 1152)

    def test_invalid_sets(self):
        for ranking in ([0]*72, list(range(71)), [*range(71), 576]):
            with self.assertRaises(ValueError):
                order.permutations(ranking, "synthetic")

    def test_actual_values_pos_and_absolute_indexes(self):
        emb = torch.arange(200).view(1,100,2)
        pos = torch.arange(300).view(3,1,100)
        base = Packed(emb, pos, torch.arange(1,17), torch.arange(18,90), torch.tensor([94]),
                      torch.tensor([95]), 99, [torch.arange(16), torch.arange(72)+593], torch.tensor([1]), None)
        with self.assertRaises(ValueError):
            order.reorder(base, [0]*72)
        for perm in order.permutations(list(range(71,-1,-1)), "synthetic").values():
            out = order.reorder(base, perm)
            indices = list(range(18)) + [i+18 for i in perm] + list(range(90,100))
            self.assertTrue(torch.equal(out.embeds, emb[:, indices]))
            self.assertTrue(torch.equal(out.pos, pos[:, :, indices]))
            self.assertEqual(out.index[1].tolist(), [593+i for i in perm])
            self.assertTrue(torch.equal(out.query_rows, base.query_rows))
            self.assertTrue(torch.equal(order.reorder(out, torch.argsort(torch.tensor(perm)).tolist()).embeds, emb))


class CPUAudit(unittest.TestCase):
    def test_effects(self):
        from e002 import inc_order_check as audit

        delta = audit.effects(dict(zip(order.MODES, [3, 7, 2, 6, 4])))
        self.assertEqual((delta["top"], delta["random"], delta["top_minus_random"]), (5, 2, 3))
        self.assertEqual((delta["top_first_minus_raster"], delta["top_last_minus_raster"]), (4, -1))

    def test_toy_qwen_order_records(self):
        import json
        from pathlib import Path
        from unittest.mock import patch

        from e002 import inc_order_check as audit
        from e002.config import QWEN_DIR
        from e002.main_table import answer_record, grid
        from tests.toy_hosts import ToyHost

        if not QWEN_DIR.exists():
            self.skipTest("local tokenizer unavailable")
        host = ToyHost()
        lm = host.lm
        q = dict(body="Does this image show a defective product or surface? Answer yes or no only.",
                 max_new_tokens=32, question_id="view::binary", view_id="view", pair_id="pair", product="toy",
                 camera="C2", role="visible", kind="binary", small_batch=True, defect_code="HS", area_bin="tiny",
                 truth_letter="Yes", truth_semantic="Yes")
        x = dict(z=torch.randn(576, 32).to(torch.bfloat16), dev=torch.rand(8,576),
                 support_view_id="ref", support="R1", view_id="view", taps=order.TAPS)
        ref = torch.randn(576,32).to(torch.bfloat16)
        full = lm.ids_for(lm.template(q["body"]), [576,576])
        pos = lm.positions(full, grid(host.device))
        for selector in ("q16", "q24"):
            inp = order.inc_routes.route(selector+".pool", x, ref, "test")
            inp[-1].update(support="R1", support_view_id="ref", source_hash="sha")
            rank = order.signals.topk_stable(x["dev"][order.TAPS.index(int(selector[1:]))],72)
            base = order.inc_native.assemble(host, q, full, pos, inp)
            records = {}
            for mode, perm in order.permutations(rank, "test").items():
                packed = order.reorder(base, perm)
                sel = order.selection(inp, packed, full, perm, rank, Path("fake"), q["question_id"], mode)
                with patch("torch.cuda.synchronize", lambda: None):
                    row = answer_record(lm, packed, q, sel, "base", "R1")
                name = order.arm(selector, mode)
                row.update(arm=name, key=[name, "base", q["question_id"]], status="passed", replay=mode == "raster",
                           test="inc-order")
                records[mode] = json.loads(json.dumps(row))
            parent = dict(records["raster"], key=[order.SELECTORS[selector], "base", q["question_id"]])
            args = records, parent, q, selector, "test", "ref", (Path("fake"), "sha", x)
            audit.validate_group(*args)
            records["top-first"]["selection"]["query_positions"][2][3] += 1
            with self.assertRaisesRegex(ValueError, "M-RoPE"):
                audit.validate_group(*args)
