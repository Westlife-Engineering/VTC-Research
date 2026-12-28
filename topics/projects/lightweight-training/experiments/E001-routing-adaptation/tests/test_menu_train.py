"""J1 CPU checks using the locked tune questions and synthetic full-vocabulary scores."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import os
import unittest

import torch
from torch.nn import functional as F

from lt.data import load_rows
from lt.menu_train import SINGLES, second, loss
from lt.objectives import shifted, scales
from lt.score_io import validate_question
from lt.worker import task_ce


def examples(row, same=False):
    first, other = [], []
    for f in SINGLES:
        q = row["questions"][f]
        token_ids = [3, 7, 4, 6, 9, 8, 0, 1, 11][:len(q["letters"])]
        packed = (None, None, token_ids, None)
        first.append((packed, q))
        other.append((packed, second(q, f, same=same)))
    return first, other


class Menus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ["LT_ROOT"])/"manifests/tune.jsonl"
        assert sha256(path.read_bytes()).hexdigest() == "05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d"
        cls.rows = load_rows(path)

    def test_all_tune_presentations(self):
        ids = set()
        for row in self.rows:
            for f in SINGLES:
                q = row["questions"][f]
                same, moved = second(q,f,same=True), second(q,f)
                self.assertEqual(same["prompt"], q["prompt"])
                self.assertEqual(moved["question_id"], shifted(q)["question_id"])
                for alt in (same,moved):
                    validate_question(row,f,alt)
                    self.assertEqual(alt["parent_question_id"],q["question_id"])
                    self.assertEqual(alt["semantic_answer"],q["semantic_answer"])
                    self.assertEqual(alt,second(q,f,same=alt is same))
                    self.assertIsNot(alt["letters"],q["letters"])
                for letter in q["letters"]:
                    self.assertNotEqual(moved["option_ids"][letter],q["option_ids"][letter])
                ids.update(x["question_id"] for x in (q,same,moved))
        self.assertEqual(len(ids),3456)

    def test_same_task_and_gradients(self):
        first, other = examples(self.rows[0],same=True)
        v = torch.randn(3,16,dtype=torch.double,requires_grad=True)
        expected = task_ce(v,first).mean()
        got, extra = loss(torch.cat((v,v)),first,other,"same")
        self.assertEqual(float(extra),0.)
        torch.testing.assert_close(got,expected)
        torch.testing.assert_close(torch.autograd.grad(got,v)[0],torch.autograd.grad(expected,v)[0])

    def test_alignment_direction(self):
        first, other = examples(self.rows[0])
        z = torch.arange(48,dtype=torch.double).view(3,16)
        y = z.clone()
        for j, (pack, _) in enumerate(first):
            slots = pack[2]
            y[j,slots] = z[j,slots].roll(-1)
        for b, zero, nonzero in ((y,"semantic","letter"),(z,"letter","semantic")):
            x = torch.cat((z,b))
            ce,penalty = loss(x,first,other,zero)
            torch.testing.assert_close(ce,task_ce(x,first+other).mean())
            self.assertEqual(float(penalty),0.)
            self.assertGreater(float(loss(x,first,other,nonzero)[1]),0.)
            self.assertEqual(float(loss(x,first,other,"rotate")[1]),0.)

    def test_symmetric_kl_and_gradient(self):
        first, other = examples(self.rows[2])
        x = torch.randn(6,16,dtype=torch.double,requires_grad=True)
        for mode in ("semantic","letter"):
            ce,p = loss(x,first,other,mode)
            terms = []
            for i, (pack, _) in enumerate(first):
                logp = x[i,pack[2]].log_softmax(0)
                logq = x[i+3,pack[2]].log_softmax(0)
                if mode == "semantic":
                    logq = logq.roll(1)
                terms += [F.kl_div(a,b,log_target=True,reduction="sum") for a,b in ((logp,logq),(logq,logp))]
            expected = torch.stack(terms).mean()
            torch.testing.assert_close(p,expected)
            grad = torch.autograd.grad(p,x)[0]
            torch.testing.assert_close(grad,torch.autograd.grad(expected,x)[0])
            self.assertTrue((grad.norm(dim=1)>0).all())
            self.assertTrue((grad[:,15]==0).all())
            self.assertTrue(torch.isfinite(ce))

    def test_extreme_and_probe(self):
        first, other = examples(self.rows[-1])
        vals = (torch.arange(96).reshape(6,16)*100).to(torch.bfloat16).requires_grad_()
        ce,p = loss(vals,first,other,"semantic")
        self.assertEqual(p.dtype,torch.float32)
        (ce+p).backward()
        self.assertTrue(torch.isfinite(vals.grad).all())
        history = [{"norms":{"task":2., "semantic":4., "letter":8.}}]*3
        for mode,w in (("semantic",.125), ("letter",.0625)):
            self.assertAlmostEqual(scales(history,.25,(mode,))["all_weights"][mode],w)

    def test_malformed_pairs(self):
        first, other = examples(self.rows[0])
        x = torch.zeros(6,16)
        for bad in (first, other[::-1], other[:2], examples(self.rows[1])[1]):
            with self.assertRaises(ValueError):
                loss(x,first,bad,"semantic")
        wrong = deepcopy(other)
        wrong[1][1]["target"] = -1
        with self.assertRaises(ValueError):
            loss(x,first,wrong,"rotate")
        with self.assertRaises(ValueError):
            loss(x[:5],first,other,"semantic")
        with self.assertRaises(ValueError):
            loss(x,first,other,"same")
        with self.assertRaises(ValueError):
            second(first[1][1],"loc")


if __name__ == "__main__":
    unittest.main()
