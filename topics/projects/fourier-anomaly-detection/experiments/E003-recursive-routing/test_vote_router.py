"""D74 row bindings, full R71 identity witness and synthetic CPU LF/J execution."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

from frontend import P61, fit
from test_direction_router import plans, output
from vote_bank import choose
import vote_router as r
import vote_verify as v


def material(n):
    raw = torch.randn((n*576, 17), generator=torch.Generator().manual_seed(n)).bfloat16()
    raw[1] = raw[0]
    ids, prior, old, small = plans(raw)
    for method, (entry, short) in small.items():
        entry["raw_bytes"] = short.nbytes
    book = {k: old[k] for k in ("stamp", "merger_sha", "ordered_id_hash", "n")}
    votes = np.arange(len(raw)) % 7
    book["methods"] = {}
    for name, pos in choose(votes, ids, 576, r.BUDGET).items():
        sub = raw.index_select(0, torch.from_numpy(pos))
        owners = np.bincount(pos//576, minlength=n)
        metrics = dict(min_quota=int(owners.min()), max_quota=int(owners.max()),
                       hit_images=int(np.count_nonzero(owners)))
        book["methods"][name] = dict(positions=pos.tolist(), positions_sha=r.row_signature(pos),
                                     merger_sha=r.sha_tensor(sub), raw_bytes=sub.nbytes, metrics=metrics)
    return raw, ids, prior, old, small, book


class TestVote(unittest.TestCase):
    def setUp(self):
        for mod in (r, v):
            p = patch.object(mod, "WIDTH", 17)
            p.start()
            self.addCleanup(p.stop)

    def test_bind(self):
        self.assertEqual(r.needs(r.CHECK), r.dr.needs(r.ANCHOR))
        with self.assertRaises(KeyError):
            r.needs("unregistered")
        for n in (12, 32):
            raw, ids, prior, old, _, book = material(n)
            methods = r.validate(ids, "test", r.sha_tensor(raw), prior, old, book)
            for key in ("vote_quota", "random_quota"):
                self.assertEqual(methods[key]["owners"], [r.BUDGET//n]*n)
            for key in ("positions", "positions_sha", "raw_bytes"):
                bad = deepcopy(book)
                bad["methods"]["vote"][key] = []
                with self.subTest(key=key), self.assertRaises(AssertionError):
                    r.validate(ids, "test", r.sha_tensor(raw), prior, old, bad)
            bad = deepcopy(book)
            bad["methods"]["random"] = deepcopy(book["methods"]["vote"])
            with self.assertRaises(AssertionError):
                r.validate(ids, "test", r.sha_tensor(raw), prior, old, bad)
            corrupted = deepcopy(methods)
            corrupted["vote"]["merger_sha"] = "0"*64
            with self.assertRaises(AssertionError):
                r._subset(NS(raw={"merger": raw}, _r74_plan=(corrupted, {})), "vote")

    def test_partial_positions(self):
        # Select only even rows of the first image. A whole-image membership
        # test would incorrectly count all ten slots in every query.
        full = np.tile(np.arange(10), (576, 1))
        pos = np.arange(0, 576, 2)
        kept = np.arange(192)
        original, d = r.overlap(full, full, pos, 12, np.zeros(576), kept, kept)
        self.assertTrue(np.array_equal(original[0], np.arange(0, 20, 2)))
        self.assertEqual(d["slots_same"], d["slots_present"])
        self.assertEqual(d["slots_same"], 5*576)
        self.assertEqual(d["first_same"], 576)
        self.assertEqual(d["overlap_hist"][5], 576)

    def test_physical(self):
        raw, ids, prior, old, small, book = material(12)
        methods = r.validate(ids, "test", r.sha_tensor(raw), prior, old, book)
        rng = np.random.default_rng(68)
        normal = rng.random((12, 4, 576), dtype=np.float32)
        product = NS(normal=normal, n=12, stats={P61: fit(normal)}, raw={"merger": raw},
                     _r74_plan=(methods, {}))
        q = torch.nn.functional.normalize(torch.randn((576, 17), generator=torch.Generator().manual_seed(77)))
        support = r.dr.lp.unit_rows(raw)
        ix = r.dr.lp.neighbors(q, support, verify=True)
        residual = r.dr.lp._residual_gram(q, support, ix).numpy()
        for low in (False, True):
            maps = rng.random((4, 576), dtype=np.float32)*.1
            if not low:
                maps[:, :4] += 1.2
            f = NS(p=NS(query=q), bank=product, query=q, maps=maps, gram=(q@q.T).numpy(),
                   normal=support, residual=residual, indices=ix, saved={})
            base = r.dr.lp.original(f, 192)
            parent = output(r.PARENT, base["order"], base["common"])
            self.assertEqual(parent["branch"], "L" if low else "H")
            with patch.object(r.dr, "_subset", side_effect=lambda p, mode: small[mode]):
                identity = output(r.ANCHOR, *r.dr.pick(f, r.ANCHOR))
                random = output(v.RANDOM, *r.dr.pick(f, v.RANDOM))
            with patch.object(r.dr.lp, "neighbors", wraps=r.dr.lp.neighbors) as search:
                group = {a: output(a, *r.pick(f, a)) for a in r.ALL}
                self.assertEqual(search.call_count, 6 if low else 0)
                if low:
                    self.assertTrue(all(call.args[1].shape[0] == r.BUDGET for call in search.call_args_list[1:]))
            self.assertEqual(v.check(group, parent, identity, random, methods), low)
            if low:
                self.assertEqual(set(product._r74_plan[1]), set(r.RULE.values()))
                self.assertEqual(group[r.CHECK]["diagnostic"], identity["diagnostic"])
                self.assertTrue(any(group[a]["short_nn"] != identity["short_nn"] for a in r.ARMS))
                for key in ("positions_sha", "subset_sha", "original_sha"):
                    bad = deepcopy(group)
                    bad[r.ARMS[1]][key] = "drift"
                    with self.subTest(key=key), self.assertRaises(AssertionError):
                        v.check(bad, parent, identity, random, methods)
                bad = deepcopy(group)
                bad[r.CHECK]["short_nn"] = "0"*64
                with self.assertRaises(AssertionError):
                    v.check(bad, parent, identity, random, methods)
                # The full-run shape has cached full nn. Short searches are still compulsory.
                del f._r74
                f.saved["nn"] = ix
                with patch.object(r.dr.lp, "neighbors", wraps=r.dr.lp.neighbors) as search:
                    again = {a: output(a, *r.pick(f, a)) for a in r.ARMS}
                    self.assertEqual(search.call_count, len(r.ARMS))
                    self.assertEqual(again, {a: group[a] for a in r.ARMS})
                    self.assertTrue(v.check(again, parent, identity, random, methods))
            else:
                self.assertFalse(product._r74_plan[1])
                group[r.CHECK]["positions_sha"] = "not allowed"
                with self.assertRaises(AssertionError):
                    v.check(group, parent, identity, random, methods)


if __name__ == "__main__":
    unittest.main()
