"""R71 synthetic CPU tests. No model, production bank or decisions."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import direction_router as r
import direction_verify as v
from frontend import P61, fit
from arm_checks import VISUAL, EVIDENCE


def plans(raw):
    n = len(raw)//576
    ids = [f"support-{i}" for i in range(n)]
    seed = int(r.digest([42, ids]), 16)
    rng = np.random.Generator(np.random.PCG64(seed))
    methods, small = {}, {}
    for key in r.METHODS:
        order = rng.permutation(n).tolist()
        idx = sorted(order[:8])
        sub = raw.view(n, 576, -1)[idx].flatten(0, 1).contiguous()
        item = dict(order=order, indices=idx, ids_sha=r.digest([ids[i] for i in idx]),
                    merger_sha=r.sha_tensor(sub), positions_sha=r.sha_tensor(r.positions(n, idx)))
        methods[key] = item
        small[key] = item, sub
    plan = dict(n=n, ordered_id_hash=r.digest(ids), stamp="test", merger_sha=r.sha_tensor(raw), methods=methods)
    prior = dict(n=n, ordered_id_hash=plan["ordered_id_hash"],
                 methods={k: dict(order=methods[k]["order"]) for k in ("random", "cover")})
    return ids, prior, plan, small


def output(a, order, info):
    row = dict.fromkeys((*VISUAL, *EVIDENCE), 1)
    row.update(arm=a, readout_arm=a, k=192, id="fixture", order=order.tolist(), selected=sorted(order.tolist()),
               defect=None, hit=None, coverage=None, **info)
    return row


class TestDirection(unittest.TestCase):
    def test_identity_and_stamp(self):
        for n in (12, 32):
            raw = torch.arange(n*576).view(-1, 1).bfloat16()
            ids, prior, plan, _ = plans(raw)
            r.validate(ids, "test", r.sha_tensor(raw), prior, plan)
            for key in ("indices", "positions_sha", "ids_sha", "order"):
                broken = deepcopy(plan)
                broken["methods"]["cover"][key] = []
                with self.subTest(key=key), self.assertRaises(AssertionError):
                    r.validate(ids, "test", r.sha_tensor(raw), prior, broken)
            with self.assertRaises(AssertionError):
                r.validate(ids[::-1], "test", r.sha_tensor(raw), prior, plan)

    def test_mean_and_angles(self):
        q = torch.eye(3)
        support = q[0].repeat(10, 1)
        ix = torch.arange(10).repeat(3, 1)
        vec, count = r.directions(q, support, ix)
        self.assertEqual(count, 1)
        self.assertTrue(torch.equal(vec[0], q[0]))
        self.assertTrue(torch.equal(vec @ vec.T, r.lp._residual_gram(q, support, ix)))
        np.testing.assert_allclose(r.errors(q, vec), [0., 1.-2.**-.5, 1.-2.**-.5], atol=1.e-14)
        np.testing.assert_array_equal(r.errors(q, -q), [2., 2., 2.])
        np.testing.assert_array_equal(r.errors(q, q*0), [-1.]*3)

    def test_rank_and_membership(self):
        # Local 0..9 correspond to original 0..4,10..14. Five original slots remain.
        full = np.tile(np.arange(10), (5, 1))
        short = full.copy()
        short[1, :2] = [1, 0]
        original, d = r.overlap(full, short, [0, 2], np.array([0., 1., 2., 0., -1.]),
                                np.array([0, 1]), np.array([1, 2]), cells=5)
        self.assertEqual(original[1].tolist(), [1, 0, 2, 3, 4, 10, 11, 12, 13, 14])
        self.assertEqual((d["slots_present"], d["slots_same"], d["slots_rank"]), (25, 25, 23))
        self.assertEqual((d["first_present"], d["first_same"]), (5, 4))
        self.assertEqual((d["valid"], d["loss_sum"], d["shared"]), (4, 3., 1))
        self.assertEqual([d[p]["loss_sum"] for p in v.PARTS], [1., 0., 2.])
        self.assertEqual(d["overlap_hist"][5], 5)
        short[1, 0] = short[1, 1]
        with self.assertRaises(AssertionError):
            r.overlap(full, short, [0, 2], np.zeros(5), [0], [0], cells=5)

    def test_real_trajectories_and_parent(self):
        gen = torch.Generator().manual_seed(77)
        q = torch.nn.functional.normalize(torch.randn((576, 17), generator=gen))
        raw = torch.randn((12*576, 17), generator=gen).bfloat16()
        raw[2] = raw[0]
        ids, prior, plan, small = plans(raw)
        r.validate(ids, "test", r.sha_tensor(raw), prior, plan)
        rng = np.random.default_rng(68)
        normal = rng.random((12, 4, 576), dtype=np.float32)
        bank = NS(normal=normal, stats={P61: fit(normal)})
        support = r.lp.unit_rows(raw)
        ix = r.lp.neighbors(q, support, verify=True)
        residual = r.lp._residual_gram(q, support, ix).numpy()
        methods = plan["methods"]
        for low in (True, False):
            maps = rng.random((4, 576), dtype=np.float32)*.1
            if not low:
                maps[:, :4] += 1.2
            f = NS(bank=bank, query=q, maps=maps, gram=(q@q.T).numpy(), normal=support,
                   residual=residual, indices=ix, saved={})
            base = r.lp.original(f, 192)
            ref = output(r.PARENT, base["order"], base["common"])
            self.assertEqual(ref["branch"], "L" if low else "H")
            with patch.object(r, "_subset", side_effect=lambda p, mode: small[mode]) as read:
                group = {a: output(a, *r.pick(f, a)) for a in r.ARMS}
                self.assertEqual(read.call_count, 4 if low else 0)
            if low:
                # Run R27's actual random-ten branch with synthetic support and no prototype I/O.
                item, sub = small["random"]
                short = r.lp.unit_rows(sub)
                j = r.lp.neighbors(q, short, verify=True)
                f._r27 = dict(base, audit=False, small=short, indices=j, proof=dict(
                    short_ids=item["indices"], short_nn=r.sha_tensor(j), full_nn=r.sha_tensor(ix)))
            random = output(r.ANCHOR, *r.lp.pick(f, r.ANCHOR))
            self.assertEqual(v.check(group, ref, random, methods), low)
            for a in r.ARMS:
                c = v.counts(group[a], ref, random)
                self.assertEqual((c["images"], c["low"], c["cells"]), (1, int(low), 576 if low else 0))
                self.assertEqual(v.rates(c)["first_match"] is None, not low)
            broken = deepcopy(group)
            broken[r.ARMS[-1]]["original_sha"] = "wrong"
            with self.assertRaises(AssertionError):
                v.check(broken, ref, random, methods)
            if low:
                self.assertGreater(len({tuple(x["order"]) for x in group.values()}), 1)
                for key in ("short_nn", "residual_sha", "short_ids"):
                    bad = dict(random, **{key: "drift"})
                    with self.assertRaises(AssertionError):
                        v.check(group, ref, bad, methods)
                group[r.ARMS[-1]]["diagnostic"]["slots_same"] = -1
                with self.assertRaises(AssertionError):
                    v.check(group, ref, random, methods)
            else:
                group[r.ARMS[1]]["fallback"] = 0
                with self.assertRaises(AssertionError):
                    v.check(group, ref, random, methods)


if __name__ == "__main__":
    unittest.main()
