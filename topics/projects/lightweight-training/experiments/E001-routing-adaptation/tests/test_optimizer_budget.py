import unittest

from lt.optimizer_budget import ARCHES, estimate, windows


def runs():
    return [dict(arch=a, mode=m, label=a+m, trainable=100, ce=[0.75], cache_hits=6144,
                 cache_writes=int(a=="m512" and m=="original"),
                 seconds=1200 if a=="m512" and m=="original" else 1000,
                 step0_bytes=400, saved_bytes=1200)
            for a in ARCHES for m in ("warm", "original", "repeat")]


class Budget(unittest.TestCase):
    def test_costs_exclude_partial_cache_and_repeated_prefix(self):
        b = estimate(runs())
        self.assertEqual((b["seconds"], b["train_labels"], b["updates"]), (8000, 73728, 3072))
        self.assertEqual(b["checkpoint_bytes"]["4"], 8*(400+4*1200))
        self.assertEqual((b["select_presentations"], b["recheck_extra_cap"]), (13824, 4608))

    def test_bad_receipts(self):
        rows = runs()
        for key, value in (("ce",[0.25]), ("cache_writes",1), ("arch","m512")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                estimate([rows[0], dict(rows[1], **{key:value}), *rows[2:]])

    def test_online_ce(self):
        u = [dict(step=i+1, lr=1e-4, ce=i//96) for i in range(384)]
        self.assertEqual(windows(u,384), [0.,1.,2.,3.])
        for key, value in (("step", 2), ("lr", 2e-4), ("ce", float("nan"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                windows([dict(u[0], **{key:value}), *u[1:]], 384)
