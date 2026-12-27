"""R47 synthetic CPU checks, with a scalar list reconstruction of both parent sequences."""
from __future__ import annotations

import hashlib
import json
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

import anchor_cross as ac


IMAGE = "abcdef01"*8


def order_by(value):
    return sorted(range(576), key=lambda j: (-float(value[j]), j))


def oracle(a, z, image):
    rank, priority = order_by(a), order_by(z)
    peaks = priority[:2]
    shifted = [None]*576
    for j, cell in enumerate(priority):
        shifted[cell] = a[rank[j]]
    s, t = rank[:192], order_by(shifted)[:192]

    def locked(parent):
        result = parent.copy()
        for peak in peaks:
            if peak not in result:
                result.remove(next(i for i in reversed(result) if i not in peaks))
                result.append(peak)
        return result

    def d(i):
        return min((i//24-k//24)**2 + (i%24-k%24)**2 for k in peaks)

    x, y = locked(s), locked(t)
    shared = set(x) & set(y)
    p, q = [sorted(set(v)-shared, key=lambda j: (d(j), j)) for v in (x, y)]
    m = len(p)
    movable = [j for j in range(m) if not (m%2 and j == m//2)]
    rng = np.random.default_rng(int(hashlib.sha256(("42|R47|"+image).encode()).hexdigest(), 16))
    blind = set(rng.permutation(movable)[:m//2])
    result = {ac.CHECK_S:s, ac.CHECK_T:t, ac.LOCK_A:x, ac.LOCK_Z:y}
    for arm, use_z in ((ac.LOCAL, set(range(m//2))), (ac.REMOTE, set(range(m-m//2, m))),
                       (ac.BLIND, blind)):
        selected = shared | {q[j] if j in use_z else p[j] for j in range(m)}
        result[arm] = peaks + [i for i in rank if i in selected and i not in peaks]
    return result, peaks, p, q, d


def fields(m):
    a = np.linspace(2., 0., 576, dtype=np.float32)
    top = list(range(192-m)) + list(range(192, 192+m))
    z = np.zeros(576, dtype=np.float64)
    z[top] = np.arange(192, 0, -1)
    return a, z


class AnchorCross(unittest.TestCase):
    def check_case(self, a, z, image=IMAGE):
        expected, peaks, p, q, d = oracle(a, z, image)
        before = a.copy(), z.copy()
        traces = {}
        for arm in ac.ALL:
            actual, meta = ac.select(a, z, image, arm)
            self.assertEqual(actual.dtype, np.int64)
            self.assertEqual(actual.tolist(), expected[arm])
            self.assertEqual(tuple(meta), ac.TRACE)
            self.assertEqual(meta["anchors"], peaks)
            self.assertEqual(meta["m"], len(p))
            self.assertEqual(meta["shared"]+len(p), 192)
            for side, exclusive, original in (("a", p, ac.CHECK_S), ("z", q, ac.CHECK_T)):
                counts = [d(i) for i in exclusive if i in expected[arm]]
                self.assertEqual(meta["added_"+side], len(set(peaks)-set(expected[original])))
                self.assertEqual(meta["take_"+side], len(counts))
                self.assertEqual(meta["d2_sum_"+side], sum(counts))
                self.assertEqual(meta["d2_mean_"+side], sum(counts)/len(counts) if counts else None)
            for name, base in (("s", ac.CHECK_S), ("t", ac.CHECK_T),
                               ("lock_a", ac.LOCK_A), ("lock_z", ac.LOCK_Z)):
                self.assertEqual(meta["changed_vs_"+name], len(set(expected[arm])-set(expected[base])))
            self.assertEqual(meta["d2_delta"], sum(map(d, actual.tolist()))-sum(map(d, expected[ac.LOCK_A])))
            self.assertEqual(meta["pairs_sha"], hashlib.sha256(np.array(list(zip(p,q)), dtype="<i8").tobytes()).hexdigest())
            json.dumps(meta, allow_nan=False)
            traces[arm] = meta
        for arm in (ac.LOCAL, ac.REMOTE, ac.BLIND):
            self.assertEqual(traces[arm]["take_z"], len(p)//2)
            self.assertEqual(traces[arm]["take_a"], (len(p)+1)//2)
            if len(p)%2:
                self.assertIn(p[len(p)//2], expected[arm])
                self.assertNotIn(q[len(q)//2], expected[arm])
        self.assertLessEqual(traces[ac.LOCAL]["d2_sum_z"], traces[ac.BLIND]["d2_sum_z"])
        self.assertLessEqual(traces[ac.BLIND]["d2_sum_z"], traces[ac.REMOTE]["d2_sum_z"])
        np.testing.assert_array_equal(a, before[0])
        np.testing.assert_array_equal(z, before[1])

    def test_counts_even_odd_and_empty(self):
        for m in (0, 1, 2, 3, 17, 76, 189, 190):
            with self.subTest(m=m):
                a, z = fields(m)
                self.assertEqual(ac.pool(a, z, IMAGE).meta["m"], m)
                self.check_case(a, z)

    def test_raw_peaks_can_be_lost_in_both_parents(self):
        a = np.zeros(576, np.float32)
        z = np.zeros(576, np.float64)
        z[[574, 575]] = 3.
        self.check_case(a, z)
        for arm in ac.CONTROLS:
            np.testing.assert_array_equal(ac.select(a,z,IMAGE,arm)[0], np.arange(192))
        for arm in (ac.LOCK_A, ac.LOCK_Z):
            order, meta = ac.select(a, z, IMAGE, arm)
            np.testing.assert_array_equal(order, np.r_[np.arange(190),574,575])
            self.assertEqual((meta["added_a"],meta["added_z"]), (2,2))
        for arm in (ac.LOCAL, ac.REMOTE, ac.BLIND):
            np.testing.assert_array_equal(ac.select(a,z,IMAGE,arm)[0][:2], [574,575])
        # The retained lowest-priority parent row is itself a peak.
        z[191] = 5.
        self.check_case(a, z)
        order, _ = ac.select(a,z,IMAGE,ac.LOCK_A)
        np.testing.assert_array_equal(order[-2:], [191,574])

    def test_ties_and_blind_seed(self):
        rng = np.random.default_rng(7)
        for levels in (2, 7, 512):
            a = rng.integers(0,levels,576).astype(np.float32)/np.float32(levels)
            z = rng.integers(-levels,levels,576).astype(np.float64)
            self.check_case(a, z)
        a, z = fields(95)
        for arm in ac.ARMS:
            first, t = ac.select(a, z, IMAGE, arm)
            second, v = ac.select(a, z, IMAGE[:-1]+"2", arm)
            self.assertEqual(t["pairs_sha"], v["pairs_sha"])
            self.assertEqual(np.array_equal(first, second), arm != ac.BLIND)

    def test_contract(self):
        a, z = fields(3)
        for x, y, image in ((a[:-1],z,IMAGE), (a.astype(float),z,IMAGE), (a,z.astype(np.float32),IMAGE),
                            (a,np.full(576,np.inf),IMAGE), (np.full_like(a,np.nan),z,IMAGE),
                            (a,z,"a"*63), (a,z,"z"*64)):
            with self.assertRaises(ValueError):
                ac.select(x,y,image,ac.LOCAL)
        with self.assertRaises(KeyError):
            ac.select(a,z,IMAGE,"unknown")

    def test_worker_no_gram_on_high_and_shared_lf(self):
        a, z = fields(15)
        field = np.stack([a]*4)
        witness = NS(_fit=Mock(return_value=({"layers":"fit"}, 0)), NO_MEAN="gate", JOINT="J",
                     needs=lambda a: ((),()), bg=NS(old=NS(LOW_FIXED="LF", standardize=lambda *args: np.tile(z,(1,4,1)))))
        low = np.arange(192)
        greedy = Mock(return_value=(low, dict(action="LF", x=None, steps=192, tracks={"LF":192})))
        helpers = {"live_cuts":witness, "runio":NS(sha_tensor=lambda x:IMAGE),
                   "route_arms":NS(greedy=greedy, row_signature=ac._sha)}
        with patch.dict(sys.modules, helpers):
            f = NS(maps=field, bank=object(), p=NS(query=object()))
            witness.classify = Mock(return_value=("H","J",{"gate_value":2.}))
            for arm in ac.ARMS:
                order, info = ac.pick(f, arm)
                expected, trace = ac.select(a, z, IMAGE, arm)
                np.testing.assert_array_equal(order, expected)
                self.assertEqual(info["steps"], 0)
                self.assertNotIn("gram_sha", info)
                self.assertEqual({k:info[k] for k in ac.TRACE}, trace)
            witness.classify.assert_called_once()
            greedy.assert_not_called()
            f = NS(maps=field, bank=object(), gram=np.eye(576, dtype=np.float32))
            witness.classify = Mock(return_value=("L","LF",{"gate_value":0.}))
            for arm in ac.ALL:
                order, info = ac.pick(f, arm)
                np.testing.assert_array_equal(order, low)
                self.assertEqual(info["steps"], 192)
                self.assertFalse(set(ac.TRACE) & set(info))
            witness.classify.assert_called_once()
            greedy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
