"""Negative and positive K8 controls."""
from itertools import permutations
import unittest

import numpy as np

from e002 import inc_region_stats as stats
from e002.inc_region_check import verify_mix


class RegionCheck(unittest.TestCase):
    def test_wrong_group_rejected(self):
        def src(c):
            return dict(view_id=c,selected=c*64,groups=[c*63+n for n in "012"])
        live,donor = src("a"),src("b")
        evidence = dict(own=live,donor=donor,dose=[[.2,.3,.1]]*3,
                        groups=[live["groups"][0],*donor["groups"][1:]])
        sel = dict(row_hashes=["","","c"*64],embeds_sha256="d"*64)
        verify_mix(evidence,"100",{},sel)
        with self.assertRaisesRegex(ValueError,"group mismatch"):
            verify_mix(evidence,"010",{},sel)
        evidence["dose"][0][1] = 0.
        with self.assertRaisesRegex(ValueError,"distance"):
            verify_mix(evidence,"100",{},sel)

    def test_null_and_repeated_labels(self):
        raw = np.random.default_rng(5).normal(size=(4,2,2,8,5))
        y = np.array([0,2,2,3])
        peers = np.tile(y,(4,1))
        observed,null,adjusted = stats.corrected(raw,y,peers)
        expected = np.array([[r[:,0,c,:]-r[:,1,c,:] for c,r in zip(perm,raw)]
                             for perm in permutations(y)])
        self.assertEqual(len(expected),24)
        np.testing.assert_allclose(expected[0],observed)
        np.testing.assert_allclose(expected.mean(0),null)
        np.testing.assert_allclose(expected[0]-expected.mean(0),adjusted)
        # Identical per-item class bias can favor a frequent target.
        bias = np.broadcast_to(raw[:1],raw.shape)
        self.assertTrue(np.allclose(stats.corrected(bias,y,peers)[2].sum(0),0))

    def test_strict_net_and_score(self):
        z = np.zeros((2,8))
        z[0,:2],z[1,:2] = [1,.5],[-1,.5]
        actual = np.array([stats.CODES[0],stats.NONE])
        contrast = stats.signed(z,actual)
        np.testing.assert_allclose(contrast[0],[2,7,7,1,1])
        np.testing.assert_allclose(stats.signed(z[::-1],actual[::-1]),-contrast)
        np.testing.assert_allclose(stats.signed(z+np.array([5.,-3.])[:,None],actual),contrast)
        z[0,0] = .1
        np.testing.assert_allclose(stats.signed(z,actual)[0],[1.1,6,0,0,1])
        z[0,0] = 0.
        self.assertEqual(stats.signed(z,actual)[0,1],0)

    def test_menus_and_axes(self):
        z = np.zeros((4,2,2,2,8))
        z[1,1,0,0,0] = 5.
        actual = np.full(z.shape[:-1],stats.NONE,dtype="U24")
        actual[1,1,0,0] = stats.CODES[0]
        y = np.array([1,0,2,3])
        columns = stats.components(stats.signed(z,actual),y,np.tile(y,(4,1)),
                                   np.zeros((*z.shape[:-1],5)))
        self.assertEqual(columns["response"][1,1],.75)
        self.assertAlmostEqual(columns["f"][1,1],5-(5-15/7)/4)
        self.assertEqual(columns["response_N"].sum(),0.)
        self.assertEqual(columns["response_V"].sum(),1.)
        self.assertEqual(columns["net"][1,1],0.)  # initial ties are not crossings
        rows = list(stats.transitions([dict(count=2)]*4,z,actual,y))
        self.assertEqual(sum(r["gained"] for r in rows if r["role"]=="V" and r["menu"]=="shift"),2)
        self.assertEqual(sum(r["gained"] for r in rows if r["menu"]=="both"),0)

    def test_subset_denominator(self):
        inv = np.array([0,0,1,2])
        draws = np.array([[1,1,1],[1,2,0],[0,0,3],[2,1,0]])
        y = np.array([[.2],[.8],[.4],[11.]])
        value,lo,hi,n = stats.aggregate(y,np.array([True,True,True,False]),inv,draws)
        self.assertEqual(n,2)
        self.assertAlmostEqual(value[0],1.4/3)
        self.assertTrue(lo[0]<value[0]<hi[0])
