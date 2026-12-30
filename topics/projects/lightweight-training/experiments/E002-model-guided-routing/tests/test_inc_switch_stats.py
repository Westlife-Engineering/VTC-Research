"""CPU-only J10 algebra and alignment tests, independent of model files."""
from itertools import permutations, product
import unittest

import numpy as np

from e002 import inc_switch_stats as st


class SwitchStats(unittest.TestCase):
    def test_path_against_all_orders(self):
        rng = np.random.default_rng(31)
        for factors in ("MGC","SRGC"):
            width = 2**len(factors)
            y = rng.integers(0,2,(97,width))
            actual = st.edges(y, factors)
            expected = {k:[] for k in factors}
            for order in permutations(factors):
                at = [0]*len(factors)
                prev = y[:,0]
                for name in order:
                    at[factors.index(name)] = 1
                    nxt = y.reshape((len(y),)+(2,)*len(factors))[(slice(None),*at)]
                    expected[name].append(nxt-prev)
                    prev = nxt
            for k in factors:
                np.testing.assert_allclose(actual[k][1], np.mean(expected[k], axis=0))
            with self.assertRaises(ValueError):
                st.edges(y*2, factors)

    def test_unchanged_endpoints_still_count(self):
        # Alarm iff S=1 and R=0. Both endpoints are No. The signed terms cancel.
        y = np.array([[s==1 and r==0 for s,r,g,c in product(range(2), repeat=4)]]*2)
        out = []
        terms = st.effects({}, y, "SRGC", np.array([0,1]), np.array([[1,1],[2,0],[0,2]]),
                           {"all": np.ones(2, dtype=bool)}, out)
        for k,sign in (("S",1),("R",-1)):
            self.assertTrue(np.all(terms[k][1] == sign*.5))
            row = next(r for r in out if r["C"]=="both" and r["factor"]==k and not r["reference"])
            self.assertEqual((row["estimate"],row["net"],row["same_abs_path"]), (.5,sign*.5,1.))
        self.assertEqual(sum(r["factor"]=="C" and r["C"]!="both" for r in out), 0)
        self.assertTrue(all(r["estimate"]==0 for r in out if r["factor"]=="S" and r["reference"]=="R"))

    def test_calibration_moves_early_exit_and_threshold(self):
        m = np.array([[1.,3.,4.,7.]])
        g = np.array([[4.,5.]])
        packet = np.array([[[0.,4.,1.,2.,4.,1.,4.], [1.,2.,2.,1.,5.,2.,6.]]])
        z,call = st.combine(m,g,packet)
        np.testing.assert_array_equal(call, [[[True,False],[True,True]]])
        for a,b,c in product(range(4), range(2), range(2)):
            u,v,sd,t,_,_,_ = packet[0,c]
            self.assertEqual(z[0,a,b,c], (m[0,a]-u)/sd+(g[0,b]-v)/t)
        self.assertFalse((z > packet[:,None,None,:,5])[0,0,0,0])
        with self.assertRaises(ValueError):
            st.combine(m,g*np.nan,packet)

    def test_nonoverlap_and_wrong_diagonal(self):
        data = {("i","V",s,r):dict(m=m,overlap=12) for (s,r),m in
                zip(product(st.SUPPORTS,repeat=2),[1.,2.,1.,2.])}
        m,_ = st.crossed(["i"], data, "V", np.array([[1.,2.]]))
        np.testing.assert_array_equal(st.contrasts(m)["S"], [0.])
        with self.assertRaises(ValueError):
            st.crossed(["i"], data, "V", np.array([[2.,1.]]))
        data["i","V","R1","R2"]["m"] = -4.
        with self.assertRaises(ValueError):
            st.crossed(["i"], data, "V", np.array([[1.,2.]]))
        data["i","V","R1","R2"]["overlap"] = 7
        with self.assertRaises(ValueError):
            st.crossed(["i"], data, "V", np.array([[1.,2.]]))

    def test_camera_margins_precede_pooling(self):
        ep = np.array([[0,1],[0,1],[1,0],[1,0]], dtype=bool)
        out = []
        st.cameras(dict(arm=st.CORE), dict(V=ep,N=ep[:,::-1]), np.array(["toy"]*4),
                   np.array(["C1","C1","C2","C2"]), np.array(["QS"]*4),
                   {k:np.zeros(4) for k in st.ROLES},out)
        row = next(r for r in out if r["subset"]=="all" and r["role"]=="V" and r["product"]=="*")
        self.assertEqual((row["R1"],row["R2"],row["both"],row["either"]), (2,2,0,4))
        self.assertEqual((row["expected_both"],row["max_both"],row["opposite_shift"]), (0,0,2))
        self.assertFalse(any(r["role"]=="N" and "QS" in r["subset"] for r in out))

    def test_raw_difference_in_differences(self):
        effects = st.contrasts(np.array([[1.,2.,4.,9.]]))
        self.assertEqual([effects[k][0] for k in ("S","R","SR","diagonal")], [5.,3.,4.,8.])

    def test_interval_on_subset(self):
        d = np.array([[1,1,1],[1,2,0],[0,0,3]])
        ci = st.interval(np.array([0.,1.,1.]), np.array([0,1,1]), d)
        self.assertEqual(ci["draws"],2)
        np.testing.assert_allclose([ci["lo"],ci["hi"]], np.quantile([2/3,4/5],[.025,.975]))
        self.assertEqual(st.interval(np.array([1.]), np.array([2]), d)["draws"],0)

    def test_cascade_matches_strict_frozen_gate(self):
        packet = np.array([[[0.,0.,1.,1.,2.,1.,3.]]*2])
        m,g = np.array([[2.,1.]]),np.array([[0.,2.]])
        scores, actual = {}, {}
        for s,v,active in (("R1",2,0),("R2",3,1)):
            scores["i",s,st.CORE] = dict(v=v,t10=1,t5=3,hit10=1,hit5=0)
            actual["i",s,"visible"] = dict(binary_call=active,early=1-active,
                full10=1,lost10=1-active,original_t10=active,full5=0,lost5=0,original_t5=0)
        z,call = st.combine(m,g,packet)
        args = (["i"],"V",st.CORE,scores,actual,z,call,packet)
        st.endpoint_check(*args)
        actual["i","R1","visible"]["original_t10"] = 1
        with self.assertRaises(ValueError):
            st.endpoint_check(*args)


if __name__ == "__main__":
    unittest.main()
