"""D119. Synthetic cohorts, independent parent kernels, no experiment imports."""
import unittest

import numpy as np

import cascade_exit as ce
import exit_transfer as et
import quantile_route as qr


def toy():
    cal = np.zeros((20,4))
    cal[:,0] = np.arange(20)
    cal[0,1:3] = [-1,4]
    cal[-1,1:3] = [1,-4]
    q = np.array([[0,0,1,-1],[20,0,-1,1],[18,0,0,0],[19,0,0,0],[0,0,5,0]],float)
    return cal,q


class Transfer(unittest.TestCase):
    def test_opposite_early_decisions_and_ties(self):
        cal,q = toy()
        calls,steps,visible,cuts = et.replay(cal,q)
        self.assertEqual(cuts[et.SURV]["cut"],18.)
        self.assertEqual(cuts[et.SURV]["d16_live"],18)
        self.assertEqual(cuts[et.SURV]["d16_upper"],0.)
        self.assertEqual(cuts[et.UNION]["d16_upper"],4.)
        for a in et.CASCADE:
            np.testing.assert_array_equal(calls[a][:20],calls[et.P][:20])
            self.assertEqual(steps[a][18],3)
        np.testing.assert_array_equal(steps[et.SURV][20:],[5,1,3,3,5])
        np.testing.assert_array_equal(steps[et.UNION][20:],[2,4,3,3,5])
        np.testing.assert_array_equal(calls[et.SURV][20:],[1,0,0,1,1])
        np.testing.assert_array_equal(calls[et.UNION][20:],[0,1,0,1,1])
        self.assertEqual(steps[et.L][21],7)
        self.assertEqual(visible[et.L][21],19.)
        self.assertEqual(steps[et.TOP][-1],8)
        self.assertTrue(calls[et.TOP][-1])
        self.assertFalse(calls[et.L][-1])
        self.assertTrue(calls[et.HIGH][-1])
        self.assertLess(visible[et.TOP][-1],cuts[et.TOP]["cut"])
        rows = list(et.path_counts({},"A",np.arange(20,25),calls,steps))
        pair = [r for r in rows if r["reference"]==et.UNION]
        self.assertEqual([sum(r[k] for r in pair) for k in ("n","added","removed","net")],[5,1,1,0])

    def test_compare_registered_kernels(self):
        rng = np.random.default_rng(49)
        for n in (1,2,19,20,21,39,40,97):
            cal = rng.integers(-6,7,(n,4)).astype(float)
            q = rng.integers(-10,11,(39,4)).astype(float)
            w = np.ones((1,n),np.int32)
            calls,steps,visible,cuts = et.replay(cal,q)
            for a,axes in et.CASCADE.items():
                idx = [et.AXES.index(x) for x in axes]
                rule = ce.fit([cal[:,i+1] for i in idx],cal[:,0],w,survivor=a==et.SURV)
                hit,level = ce.apply(rule,[q[:,i+1] for i in idx],q[:,0])
                path = np.array([*idx,3,*(6-i for i in reversed(idx))])
                np.testing.assert_array_equal(calls[a][n:],hit[0])
                np.testing.assert_array_equal(steps[a][n:],path[level[0]])
            for a in et.QUANT:
                gate = sorted(cal[:,2])[(n-1)//2]
                z = qr.fit_apply(cal[:,2],cal[:,0],gate,w,q[:,2],q[:,0],"L",
                                 reverse=a==et.REV,extreme=a==et.TOP)
                self.assertEqual(cuts[a]["cut"],z["cut"][0])
                np.testing.assert_array_equal(calls[a][n:],z["alarm"][0])
                np.testing.assert_array_equal(steps[a][n:],np.array([7,3,8])[z["stage"][0]])
                np.testing.assert_array_equal(visible[a][n:],z["score"][0])
                np.testing.assert_array_equal(visible[a][:n],z["cal_score"][0])
        cal[0,0] = np.nan
        with self.assertRaises(ValueError):
            et.replay(cal,q)

    def test_parent_axes_and_drift(self):
        rows = [dict(id="a",role="A"),dict(id="c",role="calibration")]
        for tag in ("D116","D117"):
            names = list(reversed([et.P,*et.CASCADE] if tag=="D117" else
                                  [et.P,"d16",*et.QUANT,et.HIGH]))
            flags = np.zeros((2,len(names)),np.int8)
            flags[0] = 1
            z = dict(ids=np.array(["a","c"]),methods=np.array(names),alarms=flags)
            if tag=="D116":
                z["stage"] = np.full_like(flags,-1)
                z["visible"] = np.full(flags.shape,np.nan)
                for a in et.QUANT:
                    z["stage"][0,names.index(a)] = 0
                    z["visible"][0,names.index(a)] = 3.
            else:
                z["rules"] = np.array(list(et.CASCADE))
                z["levels"] = np.full((2,len(et.CASCADE)),-1,np.int8)
                z["levels"][0] = 5
            prior = et.parent_arrays(z,rows,tag)
            calls = {a:np.array([True]) for a in names}
            steps = {a:np.array([5 if tag=="D117" else 7]) for a in prior[1]}
            visible = {a:np.array([3.]) for a in prior[2]}
            args = ({tag:prior},np.array([0]),slice(None),calls,steps,visible)
            et.verify_a(*args)
            for values in (calls,steps,visible):
                if values:
                    first = next(iter(values))
                    old = values[first]
                    values[first] = np.array([-1])
                    with self.assertRaises(ValueError):
                        et.verify_a(*args)
                    values[first] = old
            with self.assertRaises(ValueError):
                et.parent_arrays(z,rows[::-1],tag)
            flags[1,0] = 1
            with self.assertRaises(ValueError):
                et.parent_arrays(z,rows,tag)

    def test_physical_group_bootstrap(self):
        rows = [dict(dataset="d",product="p",group_id=g,label=v,tiny=False)
                for g,v in (("a",0),("a",0),("b",0),("c",0),("c",1))]
        truth = np.array([1,1,0,0,1],bool)
        events = et.movements(truth,~truth)[:,None,:]
        out = et.draw(rows,events,np.random.default_rng(2))
        self.assertEqual(out.shape,(2001,1,5))
        # Mixed c contributes one normal in every draw. Pure a contributes two or none per pick.
        valid = {0.,.5,.8}
        self.assertEqual(set(out[:,0,0]),valid)
        np.testing.assert_allclose(out[:,0,4],2*out[:,0,0]-1)
        alternate = events.copy()
        alternate[-1] = 0
        np.testing.assert_array_equal(out,et.draw(rows,alternate,np.random.default_rng(2)))

    def test_original_product_and_missing_source(self):
        cal = np.zeros((1,4))
        query = np.array([[0.,1.,1.,1.],[2.,2.,2.,2.]])
        prior = np.array([[0,0,0,0],[-1,1,1,1],[1,1,1,1]])
        key = ("MVTec","toothbrush")
        old = {"D103":{},"D106":{}}
        for i,arm in enumerate(et.RAW):
            hit = int(i>0)
            old["D103"][(*key,arm)] = dict(cut=0,cal_n=1,cal_ties=1,cal_fp=0,n=1,
                groups=1,fp=hit,both_fp=0,arm_only=hit,p61_only=0)
            old["D106"][(*key,arm)] = dict(first_cut=0,cal_n=1,first_ties=1,cal_fp=0,
                included=0,a_n=1,a_groups=1,a_fp=hit,a_both=0,a_only=hit,a_p61_only=0,
                dev_n=0,dev_fp=0,dev_both=0,dev_only=0,dev_p61_only=0)
        def check_source():
            return et.check_origin(key,{k:v.copy() for k,v in old.items()},cal,query,prior,
                   np.array([1,2]),np.array([0]),np.array([0]),np.array([],int),1)
        np.testing.assert_array_equal(check_source(),query>0.)
        prior[2,3] = -1
        with self.assertRaises(ValueError):
            check_source()
        prior[2,3] = 1
        old["D106"][(*key,"d16")]["dev_n"] = 1
        with self.assertRaises(ValueError):
            check_source()

    def test_source_standardization_and_exact_reversal(self):
        def part(n,m,a,b):
            shape = (2,len(et.PAIRS),5)
            count = np.zeros(shape,int)
            for i,k in enumerate((a,b)):
                count[i] = (k,0,k,0,k)
            rates = count/np.array([n,m])[:,None,None]
            return n,m,count,np.repeat(rates[:,None],5,axis=1)
        blocks = {"p":part(2,6,2,0),"q":part(5,10,0,2)}
        out,leave = et.rollup("d",blocks)
        self.assertEqual(out[0]["a_net"],out[0]["dev_net"])
        self.assertAlmostEqual(out[0]["dev_std_net_pp"],100/7)
        self.assertAlmostEqual(out[0]["did_pp"],100/7)
        self.assertAlmostEqual(out[0]["did_lo"],100/7)
        self.assertEqual((leave[0]["omitted"],leave[0]["reversed"]),("p",1))
        self.assertAlmostEqual(leave[0]["did_pp"],-20.)
        self.assertEqual(leave[1]["reversed"],0)
        blocks["p"] = part(2,6,1,0)
        out,leave = et.rollup("d",blocks)
        self.assertEqual(out[0]["did_pp"],0.)
        self.assertTrue(all(r["reversed"]==0 for r in leave))
        with self.assertRaises(ValueError):
            et.rollup("d",{"p":blocks["p"]})

    def test_retry_alias_contract(self):
        cfg = et.config("D119a",aliases={"D116":"D116a","D117":"D117b"})
        self.assertEqual(cfg["parents"],["R106","D106","D116a","D117b"])
        self.assertEqual(cfg["samples"],["A","calibration","normal_dev"])
        self.assertEqual(cfg["retry_of"],"D119")
        for bad in ({"D116":"D117a"},{"D112":"D112b"},{"D117":"D117/other"}):
            with self.assertRaises(ValueError):
                et.config(aliases=bad)


if __name__=="__main__":
    unittest.main()
