import copy
import unittest
from unittest.mock import patch

import numpy as np

from lt import fit_choice as f
from lt import fit_read as read


def cohort(n=576):
    return [dict(visibility=("visible","normal","invisible","visible")[i%4],
                 category="category"+str(i//24)) for i in range(n)]


def synthetic(n,ce):
    z={k:np.zeros(n) for k in ("vis_alarm","type_hit","loc_hit","joint_strict","type_strict",
                               "loc_strict","singles","invalid","menu_hit","vis_score","brier","hit","confidence")}
    for k in ("ce","vis_ce","type_ce","loc_ce"):
        z[k]=np.full(n,float(ce))
    return z


class FitChoice(unittest.TestCase):
    def test_auroc(self):
        status=np.array([True,True,False,False])
        self.assertEqual(f.auroc(status,np.array([4.,1.,1.,0.])),.875)
        self.assertEqual(f.auroc(status,np.zeros(4)),.5)
        self.assertIsNone(f.auroc(np.ones(5,bool),np.arange(5)))

    def test_paired_minimum(self):
        products=list("aaabbbccc")
        w=f.product_matrix(products,draws=300)
        np.testing.assert_allclose(w.sum(axis=1),1.)
        np.testing.assert_equal(w[:,1],w[:,0])
        rng=np.random.default_rng(1)
        base=rng.random(len(products))+.9
        x=np.stack((base+.2,base,base,base+.3))
        best,first,p,err,delta=f.select(x,w)
        self.assertEqual((best,first),(1,1))
        np.testing.assert_equal(p,[0.,1.,0.,0.])
        np.testing.assert_allclose(delta[:,0],.2)
        self.assertLess(err.max(),1e-14)
        x[0,1]=np.nan
        with self.assertRaises(ValueError):
            f.select(x,w)

    def test_first_is_not_best(self):
        # One product has the reverse sign. Paired SE is wide for the earliest checkpoint.
        w=f.product_matrix(list("aabbcc"))
        x=np.ones((3,6))
        x[0]+=[.3,.3,-.1,-.1,-.1,-.1]
        x[2]+=.1
        best,first,p,err,delta=f.select(x,w)
        self.assertEqual((best,first),(1,0))
        self.assertGreater(p[0],0.)
        self.assertGreater(err[0],float(x[0].mean()-x[1].mean()))

    def test_shared_prefix_and_different_optima(self):
        self.assertEqual(len(f.unique_keys()),40)
        self.assertEqual(len(f.unique_keys(f.SHARED)),16)
        def fake(name):
            return cohort(768 if name=="warm" else 576),"fake"
        data={}
        for k in f.unique_keys():
            a,p,s=k
            train=synthetic(768,1.4-s/1000.)
            loss=1.4-s/1000.
            if p=="repeat":
                loss=1.1 if s==192 else 1.5
            data[k]={"warm":train,"a6_select":synthetic(576,loss)}
        with patch.object(f,"manifest",side_effect=fake):
            lines,points,decisions,needed=f.choose_curves(data)
            self.assertEqual((len(decisions),len(points)),(8,56))
            self.assertEqual(len(needed),20)
            for row in decisions:
                repeat=row["phase"]=="repeat"
                self.assertEqual(row["minimum"],192 if repeat else 384)
                self.assertEqual(row["sustained_divergence"],repeat)
                self.assertEqual(row["positive_lower_limits"],repeat)
                self.assertEqual(row["improving_at_boundary"],not repeat)
            test={k:{"a6_recheck":synthetic(576,.7+k[2]/1000.)} for k in needed}
            lines,deltas=f.recheck_tables(test,decisions)
            item=next(v for v in deltas if v["phase"]=="repeat" and
                      v["comparison"]=="selected_vs_384" and v["metric"]=="ce")
            self.assertAlmostEqual(item["delta"],-.192)
            self.assertEqual(item["draws"],2000)
            for row in deltas:
                if row["comparison"]=="selected_vs_selected":
                    self.assertAlmostEqual(row["delta"],0.)

    def test_ce_and_tie(self):
        row=dict(visibility="visible",questions={})
        pred=[]
        for k,menu in (("vis",["Yes","No"]),("type",["AK","PS",read.NONE]),
                       ("loc",["ul","ur",read.NONE])):
            letters=list("ABC")[:len(menu)]
            row["questions"][k]=dict(letters=letters,option_ids=dict(zip(letters,menu)),answer="A",target=0)
            pred.append(dict(target=0,logits=[1.]*len(menu),option_order=menu,pred="A",ce=np.log(len(menu))))
        y=read.observation(row,pred)
        self.assertAlmostEqual(y["ce"],np.log(18)/3)
        self.assertTrue(y["singles"])
        self.assertFalse(y["joint_strict"])
        self.assertEqual(y["invalid"],0)
        altered=copy.deepcopy(pred)
        altered[0]["pred"]="?"
        y=read.observation(row,altered)
        self.assertFalse(y["vis_alarm"])
        self.assertFalse(y["singles"])
        self.assertEqual(y["invalid"],1/3)
        altered[0]["ce"]=float("inf")
        with self.assertRaises(ValueError):
            read.observation(row,altered)

