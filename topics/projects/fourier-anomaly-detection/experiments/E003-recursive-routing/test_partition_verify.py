"""Negative controls for R104 independent geometric and score evidence."""
import copy
import unittest

import numpy as np

import partition_verify as v
from stage_partition import contrasts
from test_partition_worker import sample
import partition_worker as w


class TestReview(unittest.TestCase):
    def setUp(self):
        self.risk = np.arange(576,dtype=np.float32)/576
        self.groups,self.proof = w.allocate(sample().query,self.risk)

    def test_recovery(self):
        plans,d = v.recover(self.proof,self.risk)
        self.assertEqual(d.shape,(144,6))
        self.assertEqual(list(plans),list(v.MODES))
        self.assertTrue(all(p.loss>=plans["dp"].loss for p in plans.values()))
        self.assertTrue(np.array_equal(np.roll(plans["dp"].counts.reshape(12,12),6,1).ravel(),
                                       plans["shift"].counts))

    def test_tamper(self):
        with self.assertRaises(AssertionError):
            v.recover(self.proof,self.risk[::-1])
        for key,value in (("partition_sha","1"*64),("loss",0.)):
            bad = copy.deepcopy(self.proof)
            bad["solutions"]["uniform"][key]=value
            with self.assertRaises(AssertionError):
                v.recover(bad,self.risk)
        for val in (np.nan,5.,-1):
            bad = copy.deepcopy(self.proof)
            bad["edges"]=w.code(np.full((144,6),val,np.float32))
            with self.assertRaises(AssertionError):
                v.recover(bad,self.risk)

    def test_identity_and_scores(self):
        meta = dict(id="a",role="A",sha256="d"*64)
        arm = "m104_dp_mean"
        sig = dict(n=576,text_rows=37,grid=[24,24],visual_hash="abc")
        anchors = self.groups["dp"][0]
        r = dict(**meta,**sig,k=192,selected=anchors.tolist(),branch="dp",how="mean",score=1.,
                 yes=-3.,no=-4.,position_hash="xyz",active_sha="1"*64,arm=arm,readout_arm=arm,
                 hit=None,defect=None,coverage=None)
        sample_meta = dict(**meta,label=0)
        v.positions(r,sample_meta,arm,anchors,sig,"xyz")
        for k,val in (("selected",r["selected"][::-1]),("k",191),("role","calibration"),
                      ("arm","m104_dp_medoid"),("active_sha",""),("score",0.),("yes",4.),
                      ("visual_hash","def"),("hit",1),("position_hash","")):
            with self.subTest(k=k),self.assertRaises(AssertionError):
                v.positions({**r,k:val},sample_meta,arm,anchors,sig,"xyz")

    def test_contrasts(self):
        d = contrasts()
        self.assertEqual(len(v.ARMS),11)
        self.assertEqual(len(d["arms"]),18)
        self.assertIn(["m104_static_mean","uniform"],d["pairs"])
        self.assertIn(["m104_gain_medoid","m104_risk_medoid"],d["pairs"])
        for k,cells in d["factorials"].items():
            self.assertEqual([v.CASES[c][1] for c in cells],["medoid","medoid","mean","mean"])
            self.assertIn(cells[2:][::-1],d["pairs"])
            self.assertIn(cells[:2][::-1],d["pairs"])
        self.assertTrue(all(d["budgets"][arm]==192 for arm in v.ARMS))
