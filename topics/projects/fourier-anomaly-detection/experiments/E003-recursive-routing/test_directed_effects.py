"""Synthetic D105j checks. No experiment files, model or registered runs."""
from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch

import numpy as np

import directed_effects as de
import paired


def observation(sample):
    mask = de.target(sample)
    g = np.arange(288,-288,-1,dtype=np.float32)
    mass = np.full(576,1/1024,dtype=np.float32)
    obs = []
    for j,arm in enumerate(de.NAMES):
        k = de.schedule(arm)["k"]
        start = [0,48,0,96,144,0,0,96,144,192,336,480,480][j] if arm in de.ARMS else 0
        w,_ = de.witness(list(range(start,start+k)),mask,g,mass)
        if arm in de.ARMS:
            how = "layer4" if j<6 or arm=="m105_lattice" else "input"
            w.update(active=str((how,start,k)),how=how)
        obs.append(w)
    return obs


class TestDirected(unittest.TestCase):
    def test_schedule(self):
        # Counts are visual row-layers, LM row-layers, quadratic attention proxy and projected rows.
        for arms,expected in (
            (de.ARMS[:5],(3456,4492,1676476,85)),
            (de.ARMS[5:6],(2304,3340,1535932,37)),
            (de.ARMS[6:8],(3648,4832,1705376,85)),
            (de.ARMS[8:9],(1344,2380,202300,85)),
            (de.ARMS[9:10],(3444,4480,716800,160)),
            (de.ARMS[10:11],(3472,4508,725788,161)),
            (["m105_lattice"],(3456,4492,1676476,85)),
            (["m105_pre_lattice"],(1344,2380,202300,85)),
            (["Full"],(16128,17164,10521532,613)),
            (["P61-160510","uniform"],(5376,6412,1468348,229))):
            for arm in arms:
                cost = de.schedule(arm)
                self.assertEqual(tuple(cost[k] for k in
                    ("visual_layer_rows","lm_layer_rows","lm_dense_pairs","projected")),expected)
        self.assertEqual((len(de.ARMS),len(de.NAMES),len(de.PAIRS)),(13,20,112))
        self.assertEqual(de.ARMS[-2:],("m105_lattice","m105_pre_lattice"))
        self.assertEqual(de.PAIRS[104:],tuple(("m105_"+a,"m105_"+b) for a,b in (
            ("lattice","pre_lattice"),("lattice","uniform"),("pre_lattice","pre48"),
            ("lattice","pre123"),("lattice","pre124"),("none","lattice"),
            ("mass","lattice"),("abs","lattice"))))
        self.assertEqual(list(de.config()["factorials"].items()),[
            ("signed_context",["m105_rewind_mass","m105_rewind_pos","m105_mass","m105_pos"]),
            ("geometry_context",["m105_pre48","m105_pre_lattice","m105_uniform","m105_lattice"])])
        paired.design(de.config())

    def test_evidence(self):
        g = np.zeros(576,np.float32)
        g[[0,1,575]] = [2**30,1,-2**30]
        p = np.full(576,1/64,np.float32)
        mask = de.target(dict(label=1,target=[[0,1,575],[1.,2.,1.]]))
        w,ev = de.witness([0,1,575],mask,g,p)
        self.assertEqual(ev,(3,3,1.))
        self.assertEqual((w["signed"],w["mass"],w["positive"]),(1.,3/64,2))
        none,ev = de.witness([],mask,g,p)
        self.assertEqual((none["bits"],none["signed"],ev),(0,0.,(0,3,0.)))
        self.assertEqual(de.witness([1],mask,g,p)[0]["units"],de.witness([0,575],mask,g,p)[0]["units"])
        for invalid in ([0,0],[3,2],[-1],[576]):
            with self.assertRaises(AssertionError):
                de.witness(invalid,mask,g,p)

    def test_suffix(self):
        batch = {}
        for j,arm in enumerate(de.ARMS):
            cell = [0,1,0,3,4,5,0,3,4,9,10,11,11][j]
            early = j<6 or arm=="m105_lattice"
            batch[arm] = dict(retained=[cell],position_hash=f"{cell:064x}",
                              active_sha=(not early,cell),how="layer4" if early else "input",
                              yes=-1.,no=-2.,score=1.)
        de.consistent(batch)
        alias = batch["m105_abs"]
        for key,value in (("active_sha","wrong"),("yes",-1.1),("position_hash","a"*64)):
            with patch.dict(alias,{key:value}), self.assertRaises(AssertionError):
                de.consistent(batch)
        with patch.dict(batch["m105_rewind_pos"],active_sha=(False,0)), self.assertRaises(AssertionError):
            de.consistent(batch)
        with patch.dict(batch["m105_pre_lattice"],active_sha=(False,11)), self.assertRaises(AssertionError):
            de.consistent(batch)
        with patch.dict(batch["m105_pre_lattice"],retained=[12],position_hash=f"{12:064x}"), self.assertRaises(AssertionError):
            de.consistent(batch)
        with patch.dict(batch,{"m105_lattice":batch["m105_uniform"],"m105_pre_lattice":batch["m105_pre48"]}), self.assertRaises(AssertionError):
            de.consistent(batch)

    def test_two_cuts(self):
        # First row loses under both common cuts. Second loses own and fixed yet ties under x's cut.
        obs = observation(dict(label=1,target=[[0],[1.]]))
        o = de.arrays([dict(obs=obs)]*2)
        x = np.array([[0.,2.],[0.,1.]])
        c = np.array([[1.,0.],[1.,0.]])
        pair = de.ARMS[:2]
        row,_ = de.changes(dict(size="tiny"),pair,x,c,np.arange(2),o)
        self.assertEqual((row["own_lost"],row["fixed_lost"],row["robust_lost"]),(2,2,1))
        self.assertEqual(row["all_vs_zero_robust_lost"],1)
        self.assertEqual(row["signed_area_up_robust_lost"],1)
        normal,_ = de.changes(dict(size="normal"),pair,x,c,np.arange(2),o)
        self.assertEqual((normal["own_rescued"],normal["robust_rescued"]),(2,1))
        self.assertNotIn("area_up",normal)

    def test_join_paired(self):
        data,ids,pred = [],{},{a:{} for a in de.NAMES}
        lattice,pre_lattice = map(de.NAMES.index,("m105_lattice","m105_pre_lattice"))
        for p,sizes in (("p1",["normal","tiny","tiny"]),("p2",["normal","other"])):
            for j,size in enumerate(["normal"]*20+sizes):
                sid = f"{p}-private-{j}"
                role = "calibration" if j<20 else "A"
                group = "twins" if size=="tiny" else sid
                item = dict(id=sid,group_id=group,dataset="test",product=p,label=int(size!="normal"),
                            tiny=size=="tiny",role=role,target=[[0],[1.]])
                ids[sid] = item
                scores = [float(j if j<20 else 18)]*len(de.NAMES)
                obs = None
                if j<20:
                    scores[2] += 1
                    scores[pre_lattice] += 1
                else:
                    obs = observation(item)
                    if size=="tiny":
                        scores[0] = scores[2] = 19.
                        scores[lattice] = 19.  # tied under the pre-lattice line
                    elif size=="other":
                        scores[1] = 19.
                        scores[pre_lattice] = 20.
                data.append(dict(id=sid,group=group,dataset="test",product=p,role=role,
                                 size=size,scores=scores,obs=obs))
                for k,a in enumerate(de.NAMES):
                    if j<20:
                        pred[a][sid] = scores[k]
                        continue
                    h,t = (1,1) if a in de.ANCHORS and item["label"] else (None,None)
                    pred[a][sid] = (scores[k],a,h,t,None)
        with patch.object(paired,"REPS",4),patch.object(paired,"BASE",5):
            summary,details = paired.quality(ids,pred,de.config(),io.StringIO())
        tables,cases = de.summarize(data,summary,details)
        self.assertIn("private",json.dumps(cases,allow_nan=False))
        self.assertNotIn("private",str(tables))
        self.assertEqual(len(tables["cuts"]),2*len(de.NAMES))
        self.assertEqual(len(tables["interaction"]),3*4*2)
        self.assertEqual(len(tables["leave_product"]),2*4*(112+2))
        a,b,c = de.ARMS[:3]
        pairs = {(r["size"],r["reference"]):r for r in tables["pairs"]
                 if r["product"]=="ALL" and r["candidate"]==a}
        tiny = pairs["tiny",b]
        self.assertEqual((tiny["own_rescued"],tiny["own_changed_groups"]),(2,1))
        self.assertEqual(pairs["tiny",c]["same_input_flip"],2)
        self.assertEqual(pairs["anomaly",b]["all_vs_zero_robust_lost"],1)
        left = {r["size"]:r for r in tables["leave_product"] if r.get("candidate")==a
                and r["reference"]==b and r["removed"]=="p1"}
        self.assertEqual(left["anomaly"]["reversed"],1)
        self.assertIsNone(left["tiny"]["own_pp"])
        geom = {r["size"]:r for r in tables["interaction"] if r["product"]=="ALL"
                and r["factorial"]=="geometry_context"}
        self.assertEqual(tuple(geom["tiny"][k+"_net"] for k in ("own","matched","common","recalibration")),
                         (2,0,2,2))
        self.assertEqual((geom["tiny"]["score_interaction_avg"],geom["anomaly"]["own_net"]),(1.,1))
        omit = {r["size"]:r for r in tables["leave_product"] if r.get("factorial")=="geometry_context"
                and r["removed"]=="p1"}
        self.assertEqual((omit["anomaly"]["own_pp"],omit["anomaly"]["matched_pp"],
                          omit["anomaly"]["reversed"]),(-100.,-100.,1))
        self.assertIsNone(omit["tiny"]["own_pp"])
        same, = [r for r in tables["pairs"] if r["candidate"]=="m105_lattice" and
                 r["reference"]=="m105_pre_lattice" and r["size"]=="tiny" and r["product"]=="ALL"]
        self.assertEqual((same["same_position"],same["same_input"],same["same_position_diff_score"]),(2,0,2))
        # Tampering with a parent or the anchor-only coverage contract must fail.
        altered = data[-1]["scores"].copy()
        altered[de.NAMES.index("Full")] = 19.
        with patch.dict(data[-1],scores=altered),self.assertRaises(AssertionError):
            de.summarize(data,summary,details)
        geom_parent, = [r for r in summary["effects"]
                        if r["factorial"]=="geometry_context" and r["effect"]=="interaction"]
        deletion, = [r for r in details["leave_product"] if r["candidate"]=="m105_lattice"
                     and r["reference"]=="m105_pre_lattice" and r["removed"]=="p1"]
        for entry,key in ((details["products"][0]["thresholds"]["Full"],"point"),
                          (summary["quality"][0]["denominator"],"any"),
                          (summary["pairs"][0]["fixed_threshold"]["recall"],"point"),
                          (summary["effects"][2]["tiny_recall"],"point"),
                          (geom_parent["tiny_recall"],"point"),(deletion,"recall")):
            with patch.dict(entry,{key:entry[key]+1}),self.assertRaises(AssertionError):
                de.summarize(data,summary,details)


if __name__=="__main__":
    unittest.main()
