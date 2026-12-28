"""Synthetic A9 four-point policies, product bootstrap and paired interactions."""
from copy import deepcopy
import unittest

import numpy as np

from lt import seed_choice as sc


def synthetic():
    data = {}
    for k in sc.candidates():
        a,m,t,s = k
        win = 384 if m == "original" else sc.OLD[a]
        # New seeds tie at all four candidate steps.
        ce = 1. if s != 42 or t == win else 2.
        data[k] = dict(ce=np.full(12,ce), singles=np.zeros(12),vis_score=np.arange(12))
    rows = [dict(category=i//4, visibility=("normal","visible","visible","invisible")[i%4],
                 questions={"type":{"semantic_answer":"CH"}}) for i in range(12)]
    w = sc.fc.product_matrix([r["category"] for r in rows],draws=150)
    return data,rows,w


class SeedChoice(unittest.TestCase):
    def test_shared_and_ties(self):
        data,rows,w = synthetic()
        self.assertEqual(len(data),63)
        self.assertEqual(sc.resolve("t320","repeat",96,42),("t320","original",96,42))
        grid,decisions = sc.choose(data,data,w)
        self.assertEqual((len(grid),len(decisions)),(72,18))
        self.assertTrue(all(r["step"] == 96 for r in decisions if r["seed"]!=42))
        cells = sc.endpoints(decisions)
        self.assertEqual(cells["m1536","repeat","old",17],("m1536","repeat",192,17))
        self.assertEqual(cells["t320","repeat","chosen",17],("t320","original",96,17))
        with self.assertRaises(ValueError):
            sc.endpoints(decisions[1:])
        with self.assertRaises(ValueError):
            sc.endpoints([decisions[0],*decisions])
        with self.assertRaises(ValueError):
            sc.choose({},data,w)

    def test_release(self):
        data,_,w = synthetic()
        _,decisions = sc.choose(data,data,w)
        refs = {k:("%064x"%i) for i,k in enumerate(data)}
        a6 = {"evaluations":{sc.fp.plan("recheck",*sc.fc.key(a,m,t))["label"]:refs[a,m,t,s]
                            for a,m,t,s in refs if s==42}}
        cfg = sc.release(decisions,refs,a6)
        self.assertEqual(len(cfg["required"]),36)
        self.assertEqual(len(cfg["evaluations"]),24)
        self.assertFalse(any(k.endswith("-42") for k in cfg["evaluations"]))
        self.assertEqual(cfg["evaluations"]["A9-recheck-repeat-m512-288-17"],refs["m512","repeat",288,17])
        with self.assertRaisesRegex(ValueError,"coverage"):
            sc.release(decisions,refs,{"evaluations":{}})
        with self.assertRaisesRegex(ValueError,"weights"):
            sc.release(decisions,{},a6)
        bad = deepcopy(decisions)
        bad[0]["step"]=288
        with self.assertRaisesRegex(ValueError,"A6 winner"):
            sc.release(bad,refs,a6)

    def test_repeated_products_and_auc_ties(self):
        y = np.array([1,0,0,1,1,0],bool)
        score = np.array([1.,1.,3.,2.,4.,3.])
        products = np.array(["b","b","a","a","c","c"])
        w = sc.fc.product_matrix(products,draws=100)
        got = sc.auc_draws(score,y,products,w)
        for i,row in enumerate(w):
            ids = np.repeat(np.arange(len(y)),np.rint(row*len(y)).astype(int))
            self.assertAlmostEqual(got[i],sc.fc.auroc(y[ids],score[ids]))

    def test_paired_interaction(self):
        data,rows,w = synthetic()
        _,decisions = sc.choose(data,data,w)
        diffs = []
        for j,s in enumerate(sc.SEEDS):
            new = np.arange(12.)*(j-1)
            diff = new + (j+1) + np.repeat([.2,.4,.8],4)
            data["m512","repeat",384,s]["ce"][:] = 3.
            data["m512","original",384,s]["ce"][:] = 2.
            data["t320","repeat",384,s]["ce"][:] = 15.
            data["t320","original",384,s]["ce"][:] = 14.+diff
            diffs.append(diff)
            data["t320","original",384,s]["singles"][[1,2]] = 1
            data["t320","repeat",384,s]["singles"][[5]] = 1
        metrics = [("ce","all"),("singles","visible"),("auroc","all")]
        endpoints,pairs = sc.paired(data,rows,decisions,w,metrics)
        row, = [r for r in pairs if r["arch"]=="interaction" and r["policy"]=="384"
                and r["metric"]=="ce" and r["seed"]=="mean"]
        avg = np.mean(diffs,axis=0)
        self.assertEqual(row["n"],12)
        self.assertAlmostEqual(row["delta"],avg.mean())
        self.assertAlmostEqual(row["seed_min"],diffs[0].mean())
        self.assertAlmostEqual(row["seed_max"],diffs[-1].mean())
        np.testing.assert_allclose([row["lo"],row["hi"]],sc.fc.ci(w@avg))
        r, = [r for r in pairs if r["arch"]=="t320" and r["policy"]=="384"
              and r["metric"]=="singles" and r["seed"]==2026]
        self.assertEqual((r["up"],r["down"],r["n"]),(2,1,6))
        self.assertTrue(all(r["delta"]==0. for r in pairs if r["metric"]=="auroc"))
        self.assertTrue(all(r["step"] is None for r in endpoints if r["seed"]=="mean"))
        self.assertTrue(sc.strata(data,rows,decisions))

    def test_select_recheck_and_replay_guard(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        data,rows,w = synthetic()
        for record in data.values():
            for metric in ("vis_ce","loc_ce","type_ce","hit","invalid","joint_strict","vis_alarm",
                           "brier","confidence","menu_hit","type_strict","loc_strict",
                           "vis_hit","type_hit","loc_hit"):
                record[metric] = np.zeros(12)
        grid,decisions = sc.choose(data,data,w)
        refs = {k:("%064x"%i) for i,k in enumerate(data)}
        sources = [dict(arch=a,mode=m,step=t,seed=s,checkpoint_sha256=h)
                   for (a,m,t,s),h in refs.items()]
        a6 = dict(decisions=[dict(arch=r["arch"],phase=r["mode"],minimum=r["step"])
                             for r in decisions if r["seed"]==42],
                  evaluations={sc.fp.plan("recheck",*sc.fc.key(a,m,t))["label"]:refs[a,m,t,s]
                               for a,m,t,s in refs if s==42})
        calls = []

        def collect(path,points,locks,receipt=None,*args):
            calls.append(bool(receipt))
            if receipt:
                return {tuple(k):data[tuple(k)] for k in receipt["required"]},{},sources
            return data,data,sources

        with tempfile.TemporaryDirectory() as tmp, patch.object(sc,"ROOT",Path(tmp)), \
             patch.object(sc,"locked_a6",return_value=a6), patch.object(sc,"cohort",return_value=(rows,w)), \
             patch.object(sc.fr,"manifest",return_value=(rows,"mock")), patch.object(sc,"collect",collect), \
             patch.object(sc,"training",return_value={k:dict(file=h) for k,h in refs.items()}):
            scores = Path(tmp)/"scores"
            a6dir,train,old,select,result = [scores/k for k in ("a6","train","old","select","result")]
            for path in (a6dir,train,old):
                path.mkdir(parents=True)
                sc.new(path/"summary.json",{})
            sc.new(a6dir/"choices.json",a6)
            sc.fc.save(a6dir,"selection",[dict(arch=r["arch"],phase=r["mode"],step=r["step"],
                       select_ce=r["ce"],first192_ce=r["first192_ce"]) for r in grid if r["seed"]==42])
            args = ["seed_choice","--a6",str(a6dir),"--training",str(train),"--out"]
            with patch.object(sc.sys,"argv",args+[str(select)]):
                sc.main()
            self.assertEqual(calls,[False])
            receipt = select/sc.RECEIPT
            args += [str(result),"--recheck",str(receipt),"--a6-recheck",str(old)]
            data["t320","repeat",192,17]["ce"] += 1
            with patch.object(sc.sys,"argv",args), self.assertRaisesRegex(ValueError,"replay mismatch"):
                sc.main()
            self.assertEqual(calls,[False,False])
            data["t320","repeat",192,17]["ce"] -= 1
            with patch.object(sc.sys,"argv",args):
                sc.main()
            self.assertEqual(calls,[False,False,False,True])
            self.assertEqual(len(sc.table(result/"transfer.csv")),9)
            (select/"grid.csv").write_text("corrupted")
            with self.assertRaisesRegex(ValueError,"selection evidence"):
                sc.audit_receipt(receipt)
