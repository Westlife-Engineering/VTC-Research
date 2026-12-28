"""Synthetic A10 tests. No model, dataset, registered predictions or GPU required."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import gradient_choice as gc
from lt.records import new
from lt.score_io import NONE


def fixture():
    y = np.array(["visible","normal","invisible","visible"]*4)
    rows = [dict(group_id=str(i),visibility=s,category=i//4) for i,s in enumerate(y)]
    w = gc.recall.product_counts([r["category"] for r in rows],draws=32)
    data,parts = {},{}
    for k in gc.candidates():
        a,m,t = k
        vals = np.ones(len(y))
        specific = {"original":4.,"negative":2.,"positive":5.,"both":3.5,"matched_negative":2.5}[m]
        if m == "negative" and a == "t320":
            specific += .5
        if m == "both" and a == "t320":
            specific -= .5
        x = np.zeros((len(y),8))
        x[:,0] = .2
        x[:,1] = .4
        x[:,2] = .6
        x[:,3] = x[:,4] = specific/3 * (y == "visible")
        x[:,5] = x[:,:3].sum(1)
        x[:,6] = x[:,3:5].sum(1)
        x[:,7] = x[:,5]+x[:,6]
        # Equal minima at 96 and 288 except for the original.
        if (m == "original" and t != 384) or (m != "original" and t in (192,384)):
            x[:,[0,5,7]] += .25
        d = {f:vals.copy() for f in ("vis_alarm","type_alarm","loc_alarm","type_hit","loc_hit","singles",
                                    "joint_strict","type_strict","loc_strict","hit","brier","confidence","menu_hit")}
        d.update({f:np.zeros(len(y)) for f in ("vis_invalid","type_invalid","loc_invalid","invalid")})
        d.update(ce=x[:,7].copy(),vis_ce=x[:,0]*3,type_ce=(x[:,1]+x[:,3])*3,
                 loc_ce=(x[:,2]+x[:,4])*3,vis_score=(y=="visible").astype(float))
        if m == "negative":
            d["singles"][::4] = 0
            d["loc_alarm"][::4] = 0
            d["vis_score"][:] = 0
        else:
            d["singles"][3] = 0
        data[k],parts[k] = d,x
    return rows,w,data,parts


def sources(data):
    return [dict(arch=a,mode=m,step=t,reused=int(m==gc.BASE),predictions=48,
                 max_error=0.,checkpoint_sha256=gc.fr.sha([a,m,t])) for a,m,t in data]


class GradientChoice(unittest.TestCase):
    def test_grid_release(self):
        rows,w,data,_ = fixture()
        grid,decisions = gc.choose(data,w[1:]/len(rows))
        self.assertEqual(len(grid),40)
        self.assertEqual(len(decisions),10)
        cells = gc.endpoints(decisions)
        self.assertEqual(cells["t320","original","selected"],("t320","original",384))
        self.assertEqual(cells["m512","matched_negative","selected"],("m512","matched_negative",96))
        release = gc.release(decisions,gc.weights_of(sources(data)))
        self.assertEqual(len(release["required"]),18)
        self.assertEqual(len(release["evaluations"]),16)
        self.assertFalse(any(k[2] in (192,288) for k in release["required"]))
        self.assertEqual(gc.rg.old_key("m512",96),("m512","shared",96))
        self.assertEqual(gc.rg.old_key("m512",192),("m512","original",192))
        for bad in (decisions[:-1],decisions[:-1]+[decisions[0]],decisions[:-1]+[dict(decisions[-1],step=48)]):
            with self.assertRaises(ValueError):
                gc.endpoints(bad)
        data["t320","original",288]["ce"] *= 0.
        with self.assertRaisesRegex(ValueError,"A6 minimum"):
            gc.choose(data,w)
        del data["m512","both",96]
        with self.assertRaisesRegex(ValueError,"incomplete"):
            gc.choose(data,w)

    def test_conditional_and_alarm(self):
        # A missed positive with the correct non-null options still contributes two questions.
        rows,pred = [],[]
        for i,s in enumerate(("visible","invisible","normal","visible")):
            menus = (("vis",["No","Yes"],[.8,.2]),("type",["x",NONE,"y"],[.3,.6,.1]),
                     ("loc",[NONE,"y","x"],[.7,.1,.2]))
            q,answers = {},[]
            for f,ids,probs in menus:
                letters = list("ABC"[:len(ids)])
                target = ids.index(("Yes" if f == "vis" else "x") if s == "visible"
                                   else ("No" if f == "vis" else NONE))
                q[f] = dict(letters=letters,option_ids=dict(zip(letters,ids)),target=target,
                            question_id=f+str(i),answer=letters[target])
                p = dict(panel="select",field=f,option_order=ids,question_id=q[f]["question_id"],
                         target=target,logits=np.log(probs).tolist(),ce=-np.log(probs[target]),
                         pred=letters[np.argmax(probs)])
                answers.append(p)
            row = dict(visibility=s,questions=q)
            rows.append(row)
            pred.extend(answers)
        obs = [gc.fr.observation(r,pred[i*3:i*3+3]) for i,r in enumerate(rows)]
        data = {k:np.array([v[k] for v in obs],float) for k in obs[0]}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            f = d/"pred.jsonl"
            f.write_text(json.dumps(dict(panel="warm"))+"\n"+"".join(json.dumps(p)+"\n" for p in pred))
            ledger = {"pred.jsonl":dict(sha256=gc.digest(f))}
            with patch.object(gc.fr,"receipt",return_value=(None,ledger)):
                parts,audit = gc.decompose(d,"select",rows,data)
                self.assertLess(audit["max_error"],1e-14)
                f.write_text(f.read_text().replace("warm","other"))
                with self.assertRaisesRegex(ValueError,"prediction changed"):
                    gc.decompose(d,"select",rows,data)
        y = np.array([r["visibility"] for r in rows])
        w = np.array([[1,1,1,1],[2,1,1,0]])
        stats = gc.estimates(y,data,parts,w)
        for k,v in (("conditional_per_question",-np.log(.5)/2),("binary",-np.log(.2*.4*.3)/3),
                    ("specific",-np.log(.5)/3),("singles",0.),("joint_strict",1.),("vis_alarm",0.),
                    ("type_null",1.),("loc_null",1.)):
            np.testing.assert_allclose(stats["visible",k][0],v)
        np.testing.assert_allclose(stats["normal","specific"][0],0.)
        np.testing.assert_allclose(stats["all","auroc"][0],.5)
        np.testing.assert_allclose(stats["invisible","ce"][0],-np.log(.8*.6*.7)/3)
        data["ce"][0] += .01
        with self.assertRaisesRegex(ValueError,"draw CE"):
            gc.estimates(y,data,parts,w)

    def test_effects(self):
        rows,w,data,parts = fixture()
        y = np.array([r["visibility"] for r in rows])
        _,choices = gc.choose(data,w[1:]/len(rows))
        stats = {k:gc.estimates(y,data[k],parts[k],w) for k in gc.endpoints(choices).values()}
        results = list(gc.comparisons(stats,y,choices))
        def lookup(a="m512",metric="conditional_per_question",contrast="negative_minus_original",subset="visible"):
            r, = [r for r in results if r["arch"] == a and r["metric"] == metric and r["subset"] == subset
                  and r["contrast"] == contrast and r["policy"] == "selected"]
            return r
        for field in ("delta","lo","hi"):
            self.assertAlmostEqual(lookup()[field],-2.)
            self.assertAlmostEqual(lookup("t320-m512")[field],.5)
            self.assertAlmostEqual(lookup(contrast=gc.INTERACTION)[field],.5)
            self.assertAlmostEqual(lookup("t320-m512",contrast=gc.INTERACTION)[field],-1.)
            self.assertAlmostEqual(lookup(contrast="matched_negative_minus_negative")[field],.5)
            self.assertAlmostEqual(lookup(metric="auroc",subset="all")[field],-.5)
        self.assertEqual(lookup()["steps"],"96/384")
        r = lookup(metric="singles")
        self.assertEqual((r["up"],r["down"],r["n"]),(1,4,8))
        self.assertIsNone(lookup("t320-m512",metric="singles")["up"])
        self.assertEqual(lookup(metric="loc_null")["up"],4)
        self.assertEqual(lookup(metric="vis_alarm",subset="normal")["n"],4)

    def test_dispatcher_index_isolation(self):
        from lt import view_choice
        with tempfile.TemporaryDirectory() as tmp,patch.object(view_choice,"ROOT",Path(tmp)):
            base = Path(tmp)
            good = base/"runs"/"select"
            bad = base/"runs"/"recheck"
            index = base/"provenance/src-synthetic/jobs.json"
            for d in (index.parent,good,bad):
                d.mkdir(parents=True)
            c = gc.gp.plan("select","t320","negative",96)
            new(index,{good.name:c["label"],bad.name:"A10-recheck-negative-t320-384"})
            new(good/"config.json",dict(c,manifests=gc.rp.expected("select")))
            new(good/"exit.json",dict(status="passed"))
            (bad/"exit.json").write_text("must not parse")
            self.assertEqual(gc.jobs([c["label"]]),[good])

    def test_two_stages(self):
        rows,w,data,parts = fixture()
        events = []
        def cohort(stage):
            events.append("rows-"+stage)
            return [dict(r,group_id=stage+r["group_id"]) for r in rows],w
        def collect(a6,points,locks,rows,choice=None,a6_recheck=None):
            events.append("recheck" if choice else "select")
            if choice:
                chosen = gc.audit_receipt(choice,a6)
                keys = [tuple(k) for k in chosen["required"]]
                result = {k:data[k] for k in keys}
                return result,sources(result),[],{k:parts[k] for k in keys}
            self.assertIsNone(a6_recheck)
            return data,sources(data),[dict(n=192)],parts
        def run(d,path=None):
            args = ["lt.gradient_choice","--a6",str(a6),"--out",str(d)]
            if path:
                args += ["--recheck",str(path),"--a6-recheck",str(recheck)]
            with patch.object(sys,"argv",args),redirect_stdout(StringIO()):
                gc.main()
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root = Path(tmp)
            scores = root/"scores"
            a6 = scores/"a6"
            a6.mkdir(parents=True)
            base = {gc.fp.plan("recheck",a,gc.BASE,384)["label"]:gc.fr.sha([a,gc.BASE,384]) for a in gc.NETS}
            for obj,k,v in ((gc,"ROOT",root),(gc.gp,"prereg",lambda:None),
                            (gc,"locked_a6",lambda path:dict(evaluations=base)),(gc,"cohort",cohort),
                            (gc,"branches",lambda:({},{})),(gc,"collect",collect)):
                stack.enter_context(patch.object(obj,k,v))
            d = scores/"select"
            path = d/gc.RECEIPT
            recheck = scores/"absent"
            run(d)
            self.assertEqual(events,["rows-select","select"])
            new(recheck,{})
            run(scores/"recheck",path)
            self.assertEqual(events[2:],["rows-select","select","rows-recheck","recheck"])
            self.assertEqual(gc.read(scores/"recheck/summary.json")["choice"],gc.digest(path))
            data["t320","both",192]["ce"] *= 2
            recheck.unlink()
            with self.assertRaisesRegex(ValueError,"selection replay mismatch"):
                run(scores/"bad",path)
            self.assertEqual(events[-2:],["rows-select","select"])
            c = gc.audit_receipt(path,a6)
            c["evaluations"]["A10-recheck-both-t320-192"] = "a"*64
            path.unlink()
            new(path,c)
            with self.assertRaisesRegex(ValueError,"selection files"):
                gc.audit_receipt(path,a6)
            report = gc.read(d/"summary.json")
            report["outputs"][path.name] = gc.digest(path)
            (d/"summary.json").unlink()
            new(d/"summary.json",report)
            with self.assertRaisesRegex(ValueError,"wrong recheck"):
                gc.audit_receipt(path,a6)
