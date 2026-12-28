import os
from pathlib import Path
import unittest

import numpy as np

from lt import reliability_cross as x


class Cross(unittest.TestCase):
    def test_contrasts(self):
        c = {n:np.array(v) for n,v in x.CONTRASTS.items()}
        self.assertTrue(all(v.sum()==0 for v in c.values()))
        for a,b,d in (("deploy_G","deploy_U","interaction"),("train_G","train_U","interaction"),
                      ("train_U","train_O","train_U_minus_O"),("train_G","train_O","train_G_minus_O")):
            np.testing.assert_array_equal(c[a]-c[b],c[d])
        np.testing.assert_array_equal(c["deploy_mean"]+c["train_mean"],c["diagonal"])
        np.testing.assert_array_equal(c["train_U_minus_O"],c["GU-GO"]-c["UU-UO"])

    def test_gate_identity(self):
        # A linear response in each image, greater sensitivity at higher coefficients.
        g = np.array([.75,.25])
        y = np.array([[3.,2.,-1.],[5.,3.5,3.]])
        f = x.split(x.shrinkage(y,g,["p","p"]).mean(0))
        self.assertEqual((f["observed"],f["uniform"],f["alignment"],f["residual"]),(-1.25,-1.5,.25,0))
        self.assertEqual((f["within_product"],f["between_products"]),(.25,0))
        y[1,1] += 1
        a = x.shrinkage(y,g,["p","q"])
        s = x.split(x.w.fo.bootstrap(a,["p","q"],100,3))
        np.testing.assert_allclose(s["observed"],s["uniform"]+s["alignment"]+s["residual"])
        np.testing.assert_allclose(s["between_products"],s["alignment"])
        self.assertEqual(x.split(a.mean(0))["residual"],.5)

    def test_closed_gate_retains_vector(self):
        idx,p = [0,10,132,140],[1.,-1.,1.,-1.]
        slot = dict(idx=idx,meta=dict(preference=p,flip="off"),feature_sha256="1"*64,
                    map_sha256="2"*64,extra_sha256="3"*64,adapted_sha256="4"*64,
                    signal_sha256=x.w.follow.signal_hash(idx,p,0))
        inv = {}
        x.verify_slots(("unit","off"),4,[slot],inv)
        x.verify_slots(("gap","off"),4,[dict(slot,adapted_sha256="0"*64)],inv)
        for broken in (dict(map_sha256="9"*64),dict(signal_sha256=x.w.follow.signal_hash(idx,p,1)),
                       dict(signal_sha256=x.w.follow.signal_hash(idx,[0.]*4,0)),dict(extra_sha256="5"*64)):
            with self.assertRaises(ValueError):
                x.verify_slots(("gap","off"),4,[dict(slot,**broken)],inv)

    def test_response(self):
        q = {n:dict(answer="B",question_id=n,option_ids=dict(A="No",B="Yes")) for n in x.w.FIELDS}
        pred = {n:dict(pred="B",option_order=["No","Yes"],logits=[2.,1.]) for n in q}
        a = dict(actual=-1,forced=0,logits=[4.,3.,4.,1.],blank=5.,type_ok=True,yes=True)
        v = dict(cue=0,truth=1,tie=False)
        y = x.outcome(v,a,dict(questions=q),pred)
        self.assertEqual(y["cue_vs_truth"],1.)
        self.assertEqual(y["cue_fraction"],.5)
        self.assertTrue(y["cue_forced"] and not y["cue_strict"] and not y["cue_actual"])
        self.assertEqual((y["actual_state"],y["forced_state"]),("none","cue"))
        self.assertNotIn("truth_margin",x.outcome(dict(v,truth=-1),a,dict(questions=q),pred))
        self.assertNotIn("cue_margin",x.outcome(dict(v,tie=True),a,dict(questions=q),pred))

    def test_group_bootstrap(self):
        answers = {c:dict(cue_vs_truth=j,actual_state="cue",forced_state="other") for j,c in enumerate(x.CELLS)}
        samples = [dict(k=64,subset="visible",truth=1,cue=2,tie=False,g=.5,product=p,answers=answers)
                   for p in ("p","q","q")]
        tables = x.summarize(samples,80,42)
        item = next(i for i in tables["effects"] if i["subset"]=="old_wrong" and i["contrast"]=="diagonal")
        self.assertEqual([item[n] for n in ("products","n","up","down","value","lo","hi")],[2,3,3,0,4,4,4])
        self.assertTrue(all(v["n"]==3 for v in tables["transitions"]))

    @unittest.skipUnless(os.environ.get("W2_HISTORY_TEST")=="1","registered W2 diagonals")
    def test_diagonals(self):
        root = Path(os.environ["LT_ROOT"])
        samples,meta = x.load(root,None)
        self.assertEqual(len(meta["runs"]),4)
        js = x.read(x.CONFIG)
        for r in meta["runs"]:
            k,t = r["k"],r["train"]
            c = x.read(root/"runs"/r["receipt"]["run"]/"config.json")
            for j in js["jobs"]:
                if j["parents"]!=[r["receipt"]["run"]]:
                    continue
                job = dict(js["common"],**j)
                parent = dict(train=dict(run=Path(c["init"]).parent.name),eval=r["receipt"])
                new = {a:b for a,b in c.items() if a!="w2"}
                new.update(job)
                new["parents"] = j["parents"]+c["parents"]
                d = new["label"].split("-")[-1]
                x.scope(new,parent,c,job,d)
                with self.assertRaises(ValueError):
                    x.scope(dict(new,seed=43),parent,c,job,d)
        for k,count,change in ((64,48,-.091),(16,47,-.040)):
            wrong = [v for v in samples if v["k"]==k and v["truth"]>=0 and v["truth"]!=v["cue"]]
            self.assertEqual(len(wrong),count)
            self.assertAlmostEqual(np.mean([v["answers"]["gap","gap"]["cue_vs_truth"]-
                                            v["answers"]["unit","unit"]["cue_vs_truth"] for v in wrong]),change,3)
            for t,hits,unique in (("unit",79,125),("gap",80,126)) if k==64 else (("unit",74,134),("gap",70,133)):
                pos = [v["answers"][t,t] for v in samples if v["k"]==k and v["truth"]>=0]
                self.assertEqual(sum(y["truth_actual"] for y in pos),hits)
                self.assertEqual(sum(y["truth_strict"] for y in pos),unique)
        # Duplicate each diagonal across coefficients as a null test, never as W2x data.
        for v in samples:
            v["answers"] = {(t,d):v["answers"][t,t] for t,d in x.CELLS}
        tables = x.summarize(samples,2000,20261228)
        for e in tables["effects"]:
            if e["contrast"]=="interaction":
                self.assertAlmostEqual(e["value"],0.)
            if (e["subset"],e["metric"],e["contrast"])==("old_wrong","cue_vs_truth","diagonal"):
                bounds = (-.150,-.023) if e["k"]==64 else (-.087,.017)
                np.testing.assert_allclose([e["lo"],e["hi"]],bounds,atol=.0005)

    @unittest.skipUnless(os.environ.get("W2_HISTORY_TEST")=="1","frozen W2 projections")
    def test_off_with_learned_map(self):
        import torch
        from lt.evidence import Comparison
        from lt.host import Adapter, WIDTH
        from lt.learn import model_hash
        root = Path(os.environ["LT_ROOT"])
        old,_ = x.history(root)
        with torch.no_grad():
            model = Comparison(Adapter("m512"),"w1_shape_q_local")
            for parent in old.values():
                tr = parent["train"]
                path = root/"runs"/tr["run"]/"step-00048.pt"
                self.assertEqual(x.digest(path),tr["hashes"][path.name])
                model.load_state_dict(torch.load(path,map_location="cpu",weights_only=False)["weights"])
                self.assertEqual(model_hash(model),tr["models"]["48"])
                z = torch.zeros(16,WIDTH,dtype=torch.bfloat16)
                extra = torch.ones(16,13)
                extra[:,8] = 0
                extra[:,9:] = torch.eye(4).repeat(4,1)
                expected = model.base(z).float()+model.up(torch.nn.functional.gelu(model.down(extra[:,:8])))
                closed = model(z,extra)
                self.assertTrue(torch.equal(closed,expected.to(z.dtype)))
                self.assertFalse(torch.equal(closed,model.base(z)))
                extra[:,8] = 1
                self.assertFalse(torch.equal(closed,model(z,extra)))
