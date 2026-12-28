import os
from pathlib import Path
import unittest

import numpy as np
import torch

from lt import signal_split_audit as a
from lt import signal_split as s


def config(mode):
    return dict(split_signal=s.config(mode),readout=s.quad.config(s.FEATURE),feature=s.FEATURE,
                slots=[0],ref_k=[16],taps=[16],side=448,k=64,arch="m512",init="dummy",
                routes=["wide"],require_cache=True,deterministic=True,action="eval")


def slot(mode):
    idx = list(range(64))
    score = float(s.vis.logits([.3],s.head("peak")))
    p = float(s.vis.sigmoid(score))
    meta = dict(name="wide",k=64,hw=[16,16],evidence=s.FEATURE,control="aligned",flip=None,
                quadrant_signal=s.quad.config(s.FEATURE),selected_wide=[.3]*64,preference=[1.,1.,-1.,-1.],
                split_signal=dict(**s.config(mode),score=score,probability=p,applied=p,intervention=None))
    q = dict(idx=idx,sources=[[i] for i in idx],meta=meta,feature_sha256="a"*64)
    x = torch.full((64,8),2*p-1)
    sig = a.direction(q,mode)
    return dict(q,signal_sha256=a.tensor_hash(sig),map_sha256=a.tensor_hash(x),
                extra_sha256=a.tensor_hash(torch.cat([x,sig],1)))


class Audit(unittest.TestCase):
    def test_interaction(self):
        y = np.array([[2,5,1,8,-1,7,6,8],[2,5,1,4,1,7,6,8]],float)
        e = a.effects(y,s.MODES)
        np.testing.assert_array_equal(e["interaction"],[4,0])
        np.testing.assert_array_equal(e["direction"],[5,3])
        np.testing.assert_array_equal(e["image"],[1,-1])
        np.testing.assert_array_equal(e["center_minus_local"],[9,3])

    def test_channel_identity(self):
        common = {}
        for mode in ("peak_off","peak_center","peak_local"):
            a.audit_slot(slot(mode),mode,common)
        q = slot("peak_center")
        for key in ("feature_sha256","map_sha256","signal_sha256","extra_sha256"):
            with self.assertRaises(ValueError):
                a.audit_slot(dict(q,**{key:"x"}),"peak_center",common)
        q["meta"]["split_signal"]["intervention"]="reflect"
        with self.assertRaises(ValueError):
            a.audit_slot(q,"peak_center",common)

    def test_count_centering_and_bf16(self):
        torch.manual_seed(14)
        m = a.Comparison(a.Adapter("m512"),s.FEATURE)
        s.configure(m,config("peak_center"))
        torch.nn.init.normal_(m.content_up.weight,std=.015)
        z = torch.randn(64,3584).bfloat16()
        x = torch.ones(64,13)
        ids = torch.arange(64)//50
        x[:,9:] = torch.nn.functional.one_hot(ids,4)
        stats = a.components(m,z,x,ids,True)
        self.assertGreater(stats["raw_mean"],.001)
        self.assertLess(stats["signal_mean"],1e-7)
        self.assertGreater(stats["rounded_mean"],stats["signal_mean"])
        self.assertAlmostEqual(stats["spatial_rank"],1.,places=5)
        self.assertEqual(stats["max_keys"],50)
        with self.assertRaisesRegex(ValueError,"projection"):
            a.components(m,z,x,ids,False)
        x[:,8:] = 0.
        self.assertEqual(a.components(m,z,x,ids,True)["changed"],0.)

    def test_real_menus_with_simulated_answers(self):
        panels = a.w.load_panels(Path(os.environ["LT_ROOT"])/"manifests",("dev1","dev2"),1,[])
        rows = panels["dev1"][:30]
        pred = {m:{} for m in s.MODES}
        for row in rows:
            for q in row["questions"].values():
                for m in pred:
                    opts = [q["option_ids"][l] for l in q["letters"]]
                    i = (q["target"]+int(m=="peak_off"))%len(opts)
                    pred[m][q["question_id"]] = dict(option_order=opts,pred=q["letters"][i],
                                                       logits=[float(j==i) for j in range(len(opts))])
        slots = [dict(meta=dict(preference=[-1.,1.,-1.,1.]))]*len(rows)
        data = list(a.estimates(rows,slots,pred,50,1))
        e = next(x for x in data if (x["metric"],x["group"],x["term"])==("loc_hit","visible","direction_at_peak"))
        self.assertEqual((e["up"],e["down"],e["estimate"]),(e["n"],0,1))
        self.assertFalse(any(x["metric"]=="cue_actual" for x in data))

    @unittest.skipUnless(os.getenv("N3_AUDIT_W2"),"W2 training and first tune cache")
    def test_registered_w2(self):
        root = Path(os.environ["LT_ROOT"])
        plan = a.read(a.PLAN)
        d = root/"runs"/plan["jobs"][0]["parents"][0]
        origin = Path(plan["jobs"][0]["init"])
        _,ledger,_ = a.receipt(origin.parent,"train")
        self.assertEqual(a.digest(origin),a.w.A2)
        self.assertEqual(ledger[origin.name]["sha256"],a.w.A2)
        base = torch.load(origin,map_location="cpu",weights_only=False)["weights"]
        tune,_,_ = a.w.load_manifest(root/"manifests/tune.jsonl",a.w.FIELDS,[])
        tok = a.Tokenizer.from_file(str(a.w.fo.TOKENIZER))
        wp = a.read(a.w.PLAN)
        job = next(dict(wp["common"],**j) for j in wp["jobs"] if j["label"]=="W2-64-unit")
        model,queries,_ = a.training(root,d,job,a.OLD,tune,tok,base,{})
        a.w.verify_signals(queries,"unit",64,True)
        for q in queries:
            a.audit_slot(q,a.OLD,{})
        x = next(a.sample(tune,{a.OLD:queries},{a.OLD:model}))
        self.assertLess(x["preference_error"],1e-4)
        self.assertGreater(x["rounded_between"],0.)
        # Exercise all eight hooks on identical, already fitted nonzero projections.
        # These are CPU implementation checks, not N3-trained coefficients.
        from lt.routes_map_extract import load
        from lt.routes import Routes
        from lt.host import slot_info
        r = tune[0]
        pair = Routes(load(r["view_id"],r["image_sha256"])[0],
                      [load(r["support_view_ids"][0],r["support_sha256s"][0])[0]])
        common = {}
        for mode in s.MODES:
            c = config(mode)
            m = a.Comparison(a.Adapter("m512"),s.FEATURE)
            m.load_state_dict(model.state_dict())
            s.configure(m,c)
            q = pair.route("wide",64)
            s.apply(pair,q,c,m)
            rec = slot_info([q])[0]
            a.audit_slot(rec,mode,common)
            result = next(a.sample(tune[:1],{mode:[rec]},{mode:m}))
            self.assertTrue(result["exact_extra"])
            self.assertEqual(result["changed"]==0.,mode.endswith("_off"))
            if mode.endswith("_center"):
                self.assertLess(result["signal_mean"],1.e-6)
                self.assertGreater(result["rounded_mean"],1.e-8)
