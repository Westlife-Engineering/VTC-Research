from copy import deepcopy
from functools import lru_cache
from io import StringIO
import json
import os
import unittest

import numpy as np
import torch

from lt import binding_train_audit as a
from lt.learn import stream
from lt.routes_map_extract import load


def model(layout):
    torch.manual_seed(42)
    return a.bs.BindingAdapter(a.Adapter("m512"),layout)


class Audit(unittest.TestCase):
    def test_each_order_and_ties(self):
        rows = [dict(view_id=str(i),questions=dict(type=dict(semantic_answer=t),loc=dict(semantic_answer="upper-left")))
                for i,t in enumerate(("AK","BX"))]
        arm = {}
        for i in (0,1):
            for field in ("type","loc"):
                q = rows[i]["questions"][field]["semantic_answer"]
                for side in ("forward","reverse"):
                    arm[str(i),field,side] = q,[float(k==q) for k in a.swap.MENUS[field]]
        y = arm["0","type","reverse"][1]
        y[1] = 1.
        y[4] = 10.
        arm["0","type","reverse"] = a.NONE,y
        x = {f:a.decisions(rows,arm,f) for f in ("type","loc")}
        r = a.pair_scores(rows,arm,np.array([[0,1]]),"type",x)
        for k in ("both_strict_forward","both_unique_mean","direction"):
            self.assertEqual(r[k][0],1)
        for k in ("both_strict_reverse","four_actual","four_strict","eight_strict","eight_actual"):
            self.assertFalse(r[k][0])

    def test_paired_bootstrap(self):
        records = [(("i","j"),"A",[0,0,1,0,0,0,0,0]),(("i","k"),"A",[0]*8),
                   (("h","w"),"B",[0,0,0,1,0,0,0,0])]
        data = list(a.summaries({("O5_pairs","type","four_strict"):records},200,20261228))
        e = next(x for x in data if x["term"]=="peak_split_minus_peak_repeat")
        self.assertEqual((e["n"],e["products"],e["views"],e["max_reuse"]),(3,2,5,2))
        self.assertEqual((e["up"],e["down"],e["lo"],e["hi"]),(1,1,-.5,1.))

    def test_checkpoint_lock(self):
        locks = {}
        for layout in a.bs.LAYOUTS:
            m = model(layout)
            params = [p for p in m.parameters() if p.requires_grad]
            state = dict(arch=m.name,weights=m.state_dict(),step=0,
                         opt=dict(param_groups=[dict(params=list(range(len(params))))]))
            a.checkpoint(state,m,m.base.state_dict(),locks)
            state["weights"]["content_up.weight"][0,0]=1.
            with self.assertRaises(ValueError):
                a.checkpoint(state,m,m.base.state_dict(),locks)


class Dummy:
    def __init__(self,tok):
        self.tok = tok

    @staticmethod
    @lru_cache(maxsize=16)
    def image(vid,sha):
        return load(vid,sha)[0]

    def images(self,r,*args,**kwargs):
        return a.bs.Routes(self.image(r["view_id"],r["image_sha256"]),
                           [self.image(r["support_view_ids"][0],r["support_sha256s"][0])])

    def pack(self,slots,q,m):
        slot = slots[1]
        result = m(slot["z"],slot["extra"])
        slot["adapted"] = result.detach()
        offsets = a.fo.tokens(self.tok,q["prompt"],1)
        positions = []
        for i,off in enumerate(offsets):
            start = 0 if i==0 else offsets[i-1]+1
            positions.append((torch.arange(start,off)+15*i).expand(3,-1))
            if i<2:
                idx = slots[i]["idx"]
                positions.append(torch.stack([idx*0,idx//16,idx%16])+off+15*i)
        pos = torch.cat(positions,dim=1)
        return range(pos.size(1)),pos,list(range(len(q["letters"]))),result

    @staticmethod
    def logits(batch):
        return torch.stack([p[3][:,:9].float().mean(0) for p in batch])


@unittest.skipUnless(os.environ.get("J3_AUDIT_CHECK")=="1","only J2 train and O5 frozen menus")
class Local(unittest.TestCase):
    def test_audit_actual_batch(self):
        path = a.ROOT/"manifests/j2_matched_384.jsonl"
        self.assertEqual(a.digest(path),a.bt.LOCK)
        rows = a.load_rows(path)
        spec = a.read(a.PLAN)
        locks = {}
        tok = a.Tokenizer.from_file(str(a.fo.TOKENIZER))
        host = Dummy(tok)
        for job in spec["jobs"]:
            c = dict(spec["common"],**job,slots=[0],ref_k=[16],side=448,taps=[16],seed=42,start=0,stop=None,
                     stride=1,manifests={str(path):a.bt.LOCK},init_sha256=a.bt.A2)
            l,t = c["binding_layout"],c["binding_task"]
            comp = a.assignments(rows,t)
            order = stream(rows,c)
            self.assertEqual([it["component"] for it in order],[comp.get(r["pair_id"]) for r in rows])
            if t=="split":
                self.assertEqual(a.Counter(comp.values()),dict(appearance=24,position=24))
            m = model(l)
            evidence = StringIO()
            losses,extra = a.bt.batch(host,m,rows,order[:8],c,0,evidence)
            items = [json.loads(x) for x in evidence.getvalue().splitlines()]
            mode = l+"_"+t
            ce,b,moved = a.audit_batch(rows[:8],items,0,comp,mode,tok,locks)
            self.assertAlmostEqual(ce,np.mean(losses),places=5)
            self.assertEqual((b,moved),(extra,0))
            i = next(i for i,x in enumerate(items) if x["extra"])
            if l in ("peak","spread"):
                torch.nn.init.normal_(m.content_up.weight,std=.1)
            probe = a.projection(m,rows[i],items[i]["slots"][1])
            self.assertEqual(probe["projected_rows"],4 if l in ("peak","spread") else 0)
            self.assertTrue(probe["cpu_same_extra"])
            for field in ("targets","map_sha256","p_sha256","t_sha256","sites_sha256"):
                changed = deepcopy(items)
                e = changed[i]["extra"]
                if field=="targets":
                    e[field][0] = -1
                else:
                    e["slots"][1]["meta"]["binding"][field] = "0"*64
                with self.assertRaises(ValueError):
                    a.audit_batch(rows[:8],changed,0,comp,mode,tok,locks)
        self.assertEqual(sum(a.selections(locks,rows[:8]).values()),8)

    def test_menus_and_pairs(self):
        _,rows = a.swap.panels(a.ROOT/"manifests",[])
        arm = {}
        for r in rows:
            for field,opts in a.swap.MENUS.items():
                y = a.swap.truth(r,field)
                for side in ("forward","reverse"):
                    arm[r["view_id"],field,side] = y,[float(q==y) for q in opts]
        out = a.summarize([],{},rows,{k:arm for k in a.ARMS},20,42)
        counts = {x["group"]:x["n"] for x in out["effects"] if x["term"]=="peak_split"
                  and x["metric"]=="four_strict" and x["estimate"]==1}
        self.assertEqual(counts,dict(type=95,loc=72))
