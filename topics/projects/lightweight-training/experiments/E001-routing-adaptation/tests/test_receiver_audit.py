"""CPU controls only. Never reads worker directories."""
from copy import deepcopy
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn

from lt import receiver as r, receiver_audit as ar
from lt.host import slot_info
from lt.routes import route


class ReceiverAudit(unittest.TestCase):
    def test_grid_and_registration(self):
        ar.check_source(ar.EXP)
        s = ar.read(ar.EXP/"configs/i1-smoke.json")
        self.assertEqual(len(ar.SMOKE),3)
        self.assertEqual(len(ar.TRAIN),8)
        for j in s["jobs"]:
            cfg = dict(**s["common"],**j,side=448,slots=[0],ref_k=[16],taps=[16],seed=42,start=0,stride=1,
                       parents=[],commit="",source_hash="",source_dir="",env_hash="",soft_limit=1580,
                       manifests={str(ar.MANIFEST):ar.WARM},model_revision=ar.REVISION,dataset_revision=ar.REAL,
                       precision="BF16 host / FP32 adapter",attention="sdpa",timeout_seconds=1740)
            self.assertEqual(ar.config(cfg,"smoke"),(j["arch"],"kl"))
            for change in (dict(seed=43),dict(resume="/missing"),dict(k=64),dict(teacher="fake")):
                with self.assertRaises(ValueError):
                    ar.config(dict(cfg,**change),"smoke")
        with patch.object(ar,"read",return_value=dict(run_id="invalid")):
            with self.assertRaisesRegex(ValueError,"unregistered"):
                ar.registered(Path("missing"),"train")

    def test_draws(self):
        row = dict(view_id="x",group_id="g",support_view_ids=["s","y"],
                   questions={k:{"question_id":k} for k in ar.SINGLES})
        for i in range(768):
            item = ar.draw(i,row)
            self.assertEqual({k:item[k] for k in r.view(i,768)},r.view(i,768))
        for mode in ("grid","full","fps","random"):
            item = dict(route=mode,k=256 if mode=="full" else 51,draw_seed="1337")
            z = torch.arange(256.).view(-1,1)
            self.assertEqual(ar.indices(z,item),r.select(z,item))

    def test_identity_and_kl(self):
        sig = dict(host_before="a"*64,host_after="a"*64,initial="b"*64,bare="b"*64,final="c"*64,
                   reload="c"*64,teacher="d"*64,step_replay=True,frozen=True,changed=.01)
        ar.identity(sig,"a"*64,"d"*64,{})
        for change in (dict(step_replay=False),dict(host_after="f"*64),dict(initial="e"*64),
                       dict(teacher="c"*64),dict(changed=0),dict(reload="d"*64)):
            with self.assertRaises(ValueError):
                ar.identity(dict(sig,**change),"a"*64,"d"*64,{})
        x = dict(ce=[.5]*3,kl=[.125]*3)
        for mode,loss in (("task",.5),("kl",.125),("joint",.625)):
            self.assertEqual(ar.losses(dict(x,objective=[loss]*3),mode),(.5,loss))
            with self.assertRaises(ValueError):
                ar.losses(dict(x,objective=[.3]*3),mode)

    def test_adam_reconstruction(self):
        m = nn.Module()
        m.down = nn.Linear(4,3)
        m.up = nn.Linear(3,4)
        nn.init.zeros_(m.up.weight)
        nn.init.zeros_(m.up.bias)
        opt,sched = ar.worker.make_optimizer(m,dict(lr=ar.LR,schedule_steps=96))
        def snapshot(step):
            return deepcopy(dict(step=step,weights=m.state_dict(),opt=opt.state_dict(),scheduler=sched.state_dict()))
        before = snapshot(0)
        ar.verify_adam(before,dict(up=0.,down=0.))
        updates = []
        for i in range(2):
            for k,p in m.named_parameters():
                p.grad = torch.full_like(p,.1 if "up" in k else .025*i)
            grad = float(torch.nn.utils.clip_grad_norm_(m.parameters(),float("inf")))
            updates.append(dict(step=i+1,grad=grad,up=.1*16**.5,down=.025*i*15**.5,
                                seconds=1.,peak=1,lr=opt.param_groups[0]["lr"]))
            opt.step()
            sched.step()
            after = snapshot(i+1)
            g = ar.gradient_trace(updates)[-1]
            ar.verify_adam(after,g,before["weights"])
            with self.assertRaisesRegex(ValueError,"second moment"):
                ar.verify_adam(after,dict(g,up=g["up"]*2))
            bad = deepcopy(after)
            bad["weights"]["down.bias"][0] += .1
            with self.assertRaisesRegex(ValueError,"displacement"):
                ar.verify_adam(bad,g,before["weights"])
            before = after


@unittest.skipUnless(os.environ.get("LT_I1_CPU")=="1","requires locked training source and cache")
class ReceiverPanel(unittest.TestCase):
    def test_all_views(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        rows,order,tok = ar.panel()
        refs,signatures = {},[]
        for row,item in zip(rows,order,strict=True):
            q,_ = ar.cached(row["view_id"],row["image_sha256"])
            sid = row["support_view_ids"][0]
            if sid not in refs:
                z,info = ar.cached(sid,row["support_sha256s"][0])
                ref, = slot_info([route("pool",dict(hw=(16,16),z=z),[],16)])
                self.assertEqual(ar.reference(z),ref)
                refs[sid] = ref,info
            slots = [refs[sid][0],*slot_info([r.view_slot(q,item)])]
            view = ar.features(row,item,json.loads(json.dumps(slots)),refs,tok)
            self.assertEqual(len(view["positions"]),3)
            signatures.append(slots[1]["idx"])
        self.assertEqual(len(refs),120)
        self.assertEqual(ar.signature(signatures),"4ce7e098166034994db50564404abd95bf82b74e269d5529e6ce1aa3e252e50e")


if __name__=="__main__":
    unittest.main()
