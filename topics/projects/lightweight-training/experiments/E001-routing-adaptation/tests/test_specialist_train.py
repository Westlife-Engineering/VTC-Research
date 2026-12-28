"""Synthetic A13 training receipts and negative controls. CPU only."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from lt import specialist_train as st
from lt.worker import optimizer


class Train(unittest.TestCase):
    def test_exact(self):
        src = dict(commit="commit",source_hash="hash",source_dir="dir",soft_limit=1580)
        spec = dict(require_cache=True,seed=42,routes=["wide"],k=16,epochs=1,lr=.00005)
        c = dict(src,**spec)
        st.exact(c,spec)
        for change in (dict(k=64),dict(routes=["div"]),dict(require_cache=1),dict(epochs=True),
                       dict(lr=.0001),dict(soft_limit=1620),dict(schedule="constant"),dict(resume="a")):
            with self.assertRaises(ValueError):
                st.exact(dict(c,**change),spec)

    def test_reset(self):
        model = torch.nn.ModuleDict(dict(up=torch.nn.Linear(2,2)))
        shapes = {k:p.shape for k,p in model.state_dict().items()}
        for lr in st.RATES.values():
            opt,sched = optimizer(model,lr)
            initial = dict(weights=model.state_dict(),opt=opt.state_dict(),scheduler=sched.state_dict())
            st.state_check(initial,shapes,lr,0)
            for k in ("model","opt","scheduler","lr"):
                v = deepcopy(initial)
                if k=="model":
                    v["weights"]["up.weight"].zero_()
                elif k=="opt":
                    v["opt"]["state"][0] = {"step":384}
                elif k=="scheduler":
                    v["scheduler"]["last_epoch"] = 384
                else:
                    v["opt"]["param_groups"][0]["initial_lr"] *= 2
                self.assertRaises(ValueError,st.state_check,v,shapes,lr,0)

    def test_chain_and_gradient(self):
        def fixture(i):
            row = dict(group_id=str(i),view_id=str(i),rgb_sha256=str(i),camera="c",support_view_ids=["v"],
                       support_sha256s=["s"],support_group_ids=["g"],questions={
                           f:dict(prompt=f,question_id=f+str(i)) for f in st.fp.SINGLES})
            item = dict(i=i,epoch=0,view_id=str(i),k=16,route="wide",supports=["v"],
                        qids=[f+str(i) for f in st.fp.SINGLES])
            return row,item
        rows,stream = zip(*(fixture(i) for i in range(16)))
        pool = [list(g) for g in st._bins(16,16,4,4)]
        slots = [dict(idx=[g[0] for g in pool],sources=pool,
                      meta=dict(name="pool",hw=[16,16],k=16,grid=[4,4]),feature_sha256="a"*64),
                 dict(idx=list(range(16)),sources=[[i] for i in range(16)],
                      meta=dict(name="wide",hw=[16,16],k=16),feature_sha256="b"*64)]
        cfg = dict(panels=[st.PANEL],routes=["wide"],k=16)
        with tempfile.TemporaryDirectory() as tmp, patch.object(st.sl,"training",return_value=rows), \
             patch.object(st.fr,"offsets",return_value=[0,1,20]):
            history,book = [],st.Exposure()
            for i in range(2):
                d = Path(tmp)/str(i)
                d.mkdir()
                log = [dict(v,step=i,lengths=[50]*3,ce=[1,2,3],slots=slots) for v in stream[i*8:i*8+8]]
                u = dict(step=i+1,lr=.0001,grad=3.,up=1.,down=1.,elapsed=2,peak=10,seconds=1.,ce=2.)
                def run():
                    with gzip.open(d/"inputs.jsonl.gz","wt") as f:
                        for row in log:
                            f.write(json.dumps(row)+"\n")
                    (d/"updates.jsonl").write_text(json.dumps(u)+"\n")
                    return st.sl.process(d,cfg,stream,i,i+1,[.0001]*2,history,book,None)
                if i==0:
                    for change in (dict(k=64),dict(route="div"),dict(lengths=[51]*3),dict(qids=["w"]*3)):
                        old = log[0]
                        log[0] = dict(old,**change)
                        self.assertRaises(ValueError,run)
                        log[0] = old
                    book = st.Exposure()
                self.assertEqual(run(),{"wide":8})
            self.assertEqual([v["step"] for v in history],[1,2])
            self.assertEqual(len(book.layouts),16)
            self.assertEqual(book.summary()["qids"],48)
            self.assertRaises(ValueError,st.sl.update,dict(u,up=0),2,.0001,[2.]*8,False)
            self.assertRaises(ValueError,st.sl.update,dict(u,ce=1),2,.0001,[2.]*8,False)

    def test_matched(self):
        reports = {}
        for a in st.ARCHES:
            for r in st.ROUTES:
                for m in st.RATES:
                    saved = {v:dict(model=(a,r,m,v) if v else a) for v in (0,*st.STEPS)}
                    reports[a,r,m] = dict(arch=a,route=r,layouts=r,first_losses=a,first=a,
                                          saved=saved,references=1,features=r)
        st.compare(reports)
        for field in ("layouts","first","first_losses","references","features"):
            v = deepcopy(reports)
            v["m512","wide","base"][field] = "changed"
            self.assertRaises(ValueError,st.compare,v)
