"""K1 independent policy, numerical endpoint and paired factor checks. CPU fixtures only."""
from collections import defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from lt import key_access_audit as ka


class KeyAudit(unittest.TestCase):
    def test_jobs(self):
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as folder:
            root=Path(folder)
            dirs=[]
            for job in ka.read(ka.CONFIG)["jobs"]:
                d=root/job["label"]
                d.mkdir()
                dirs.append(d)
                job["parents"].append(Path(job["init"]).parent.name)
                (d/"config.json").write_text(json.dumps(job))
            self.assertEqual(len(ka.jobs(root,dirs[::-1])),12)
            with self.assertRaises(ValueError):
                ka.jobs(root,[dirs[0]]*8)

    def test_geometry_policy_drift(self):
        idx=list(range(0,128,2))
        core=idx[:16]
        self.assertEqual(ka.policy(idx,core,"offset")["active"],idx[32:48])
        self.assertEqual(ka.policy(idx,core,"rest")["active"],idx[16:])
        self.assertEqual(ka.policy(idx,core,"uniform")["gain"],.25)
        self.assertEqual(ka.policy(idx,idx[::4],"offset")["overlap"],16)
        with self.assertRaises(ValueError):
            ka.policy(idx,core[:-1]+[127],"both")
        groups=ka.pool_groups(448,16)
        ref=dict(sources=groups,idx=[g[0] for g in groups],meta=dict(name="pool",grid=[4,4],hw=[16,16],k=16))
        locks=defaultdict(dict)
        row=dict(view_id="q",support_view_ids=["r"])
        for name in ka.ARMS:
            ids=core if name=="native16" else idx
            meta=dict(name="div",k=len(ids),hw=[16,16])
            if name in ka.POLICIES:
                meta["key_access"]=ka.policy(idx,core,name)
            q=dict(idx=ids,sources=[[i] for i in ids],meta=meta,feature_sha256="0"*64)
            t=dict(view_id="q",id=1,route="div",slots=[ref,q],positions=["ok"])
            ka.layout(row,t,"div",len(ids),name,locks)
        for attr in ("policy","scope","overlap","gain","active","core"):
            bad=deepcopy(t)
            bad["slots"][1]["meta"]["key_access"][attr]=None
            with self.assertRaises(ValueError):
                ka.layout(row,bad,"div",64,"uniform",locks)
        with self.assertRaises(ValueError):
            ka.layout(row,dict(t,positions=["changed"]),"div",64,"uniform",locks)

    def test_factor_direction_and_product_resampling(self):
        x=np.zeros((3,1,len(ka.ARMS)))
        for name,y in (("both",0),("tail",2),("inner",3),("dense",9)):
            x[0,0,ka.ARMS.index(name)]=y
        groups=["p","p","q"]
        reps=ka.bootstrap(x.reshape(3,-1),groups,300,42).reshape(300,1,-1)
        stats={v["effect"]:v for v in ka.estimates(x.mean(0),reps,["x"],{},x)}
        self.assertAlmostEqual(stats["inner"]["delta"],4/3)
        self.assertAlmostEqual(stats["tail"]["delta"],5/3)
        self.assertAlmostEqual(stats["interaction"]["delta"],4/3)
        self.assertEqual(stats["interaction"]["up"],1)
        self.assertEqual(stats["interaction"]["lo"],0)
        self.assertEqual(stats["interaction"]["hi"],2)

    def test_numeric_endpoint_tie(self):
        row=dict(visibility="visible",mask_pixels=1,questions={})
        arms={k:{} for k in ka.ARMS}
        for f in ka.FIELDS:
            order=["Yes","No"] if f=="vis" else ["AK","BX",ka.NONE]
            letters=["A","B","C"][:len(order)]
            row["questions"][f]=dict(question_id=f,answer="A",letters=letters)
            for mode in ka.ARMS:
                changed=mode=="dense"
                arms[mode][f]=dict(option_order=order,logits=([1.,1.01 if changed else 1.,0.][:len(order)]),
                                   pred="B" if changed else "A",first_id=2 if changed else 1)
        records=list(ka.endpoints([row],arms,{}))
        loc=next(v for v in records if v["field"]=="loc" and v["mode"]=="dense")
        self.assertEqual(loc["lost"],1)
        self.assertEqual(loc["concrete_changed"],1)
        self.assertEqual(loc["first_changed_on_native_tie"],1)
        self.assertAlmostEqual(loc["max_abs"],.01)


if __name__=="__main__":
    unittest.main()
