from collections import defaultdict
from copy import deepcopy
import os
import unittest

import numpy as np

from lt import key_depth_audit as k


class Audit(unittest.TestCase):
    def test_factorials(self):
        a = np.array([[0,2,1,7,4,3,1,2],[0,0,0,0,0,0,0,0]],float)
        effects = {name:right-left for name,(left,right) in k.contrasts(a).items()}
        for name,x in dict(inner1=2,inner4=6,suffix_core=1,suffix_open=5,interaction=4,
                           early_mean=3.5,late_mean=2.5,half_interaction=1,early_minus_late=1,
                           core4_minus_short=-1,suffix_core_minus_short=0).items():
            np.testing.assert_array_equal(effects[name],[x,0])
        np.testing.assert_allclose(effects["early_mean"]+effects["late_mean"],effects["inner4"])

    def test_layout_and_layer_numbering(self):
        from lt import key_depth, depth_trace
        self.assertEqual(k.REPLAY,depth_trace.REPLAY)
        self.assertEqual(depth_trace.SOURCES["key_depth"],k.digest(k.k1.EXP/"lt/key_depth.py"))
        self.assertEqual((key_depth.VERSION,tuple(key_depth.ARMS)),("depth-v1",k.MODES))
        row = dict(view_id="q",support_view_ids=["r"])
        groups = k.k1.pool_groups(448,16)
        ref = dict(idx=[g[0] for g in groups],sources=groups,meta=dict(name="pool",k=16,hw=[16,16],grid=[4,4]))
        core = list(range(0,64,4))
        locks = defaultdict(dict)
        for n,idx in ((16,core),(64,list(range(64)))):
            q = dict(idx=idx,sources=[[i] for i in idx],feature_sha256="a"*64,
                     meta=dict(name="div",k=n,hw=[16,16]))
            t = dict(id=1,view_id="q",route="div",slots=[ref,q],positions=["a","b","c","d"])
            k.k1.layout(row,t,"div",n,"native"+str(n),locks)
        for mode in k.MODES:
            plan = k.policy(mode,core)
            layers = plan["open_layers"]
            self.assertEqual(layers,depth_trace.OPEN[mode])
            self.assertEqual(layers,[i for i,v in enumerate(key_depth.schedule(mode)) if v=="open"])
            if mode=="early4":
                self.assertEqual(layers,list(range(14)))
            if mode=="late4":
                self.assertEqual(layers,list(range(14,28)))
            self.assertEqual(plan["inner_gain"],1)
            t["route"] = "div__"+mode
            q["meta"]["key_depth"] = plan
            k.layout(row,t,"div",mode,locks)
            for key in ("core","gain","inner_gain","active","open_layers"):
                bad = deepcopy(t)
                bad["slots"][1]["meta"]["key_depth"][key] = None
                with self.assertRaisesRegex(ValueError,"schedule"):
                    k.layout(row,bad,"div",mode,locks)
        with self.assertRaises(ValueError):
            k.layout(row,dict(t,positions=["d"]*4),"div","late4",locks)

    def test_replay_all_candidates(self):
        x = dict(first_id=1,pred="A",logits=[3.,1.],field="vis",question_id="a",target=0,
                 option_order=["Yes","No"],prompt_sha256="hash",kq=64,kr=[16],kextra=0,
                 support_view_ids=["r"],length=126,group_id="a",view_id="q",object_id="1")
        y = {str(i):dict(x,question_id=str(i)) for i in range(1536)}
        self.assertEqual(k.exact(y,deepcopy(y)),1536)
        for diff in (dict(logits=[3.,1.001]),dict(first_id=0),dict(option_order=["No","Yes"])):
            z = dict(y)
            z["10"] = dict(z["10"],**diff)
            with self.assertRaisesRegex(ValueError,"K1 replay"):
                k.exact(y,z)

    @unittest.skipUnless(os.getenv("K4_HISTORY"),"K1/K2 registered predictions")
    def test_historical_chain(self):
        panels,arms,_,meta = k.history()
        self.assertEqual(len(meta["runs"]),20)
        # Fixtures from the old runs test table arithmetic only. They do not predict K4.
        for w in k.k1.WEIGHTS:
            for r in k.k1.ROUTES:
                for m,alias in dict(**k.REPLAY,core4="tail4_16",early4="tail",late4="compensate").items():
                    arms[w,r,m] = arms[w,r,alias]
        tables = k.summarize(panels,arms,20,42)
        self.assertTrue(all(r["max_abs"]==0 for r in tables["endpoints"] if r["padded"]=="core4"))
        self.assertEqual(len(tables["paths"]),4*192*5)
        self.assertTrue(any(r["effect"]=="interaction" and r["metric"]=="AUROC" for r in tables["effects"]))
