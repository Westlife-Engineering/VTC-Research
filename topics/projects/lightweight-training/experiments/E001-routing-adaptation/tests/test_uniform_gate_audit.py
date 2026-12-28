"""W3 gate provenance and paired estimands. Synthetic outcomes only."""
from copy import deepcopy
import unittest

import numpy as np

from lt import uniform_gate as op,uniform_gate_audit as a


def examples():
    out=[]
    for k in (16,64):
        for i in range(6):
            g=(i+1)/8
            vals=dict(gap=g,reverse=1-g,mean=.4,unit=1.,off=0.)
            v=dict(k=k,product=str(i),subset="visible",truth=0,cue=1,tie=False,gates=vals,
                   answers={},adapted={})
            for t,d in a.CELLS:
                gain=vals[d]
                pred=gain*(1+i/4)*(2 if t=="gap" else 1)
                name="cue" if pred>1. else "none"
                v["answers"][t,d]=dict(cue_vs_truth=pred,cue_strict=pred>0,cue_actual=name=="cue",
                    truth_actual=False,truth_strict=False,named=name=="cue",actual_state=name,forced_state="cue")
                v["adapted"][t,d]=str(gain)
            out.append(v)
    return out


class Audit(unittest.TestCase):
    def test_empirical(self):
        for k in (16,64):
            s,mean,_=op.calibrated(k)
            for sample in (s,(0.,.1,.2,.2,.3,.8,.8,.9)):
                for x in (0.,1.,*sample,*[(u+v)/2 for u,v in zip(sample,sample[1:])]):
                    self.assertAlmostEqual(a.reverse(np.array(sample),x),op.reverse_quantile(sample,x))
            self.assertEqual(len(s),384)

    def test_slot(self):
        for mode in ("mean","reverse"):
            s,mean,h=op.calibrated(16)
            pref=[.4,-.2,.3,-.7]
            old=dict(idx=list(range(16)),map_sha256="ab"*32,signal_sha256="ac"*32,
                     adapted_sha256="ad"*32,extra_sha256="ae"*32,meta=dict(preference=pref,
                     w2=dict(own=.3,applied=.3,gap=.3)))
            policy=dict(mode=mode,mean=mean)
            q=deepcopy(old)
            raw=mean if mode=="mean" else op.reverse_quantile(s,.3)
            q["meta"]["w2"]["applied"]=raw
            q["meta"]["uniform_gate"]=policy.copy()
            q.update(extra_sha256="01"*32,signal_sha256=a.w.follow.signal_hash(q["idx"],pref,raw))
            def verify(x):
                return a.clean_slot(x,old,dict(uniform_gate=policy),np.array(s))
            self.assertEqual(verify(q),float(np.float32(raw)))
            for name in ("map_sha256","signal_sha256","extra_sha256"):
                with self.assertRaises(ValueError):
                    verify(dict(q,**{name:old[name] if name!="map_sha256" else "00"*32}))
            q["meta"]["w2"]["own"]=mean
            with self.assertRaises(ValueError):
                verify(q)

    def test_estimates(self):
        samples=examples()
        tables=a.summarize(samples,100,42)
        self.assertEqual(len(tables["primary"]),24)
        values={v["contrast"]:v["value"] for v in tables["effects"] if v["metric"]=="cue_vs_truth"
                and v["subset"]=="old_wrong" and v["k"]==64}
        delta=np.mean([v["answers"]["unit","gap"]["cue_vs_truth"]-v["answers"]["unit","mean"]["cue_vs_truth"]
                       for v in samples])
        self.assertAlmostEqual(values["unit_gap_minus_mean"],delta)
        self.assertAlmostEqual(values["gap_minus_mean_interaction"],delta)
        for v in tables["line"]:
            if v["term"]=="residual":
                self.assertAlmostEqual(v["value"],0.,places=12)
        self.assertEqual(sum(v["n"] for v in tables["transitions"] if v["contrast"]=="unit_gap_minus_mean"
                             and v["k"]==64 and v["mode"]=="actual"),6)

    def test_nonidentical_distributions(self):
        samples=examples()
        avg=np.mean([v["gates"]["gap"] for v in samples])
        for v in samples:
            v["gates"]["mean"]=avg
        obs=list(a.distribution(samples,16,"test"))
        self.assertEqual(obs[1]["mean_minus_gap"],0.)
        self.assertGreater(obs[1]["wasserstein_gap"],0.)
        for v in samples:
            v["tie"]=True
        self.assertNotIn((64,"old_wrong"),a.subsets(samples))

    def test_config(self):
        plan=a.read(a.PLAN)
        self.assertEqual(set(plan),{"common","batch","jobs"})
        self.assertEqual(a.digest(a.PLAN),a.PLAN_SHA)
        self.assertEqual(a.digest(a.STATS),op.SHA)
        self.assertEqual(a.digest(a.EXP/"lt/uniform_gate.py"),a.CODE)
        with self.assertRaises(ValueError):
            a.grid([],{"job":{}})


if __name__=="__main__":
    unittest.main()
