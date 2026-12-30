import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from e002 import inc_shared as run,inc_shared_check as audit
from e002.runlog import tensor_digest


class TestSharedFlow(unittest.TestCase):
    def test_gradients_require_an_unchanged_trace(self):
        q=dict(kind="binary",truth_letter="Yes",menu={})
        g=torch.arange(12*3584,dtype=torch.float32).reshape(12,3584)
        grad_bytes=g.numpy().tobytes()
        v=g.double().norm(dim=1)
        data=dict(target="Yes",rivals=["No"],source_view="recipient",margin=0.,
                  scores={"Yes":-math.log(2.),"No":-math.log(2.)},offset=0,
                  grad_norm=float(v.norm()),grad_row_norm=v.tolist(),grad_abs_max=float(g.abs().max()),
                  grad_sha256=tensor_digest(g),selection=dict(template_sha256="template",
                  pos_sha256="positions",embeds_sha256="activations"))
        row=dict(view_id="recipient",row_hashes=["-","-","checked","-"])
        with patch.object(audit,"packet",return_value={}):
            cache={}
            for _ in range(2):
                actual=audit.nomination(q,data,row,grad_bytes,cache,None,{})
                self.assertTrue(torch.equal(actual,g))
            for wrong in (dict(margin=.4),dict(grad_row_norm=[1]*12),dict(offset=1),
                          dict(rivals=["Yes"]),dict(target="No"),dict(source_view="elsewhere")):
                with self.assertRaises(ValueError):
                    audit.nomination(q,dict(data,**wrong),row,grad_bytes,{},None,{})
            with self.assertRaises(ValueError):
                audit.nomination(q,data,row,grad_bytes[:-1],{},None,{})

    def test_concrete_excludes_none(self):
        z=dict(A=1.,B=-1.,C=2.,D=-.2)
        q=dict(kind="type",truth_letter="C",menu=dict(A="no-visible-defect",B="x",C="y",D="z"))
        u,v,_=audit.measures(q,z)
        self.assertAlmostEqual(u,2.-math.log(math.exp(-1.)+math.exp(-.2)))
        a,b,_=audit.measures(q,dict(z,A=9.))
        self.assertEqual(u,a)
        self.assertAlmostEqual(v-b,8.)
        c,d,_=audit.measures(dict(q,truth_letter="A"),z)
        self.assertEqual(c,-d)
        self.assertEqual(d,v)
        self.assertEqual(audit.measures(dict(kind="binary",truth_letter="No"),{"Yes":-5.,"No":-1.}),
                         (4.,-4.,"No"))

    def test_assignment_keeps_cycles_together(self):
        rows={}
        for i in range(18):
            for j in range(4 if i<8 else 3):
                pid=f"p{i}-{j}"
                rows["R1",pid]=dict(role="visible",product=str(i),pair_id=pid)
        with patch.object(run.source12,"index",return_value=rows):
            ids=run.job_ids(None)
        self.assertEqual(len(ids),62)
        by={k:v for v in range(9) for k in ids[v::9]}
        for n in range(18):
            self.assertEqual(len({v for i,v in by.items() if i.split("-")[0]==f"p{n}"}),1)

    def test_missing_one_region_excludes_the_pair(self):
        def questions(view):
            complete=["binary","type","location"]
            return [dict(kind=k) for k in (complete[:-1] if view.startswith("missing") else complete)]
        pairs=[]
        for i in range(18):
            for a in range(5):
                for j in range(4):
                    pid=f"{i}:{a}:{j}"
                    pairs.append(dict(product=str(i),camera=str(a),pair_id=pid,
                        visible=dict(view_id=("missing" if i<10 and j==3 else "v")+pid),
                        normal=dict(view_id="n"+pid)))
        s=SimpleNamespace(pairs=pairs,manifest_sha256=audit.X_MANIFEST,questions_of=questions)
        trials,chosen,excluded=run.source12.population(s)
        self.assertEqual(len(chosen),18)
        self.assertEqual(len(excluded),10)
        self.assertFalse(set(excluded)&set(trials))
        self.assertTrue(all(p!=d and p.split(":")[:2]==d.split(":")[:2] for p,d in trials.items()))
