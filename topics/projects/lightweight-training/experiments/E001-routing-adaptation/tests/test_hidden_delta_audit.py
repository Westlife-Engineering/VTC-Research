"""Pure CPU fixtures for K8. Never read K8 training or evaluation directories."""
from copy import deepcopy
import unittest

import torch

from lt import hidden_delta as op, hidden_delta_audit as a
from lt.score_io import NONE


class Objectives(unittest.TestCase):
    def test_physical_targets(self):
        h=torch.randn(3,3,16,3584,generator=torch.Generator().manual_seed(6)).bfloat16()
        # Synthetic length drift and a blind prefix.
        h[1]=(h[0].float()+.04*h[1]).bfloat16()
        h[2,:,:2]=h[1,:,:2]
        perm=list(op.permutation())
        t=a.targets(h,perm,2)
        self.assertEqual(t["blind_delta"],0.)
        self.assertGreater(t["blind_permute"],0.)
        self.assertAlmostEqual(t["blind_common"],t["blind_spatial"])
        with self.assertRaisesRegex(ValueError,"blind prefix"):
            a.targets(h,perm,3)
        self.assertAlmostEqual(t["delta"],t["spatial"]+t["common"])
        self.assertAlmostEqual(t["permute"],t["delta"])
        self.assertNotEqual(t["direct"],t["delta"])
        for m in a.MODES:
            for student in (h[0],h[2]):
                _,_,s=op.losses(student,h,m,t["delta"])
                a.check_stats(s,t,m,t["delta"])
                for key in ("goal","primary","energy","dot","target_dot","penalty"):
                    with self.assertRaises(ValueError):
                        a.check_stats({**s,key:s[key]+.1},t,m,t["delta"])
        with self.assertRaisesRegex(ValueError,"derangement"):
            a.targets(h,list(range(16)))

    def test_penalty_sign_and_bound(self):
        t=dict(delta=1.,reverse=1.,direct=1.,drift=.00001,common=.5,spatial=.5)
        s=dict(energy=1.,movement=1.,dot=1.,primary=0.,exact=0,goal=1.,penalty=4.,target_dot=-1.)
        a.check_stats(s,t,"reverse",1.)
        for mode in ("delta","direct"):
            with self.assertRaises(ValueError):
                a.check_stats(s,t,mode,1.)
        with self.assertRaisesRegex(ValueError,"penalty vs target"):
            a.check_stats(dict(s,target_dot=-.9),t,"reverse",1.)
        with self.assertRaisesRegex(ValueError,"Cauchy"):
            a.check_stats(dict(s,goal=.5),t,"common",1.)

    def test_probe(self):
        x=[dict(norms=dict(task=t,delta=g,active=0.),cos=dict(delta=.6,active=None))
           for t,g in [(9.,1.),(3.,8.),(1.,5.)]]
        med,w=a.coefficient(x)
        self.assertEqual(med,dict(task=3.,delta=5.))
        self.assertAlmostEqual(w,.18)
        self.assertEqual(a.coefficient([x[0]]*3)[1],1.)
        x[1]["cos"]["active"]=.2
        with self.assertRaises(ValueError):
            a.coefficient(x)

    def test_aggregate_and_gradient(self):
        u=dict(step=1,hidden_weight=.25,lr=.001,ce=.5,penalty=.2,objective=.55,grad=1.,up=1.,down=0.)
        batch=[dict(ce=[.2,.5,.8],hidden=dict(penalty=.2))]*8
        a.step_check(1,u,batch,.25)
        for k in ("down","objective","hidden_weight","penalty","ce","grad","lr"):
            with self.assertRaises(ValueError):
                a.step_check(1,{**u,k:.01},batch,.25)

    def test_task_mismatch(self):
        ck={i:dict(weights="same",moments="same",checkpoint="different") for i in a.STEPS}
        xs=[dict(ce=[.1],slots=["slot"])]*2
        u=[dict.fromkeys(a.GRADS,1.)]
        self.assertTrue(a.replay(xs,xs,u,u,ck,ck)["ok"])
        other=deepcopy(ck)
        other[24]["moments"]="changed"
        y=[xs[0],dict(xs[1],ce=[.2])]
        result=a.replay(y,xs,[dict(u[0],grad=1.5)],u,ck,other)
        self.assertFalse(result["ok"])
        self.assertEqual(result["differences"]["ce"]["first_index"],1)
        self.assertEqual(result["differences"]["update_grad"]["first_step"],1)
        self.assertEqual(result["checkpoint_mismatches"],[(24,"moments")])


def fake_data():
    panels={"dev1":[],"dev2":[]}
    ref={}
    for panel,rows in panels.items():
        for product in range(3):
            for visibility in ("visible","normal","invisible"):
                group=panel+"-"+str(product)+"-"+visibility
                questions={}
                for f in a.FIELDS:
                    qid=group+f
                    choices=["Yes","No"] if f=="vis" else ["q","p",NONE]
                    letters=list("ABC"[:len(choices)])
                    target=0 if visibility=="visible" else len(choices)-1
                    questions[f]=dict(question_id=qid,target=target,letters=letters,
                        answer=letters[target],option_ids=dict(zip(letters,choices)))
                    ref[qid]=dict(pred="A",first_id=1,field=f,option_order=choices,logits=[4,3,2][:len(choices)])
                rows.append(dict(group_id=group,category=product,visibility=visibility,questions=questions))
    arms={m+"_"+v:deepcopy(ref) for phase,m in (*a.OLD.values(),*a.EVAL.values()) for v in a.variants(phase,m)}
    return panels,arms


class Deployment(unittest.TestCase):
    def test_matrix_and_pairs(self):
        panels,arms=fake_data()
        self.assertEqual(len(arms),54)
        # Tied concrete letters can retain a correct first symbol while failing strict localization.
        arms["delta_aligned"]["dev1-0-visibleloc"]["logits"]=[4,4,3]
        arms["task_aligned"]["dev1-1-visibleloc"].update(pred="C",first_id=3,logits=[1,2,4])
        tables=a.summarize(panels,arms,128,1)
        self.assertEqual(len(tables["primary"]),45)
        p={r["metric"]:r for r in tables["primary"]
           if r["effect"]=="delta_minus_task_aligned" and r["panel"]=="pooled"}
        self.assertEqual((p["loc_hit"]["up"],p["loc_hit"]["down"]),(1,0))
        self.assertEqual((p["loc_strict"]["up"],p["loc_strict"]["down"]),(1,1))
        self.assertEqual(p["joint_strict"]["net"],0)
        self.assertEqual(p["singles"]["net"],1)
        self.assertEqual(p["loc_hit"]["products"],3)
        self.assertTrue(all(x["before"]+x["up"]-x["down"]==x["after"] for x in tables["effects"]))

    def test_numeric_vs_replay(self):
        _,arms=fake_data()
        arms["task_zero"]["dev1-0-visibleloc"]["logits"]=[4,3,1]
        x=[r for r in a.endpoints(arms) if r["changed"]]
        self.assertEqual({r["boundary"] for r in x},{"numeric","replay"})
        self.assertTrue(all(r["first_changed"]==0 for r in x))
        del arms["cross_reverse"]["dev1-0-visibleloc"]
        with self.assertRaisesRegex(ValueError,"coverage"):
            list(a.endpoints(arms))


if __name__=="__main__":
    unittest.main()
