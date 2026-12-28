"""CPU-only checks of the DScale10 objective and evidence on disk or in memory."""
import os
from statistics import fmean
import unittest

import torch

from lt import tilt_train as t


def fixtures():
    parents = {}
    for i,a in enumerate(t.ARCHES):
        checkpoints = {str(step):dict(run=f"20261228T000000Z-gpu41-{i:032x}",file=f"{step:064x}",
                                      model=f"{step+i:064x}") for step in (576,672)}
        parents[a] = dict(checkpoints=checkpoints,stream="locked",full_exposure={"objects":5376})
    w = (1.,1.,1.,1.,.25,1.,1.75,1.)*96
    weights = dict(soften=w,sharpen=tuple(2-x for x in w))
    return parents,weights,t.grid(parents,weights)


class Tilt(unittest.TestCase):
    def test_recipes(self):
        parents,weights,spec = fixtures()
        jobs = t.recipes(spec)
        self.assertEqual(set(jobs), {f"DScale10-{m}-{a}" for m in t.MODES for a in t.ARCHES})
        for label,job in jobs.items():
            parent = parents[job["arch"]]["checkpoints"]["576"]
            self.assertEqual(job["parents"],[parent["run"]])
            self.assertEqual(job["tilt_fork_sha256"],parent["file"])
            self.assertTrue(job["tilt_fork"].endswith("/step-00576.pt"))
            self.assertEqual(job["tilt_weights_sha256"],t.ft.state_hash(weights[job["tilt_mode"]]))
            cfg = dict(job,commit="x",source_hash="x",source_dir="x",soft_limit=1580)
            t.exact(cfg,job)
            for edit in (dict(resume="x"),dict(tilt_fork="x"),dict(tilt_fork_sha256="x"),
                         dict(parents=[]),dict(tilt_train=1),dict(tilt_mode="x"),dict(label=label+"x"),
                         dict(tilt_weights_sha256="x"),dict(start=1536),dict(slots=[0,1]),
                         dict(routes=["pool"]),dict(fields=["vis"]),dict(seed=0),dict(soft_limit=1600),
                         dict(save_steps=[600,672]),dict(lr=5e-5),dict(panels=["warm"])):
                with self.assertRaises(ValueError):
                    t.exact(dict(cfg,**edit),job)

    def test_three_question_gradient(self):
        weights = fixtures()[1]["soften"][:8]
        values = torch.arange(24,dtype=torch.float32).reshape(8,3).requires_grad_()
        losses = [t.contribution(row,w) for row,w in zip(values,weights,strict=True)]
        loss = sum(losses)
        self.assertAlmostEqual(loss.item(),fmean(w*fmean(row) for row,w in zip(values.tolist(),weights)))
        loss.backward()
        expected = torch.tensor(weights)[:,None].expand_as(values)/24.
        torch.testing.assert_close(values.grad,expected)
        for ce,w in ((values[0,:2],1.),(values[0],0.),(values[0],-1.)):
            with self.assertRaises(ValueError):
                t.contribution(ce,w)

    def test_weight_invariants(self):
        w = fixtures()[1]["soften"]
        self.assertEqual(t.intervention(w),577)
        self.assertEqual(t.intervention((1.,)*8+w[8:]),578)
        self.assertEqual(t.validate_weights(w)["changed"],192)
        for bad in (w[:-1],list(w),(1.,)*768,(float("nan"),)+w[1:],
                    (.25,)+w[1:8]+(1.75,)+w[9:]):
            with self.assertRaises(ValueError):
                t.validate_weights(bad)

    def test_match(self):
        event = dict(i=1536,ce=[1.,.5,.25],slots=[dict(feature_sha256="a")],qids=["v","t","l"])
        menu = dict(candidates=[dict(target=0,prompt_sha256="b")])
        original = (event,menu)
        t.match(event,menu,original,True)
        t.match(dict(event,ce=[0.,0.,0.]),menu,original,False)
        for changed,altered,strict in ((dict(event,i=0),menu,False),(dict(event,slots=[]),menu,False),
                                        (event,{},False),(dict(event,qids=["v","l","t"]),menu,False),
                                        (dict(event,ce=[.5,.5,.25]),menu,True)):
            with self.assertRaises(ValueError):
                t.match(changed,altered,original,strict)

    def test_step(self):
        raw = [1.]*7+[2.]
        weighted = [1.]*6+[.25,3.5]
        u = dict(step=577,ce=fmean(raw),objective=fmean(weighted),grad=5.,up=3.,down=4.,lr=t.ft.LR,
                 param_norm=10.,update_norm=1.,relative_update=.1,seconds=1.,peak=32,elapsed=5.)
        control = dict(u,grad=6.)
        t.verify_step(u,577,raw,weighted,control,577)
        for edit in (dict(ce=2.),dict(objective=u["ce"]),dict(grad=6.),dict(step=578),
                     dict(update_norm=0.),dict(lr=.0),dict(grad=float("nan"))):
            with self.assertRaises(ValueError):
                t.verify_step(dict(u,**edit),577,raw,weighted,control,577)
        with self.assertRaises(ValueError):
            t.verify_step(u,577,raw,weighted,control,578)

    def test_motion(self):
        state = dict(weights={"x":torch.tensor([10.])},opt={"param_groups":[dict(lr=t.ft.LR)]},
                     scheduler=dict(last_epoch=576,_step_count=577),**dict.fromkeys(t.RNG,"same"))
        end = dict(state,weights={"x":torch.tensor([11.])},scheduler=dict(last_epoch=672,_step_count=673))
        trajectory = [dict(update_norm=.02,param_norm=10.+i/96) for i in range(96)]
        self.assertEqual(t.movement(state,end,trajectory)["norm"],1.)
        for edit in (dict(gpu="x"),dict(torch="x"),dict(opt={"param_groups":[]}),dict(scheduler={}),
                     dict(weights={"x":torch.tensor([15.])})):
            with self.assertRaises(ValueError):
                t.movement(state,dict(end,**edit),trajectory)
        with self.assertRaises(ValueError):
            t.movement(state,end,trajectory[:-1])

    def test_group(self):
        parents,weights,spec = fixtures()
        reports = {}
        for i,(label,c) in enumerate(t.recipes(spec).items()):
            a,m = c["arch"],c["tilt_mode"]
            reports[label] = dict(label=label,arch=a,mode=m,weights=t.validate_weights(weights[m]),
                steps=96,first_change=577,stream="locked",full_exposure=parents[a]["full_exposure"],
                prefix=parents[a]["checkpoints"]["576"],control=parents[a]["checkpoints"]["672"],
                suffix=dict(events=768,objects=768,images=768,qids=2304,questions=2304,input_trace="x"),
                state=dict(weights=str(i)),saved=dict(model=str(i),run=i),distance_to_control=1.)
        t.compare(reports,parents,weights,spec)
        label,other,*_ = reports
        with self.assertRaises(ValueError):
            t.compare({k:r for k,r in reports.items() if k!=other},parents,weights,spec)
        for edit in (dict(steps=95),dict(control=reports[other]["control"]),dict(first_change=578),
                     dict(saved=reports[other]["saved"]),dict(distance_to_control=0.),
                     dict(suffix=dict(reports[label]["suffix"],input_trace="z"))):
            with self.assertRaises(ValueError):
                t.compare({**reports,label:dict(reports[label],**edit)},parents,weights,spec)

    @unittest.skipUnless(os.getenv("TILT_CHECK_ORIGINAL")=="1","requires DScale3 training evidence")
    def test_training_evidence(self):
        spec,rows,refs,weights = t.prepare()
        self.assertEqual(len(t.recipes(spec)),4)
        for arch,ref in refs.items():
            self.assertEqual(ref["initial"]["step"],576)
            self.assertEqual(ref["control"]["step"],672)
            t.sl.verify_state_checks(t.provenance(ref,weights["soften"])["checks"],{"label":"DScale10-soften-"+arch},576)
            self.assertEqual(ref["suffix"]["input_trace"],
                             "0855883579d319b24a4e3a0d247b2999dedde4e58b4ee3abffc56363a9692a0c")
            for mode,values in weights.items():
                # Exercise all 768 checks in memory on the historical inputs. No training or files.
                events = [(dict(event,weight=w),menu) for (event,menu),w in
                          zip(t.pairs(ref["path"],t.OFFSET),values,strict=True)]
                updates = []
                for i,u in enumerate(ref["history"][576:]):
                    part = events[8*i:8*i+8]
                    objective = fmean(fmean(v["ce"])*v["weight"] for v,_ in part)
                    updates.append(dict(u,objective=objective,grad=u["grad"]*(1.1 if i==0 else 1.)))
                bad = [(dict(events[0][0],weight=.25),events[0][1])]+events[1:]
                with self.assertRaises(ValueError):
                    t.trace(bad,rows,ref,values,updates)
                self.assertEqual(t.trace(events,rows,ref,values,updates),ref["suffix"])


if __name__=="__main__":
    unittest.main()
