"""CPU-only contract tests for the A7 training audit."""
from copy import deepcopy
import unittest

import torch

from lt import fit_training as base
from lt.rate_training import (CANDIDATES, RATES, assigned, audit, compare_rate, exposures, roster)


class RateChecks(unittest.TestCase):
    def test_pinned_roster(self):
        parents, jobs = roster()
        self.assertEqual(len(parents), 8)
        self.assertEqual({(j["arch"],j["lr"]) for j in jobs.values()},
                         {(a,v) for a in base.PARAMS for v in RATES.values()})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            assigned([], jobs)
        with self.assertRaisesRegex(ValueError, "training ID"):
            assigned(["../wrong"], jobs)

    def test_real_rates_in_logs(self):
        losses = [[0.5]*3]*8
        u = dict(step=1, grad=1., up=1., down=0., ce=0.5)
        for lr in RATES.values():
            verifier = audit(lr)
            self.assertEqual(verifier.update(dict(u,lr=lr),1,losses)["lr"],lr)
            with self.assertRaisesRegex(ValueError,"lr"):
                verifier.update(dict(u,lr=base.LR),1,losses)
        self.assertEqual(base.LR, 1e-4)
        self.assertEqual(audit(5e-5).LR, 5e-5)
        with self.assertRaises(ValueError):
            audit(9e-5)

    def test_adamw_and_schedule(self):
        for lr in RATES.values():
            p = torch.nn.Parameter(torch.zeros(2))
            opt = torch.optim.AdamW([p],lr=lr,weight_decay=0.)
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
            p.grad = torch.tensor([1.,0.])
            opt.step()
            sch.step()
            snap = dict(arch="tiny",step=1,stream="s",weights={"up.weight":p.detach()},
                        opt=opt.state_dict(),scheduler=sch.state_dict())
            verifier = audit(lr)
            args = ("tiny", 1, "s", {"up.weight":p.shape})
            state = verifier.snapshot(snap,*args)
            verifier.verify_norms(state["second"], [dict(grad=1.,up=1.,down=0.)])
            for section in ("opt","scheduler"):
                changed = deepcopy(snap)
                if section == "opt":
                    changed["opt"]["param_groups"][0]["lr"] = 1e-4
                else:
                    changed["scheduler"]["_last_lr"] = [1e-4]
                with self.assertRaises(ValueError):
                    verifier.snapshot(changed,*args)

    def test_exposure_order(self):
        rows = [dict(group_id=f"g{i}", view_id=f"v{i}", support_view_ids=["ref"],
                     questions={f:{"question_id":f+str(i)} for f in base.FIELDS[:3]}) for i in range(8)]
        stream = [base.presentation(r,i,0,base.ROUTES[i%3]) for i,r in enumerate(rows)]
        steps = [dict(step=1)]
        exposures(steps,stream,rows)
        self.assertEqual(steps[0]["groups"].split(),[r["group_id"] for r in rows])
        for key, value in (("route","other"),("qids",[]),("supports",["wrong"])):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,"item"):
                exposures(steps,[dict(stream[0],**{key:value}),*stream[1:]],rows)
        with self.assertRaises(ValueError):
            exposures(steps,stream[::-1],rows)

    def test_cross_rate_invariants(self):
        a = dict(arch="m512",inputs="a",stream="b",label_counts="c",first_ce="d",
                 first_gradients=dict(ce=0.5,grad=1.,up=1.,down=0.),
                 saved={s:dict(weights=str(s)) for s in (0,*CANDIDATES)})
        b = deepcopy(a)
        for s in CANDIDATES:
            b["saved"][s]["weights"] += "x"
        compare_rate(a,b)
        for key in ("arch","inputs","stream","label_counts","first_ce","first_gradients"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,key):
                compare_rate(a,dict(b,**{key:"changed"}))
        with self.assertRaisesRegex(ValueError,"unchanged"):
            compare_rate(a,a)
        b["saved"][0]["weights"] = "wrong"
        with self.assertRaisesRegex(ValueError,"initial"):
            compare_rate(a,b)
