"""Synthetic CPU checks. No runs, training prompts or evaluation data required."""
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from lt import gradient_account as ga


def menu(field, state, mode):
    """A known analytical gradient and a saturated menu with undefined cosine."""
    visible = state == "visible"
    if field == "vis":
        ids, logits = ["No","Yes"], [0.,0.]
        g = [.5,-.5] if visible else [-.5,.5]
        loss = math.log(2.)
    else:
        ids, logits = [ga.ng.NONE,"a","b"], [0.,math.log(2.),0.]
        loss = math.log(2. if visible else 4.)
        if visible:
            g = [.25,-11/24,5/24] if mode in ("positive","both") else [.25,-.5,.25]
        else:
            g = [-.75,.5,.25] if mode=="positive" else [-.75,.375,.375]
            if mode == "matched_negative":
                g = [v*math.sqrt(28/27) for v in g]
    target = int(visible)
    q = dict(letters=ids, option_ids={k:k for k in ids}, target=target)
    saturated = [1000.*(i==target) for i in range(len(ids))]
    return (ga.ng.measure(q,field,mode,logits,[v/24 for v in g],loss),
            ga.ng.measure(q,field,mode,saturated,[0.]*len(ids),0.))


class GradientAccount(unittest.TestCase):
    def test_registration(self):
        labels = [j["label"] for j in ga.read(ga.CONFIG)["jobs"]]
        ids = [f"20261228T101700Z-gpu41-{i:032x}" for i in range(8)]
        cards = {i:dict(action="train", status="passed", label=k, run_id=i)
                 for i,k in zip(ids,labels)}
        digest = {ga.CONFIG:ga.gp.TRAIN_SHA, ga.ng.TRAINING:ga.ng.LOCK}
        with patch.object(ga.gp, "prereg"), patch.object(ga, "digest", side_effect=digest.__getitem__), \
             patch.object(ga, "jobs", return_value=list(map(Path, ids))), \
             patch("lt.rate_training.read", side_effect=lambda p: cards[p.stem]):
            self.assertEqual(ga.roster(None), dict(zip(labels,ids)))
            self.assertEqual(ga.roster(ids[::-1]), dict(zip(labels,ids)))
            for bad in (ids[:-1], [ids[0]]*8, ["../bad"]):
                with self.assertRaises(ValueError):
                    ga.roster(bad)
            for field,value in (("status","incomplete"),("action","eval"),("label","other")):
                with patch.dict(cards[ids[0]],{field:value}), self.assertRaises(ValueError):
                    ga.roster(ids)

    def test_block_survives_resume(self):
        # Stop a fragment mid-block. Reuse one support throughout and one prompt per field.
        tally = ga.Blocks()
        row = dict(camera=1, support_group_ids=["normal"], support_sha256s=["b"],
                   questions={k:dict(prompt=k) for k in ("vis","type","loc")})
        item = dict(ce=[.1,.2,.3], route="global", k=64, slots=[{},{}],
                    supports=["ref"], lengths=[100,101,102])
        with patch.object(ga.sl,"fingerprint",return_value="synthetic"):
            for first,last in ((0,60),(60,192)):
                for i in range(first*8,last*8):
                    tally.observe(dict(row,group_id=i,rgb_sha256=str(i)),
                                  dict(item,view_id=i,qids=[3*i,3*i+1,3*i+2]))
        self.assertEqual(list(tally.windows),[96,192])
        self.assertNotEqual(tally.windows[96]["input_trace"], tally.windows[192]["input_trace"])
        for block in tally.windows.values():
            ga.expect(block, objects=768, images=768, refs=1, ref_objects=1, visual_inputs=768,
                      qids=2304, questions=2304, prompts=3, query_tokens=2304*64, ref_tokens=2304*16)

    def test_gradient_slices(self):
        for mode in ga.ng.MODES:
            groups = {}
            for field in ("vis","type","loc"):
                for state, n in ga.STATES.items():
                    ordinary, saturated = menu(field,state,mode)
                    groups[field+"_"+state] = [ordinary]*(288*n)+[saturated]*(96*n)
            audit = dict(mode=mode, label="test", arch="t320",
                         gradients={k:ga.ng.summarize(v) for k,v in groups.items()})
            rows = list(ga.gradient_rows(audit,groups))
            self.assertEqual(len(rows),45)
            totals = [r for r in rows if r["first"]==1 and r["last"]==384]
            self.assertEqual(sum(r["n"] for r in totals),9216)
            self.assertEqual(sum(r["treated"] for r in totals),6144 if mode=="both" else 3072)
            for r in rows:
                if r["first"]==289:
                    ga.expect(r,cosine_n=0,cosine=None)
                elif r["treated"]:
                    self.assertGreater(r["shift"],0)
                    if mode == "matched_negative":
                        self.assertAlmostEqual(r["abs_norm_delta"],0)
                    else:
                        self.assertLess(r["norm_delta"],0)
            groups["type_normal"].pop()
            with self.assertRaisesRegex(ValueError,"coverage"):
                list(ga.gradient_rows(audit,groups))

    def test_control_and_cost(self):
        def weights(x):
            return {"up.weight":torch.tensor([x],dtype=torch.float32)}
        control = {t:weights(t) for t in [0,*ga.ng.STEPS]}
        candidate = {t:weights(-2*t) for t in control}
        runs = [dict(run="first"), dict(run="last")]
        audit = dict(arch="m512", inputs="x", stream="s", first_ce="ce", steps=384,
                     mode="negative", runs=runs)
        windows = {(scope,t):{} for scope in ("prefix","block") for t in ga.ng.STEPS}
        history = [dict(grad=5., up=3., down=4., seconds=2.,ce=1.,lr=1e-4)]*384
        def report(ref):
            return list(ga.trajectory("test",audit,ref,candidate,control,history,windows,dict(gpu_s=800)))
        rows = report(audit)
        self.assertEqual(len(rows),8)
        self.assertEqual(sum(r["gpu_s"] or 0 for r in rows),800)
        self.assertEqual(sum(r["step_s"] for r in rows if r["scope"]=="block"),768)
        for r in rows:
            n = r["steps"]
            ga.expect(r, baseline="A2-original", run="last", grad_rms=5.,nonzero_lr_grad=n,
                      measured_changes=None, move_norm=2*n, move_control=n, move_ratio=2.,
                      move_cosine=-1., move_separation=3*r["last"])
        with self.assertRaisesRegex(ValueError,"mismatch"):
            report(dict(audit,inputs="other"))
        candidate[0] = weights(1)
        with self.assertRaisesRegex(ValueError,"starting weight"):
            report(audit)
        for changed in ({"grad":0.},{"lr":0.},{"lr":2e-4}):
            with self.assertRaisesRegex(ValueError,"inactive"):
                ga.metrics([dict(history[0],**changed)])


if __name__ == "__main__":
    unittest.main()
