"""Small CPU-only fixtures for the A6 trajectory audit."""
from copy import deepcopy
import unittest

import torch

from lt.fit_training import (LR, ROUTES, cases, compare, observed, presentation, segment,
                             snapshot, update, verify_norms)


def make_slot(name, k):
    n = 256//k if name == "pool" else 1
    anchors = list(range(0, n*k, n))
    return dict(meta=dict(name=name, hw=[16, 16], k=k), idx=anchors,
                sources=[list(range(i, i+n)) for i in anchors], feature_sha256="a"*64)


def make_event():
    row = dict(view_id="x", support_view_ids=["r", "s"],
               questions={k: dict(question_id=k) for k in ("vis", "type", "loc")})
    item = presentation(row, 0, 0, ROUTES[0])
    return item, dict(**item, lengths=[120, 135, 182], ce=[0.3, 0.5, 0.7], step=0,
                      slots=[make_slot("pool", 16), make_slot("global", 64)])


class FitTraining(unittest.TestCase):
    def test_roster_and_compare(self):
        self.assertEqual(len(cases(True)), 6)
        self.assertEqual(len(cases(False)), 12)
        reports = {}
        for label, (arch, mode) in cases(False).items():
            steps = (0, 96) if label.startswith("A2") else (0, 24, 48, 96)
            saved = {s: dict(weights=arch+str(s), opt=arch, scheduler=s, file=label) for s in steps}
            reports[label] = dict(arch=arch, mode=mode, prefix_inputs=0, first_ce=1,
                                  prefix_ce=arch, prefix_updates=arch, inputs=mode, stream=mode, label_counts=mode,
                                  saved=saved)
        compare(reports)
        for key in ("first_ce", "prefix_ce", "prefix_updates", "stream", "inputs", "label_counts"):
            other = deepcopy(reports)
            other["A6-repeat-t320"][key] = "changed"
            with self.assertRaises(ValueError):
                compare(other)
        for key in ("weights", "opt", "scheduler"):
            other = deepcopy(reports)
            other["A6-original-m128"]["saved"][24][key] = "other"
            with self.assertRaisesRegex(ValueError, key):
                compare(other)

    def test_layout_and_identity(self):
        expected, event = make_event()
        sig, _ = observed(event, expected, 0)
        other = deepcopy(event)
        other["slots"][0]["feature_sha256"] = "1"*64
        self.assertNotEqual(sig, observed(other, expected, 0)[0])
        for k, v in (("step", 1), ("route", "div"), ("supports", ["s"]),
                     ("qids", ["vis", "loc", "type"]), ("epoch", 1), ("i", 1),
                     ("ce", [0.1, float("nan"), 0.8]), ("ce", [1.0, 1.0])):
            with self.subTest(k=k), self.assertRaises(ValueError):
                observed(dict(event, **{k:v}), expected, 0)
        event["slots"][1]["idx"][0] = 1
        with self.assertRaisesRegex(ValueError, "visual budget"):
            observed(event, expected, 0)

    def test_aggregation_and_gradients(self):
        losses = [[0.25, 0.5, 0.75]] * 8
        u = dict(step=1, grad=2., down=0., up=1., lr=LR, ce=0.5)
        self.assertEqual(update(u, 1, losses), u)
        for k, v in (("grad", float("inf")), ("up", 0), ("down", 1), ("lr", LR*2),
                     ("ce", 0.501), ("step", 2)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                update(dict(u, **{k:v}), 1, losses)
        history = [u] + [dict(u, step=i, down=1) for i in range(2, 10)]
        history[-1].update(grad=21, down=0)
        s = segment(history, losses*9, 0, 9)
        self.assertEqual((s["labels"], s["ce_type"], s["grad_flags"], s["down_zeros"]),
                         (216, 0.5, "9", 1))

    def test_adam_norm_match(self):
        updates = [dict(grad=3., up=2., down=0.), dict(grad=5., up=4., down=1.)]
        moments = dict(grad=.009*.999+.025, up=.004*.999+.016, down=.001)
        self.assertLess(max(verify_norms(moments, updates).values()), 1e-10)
        with self.assertRaisesRegex(ValueError, "Adam/log mismatch down"):
            verify_norms(dict(moments, down=.002), updates)

    def test_saved_state(self):
        # Real AdamW state, tiny CPU shapes. No model, data or serialized checkpoint needed.
        p = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW([p], lr=LR, weight_decay=0.)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)

        def state(step):
            return dict(arch="synthetic", step=step, stream="stream", weights={"up.weight": p},
                        opt=opt.state_dict(), scheduler=sched.state_dict())

        def verify(v):
            return snapshot(v, "synthetic", v["step"], "stream", {"up.weight": p.shape})

        a = verify(state(0))
        p.grad = torch.ones_like(p)
        opt.step()
        sched.step()
        b = verify(state(1))
        self.assertNotEqual(a["weights"], b["weights"])
        with self.assertRaisesRegex(ValueError, "nonzero initial residual"):
            initial = state(0)
            initial["opt"]["state"] = {}
            initial["scheduler"].update(last_epoch=0, _step_count=1)
            verify(initial)
        wrong = state(1)
        wrong["scheduler"]["last_epoch"] = 0
        with self.assertRaisesRegex(ValueError, "last_epoch"):
            verify(wrong)
        wrong = state(1)
        wrong["opt"]["state"][0]["step"] = torch.tensor(3.)
        with self.assertRaisesRegex(ValueError, "optimizer step"):
            verify(wrong)


if __name__ == "__main__":
    unittest.main()
