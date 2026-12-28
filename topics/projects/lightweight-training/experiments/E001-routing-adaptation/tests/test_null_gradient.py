import io
import json
import random
import unittest
from unittest.mock import patch

import torch

from lt import null_gradient as ng


def toy(rng, visible):
    examples = []
    for count in (1, 4, 8):
        opts = ["No", "Yes"] if count == 1 else [ng.NONE, *range(count)]
        truth = opts[rng.randint(1, count) if visible else 0]
        rng.shuffle(opts)
        letters = list("ABCDEFGHI"[:len(opts)])
        q = dict(letters=letters, target=opts.index(truth), semantic_answer=truth,
                 option_ids=dict(zip(letters, opts)), question_id=str(count))
        examples.append(((None, None, rng.sample(range(20), len(opts))), q))
    return examples


def gradient(x, examples, mode):
    trace = io.StringIO()
    ce = ng.surrogate(x, examples, mode, trace)
    actual, = torch.autograd.grad(ce.mean()/8, x)
    record = json.loads(trace.getvalue())
    for f, (p,q), v, g, loss in zip(ng.worker.SINGLES, examples, record["logits"],
                                  record["gradients"], ce.detach().tolist(), strict=True):
        ng.measure(q, f, mode, v, g, loss)
    return ce, actual*24


class NullGradient(unittest.TestCase):
    def test_random(self):
        rng = random.Random(92)
        gen = torch.Generator().manual_seed(92)
        for i in range(64):
            pos = bool(i % 2)
            examples = toy(rng, pos)
            x = (torch.randn(3, 20, generator=gen, dtype=torch.double)*(1+i%5)).requires_grad_()
            ce = ng.worker.task_ce(x, examples)
            original, = torch.autograd.grad(ce.sum(), x)
            arms = {}
            for mode in ng.MODES:
                value, g = gradient(x, examples, mode)
                self.assertTrue(torch.equal(value, ce))
                torch.testing.assert_close(g[0], original[0])
                torch.testing.assert_close(g.sum(1), torch.zeros(3, dtype=x.dtype))
                arms[mode] = g
            torch.testing.assert_close(arms["negative" if pos else "positive"], original)
            torch.testing.assert_close(arms["both"], arms["positive"] + arms["negative"] - original)
            torch.testing.assert_close(arms["matched_negative"].norm(dim=1), original.norm(dim=1))
            if pos:
                torch.testing.assert_close(arms["matched_negative"], original)
            for j,(packed,q) in enumerate(examples[1:],1):
                options = packed[2]
                null = next(k for a,k in zip(q["letters"], options) if q["option_ids"][a] == ng.NONE)
                keep = [k for k in options if k != null]
                g = arms["both"][j]
                torch.testing.assert_close(g[null],original[j,null])
                target = torch.zeros_like(g[keep])
                if pos:
                    target = x[j,keep].softmax(0)
                    target[keep.index(options[q["target"]])] -= 1
                torch.testing.assert_close(g[keep]-g[keep].mean(),target)

    def test_counterexample(self):
        # A negative with a dominant specific choice. Uniform redistribution alone shrinks L2.
        examples = toy(random.Random(0), False)
        x = torch.zeros(3,20)
        p,q = examples[1]
        idx = [v for i,v in enumerate(p[2]) if i != q["target"]]
        x[1,idx[0]] = 5
        x.requires_grad_()
        plain, = torch.autograd.grad(ng.worker.task_ce(x, examples).sum(),x)
        _, neg = gradient(x,examples,"negative")
        _, matched = gradient(x,examples,"matched_negative")
        self.assertLess(neg[1].norm(), plain[1].norm())
        self.assertLess(neg[1,idx].std(), 1e-6)
        self.assertGreater(matched[1,idx].mean(), neg[1,idx].mean())
        torch.testing.assert_close(matched[1].norm(), plain[1].norm())

    def test_extreme_and_uniform(self):
        for pos in (False,True):
            examples = toy(random.Random(9),pos)
            for mode in ng.MODES:
                for scale in (0.,1000.):
                    x = (torch.arange(60.).reshape(3,20)*scale).requires_grad_()
                    _, g = gradient(x,examples,mode)
                    self.assertTrue(torch.isfinite(g).all())

    def test_reject(self):
        x = torch.zeros(3,20,requires_grad=True)
        examples = toy(random.Random(1),False)
        with self.assertRaises(ValueError):
            gradient(x,examples,"mixed")
        examples[1] = toy(random.Random(1),True)[1]
        with self.assertRaises(ValueError):
            gradient(x,examples,"negative")
        q = examples[0][1]
        with self.assertRaisesRegex(ValueError,"backward"):
            ng.measure(q,"vis","both",[0,0],[0,0],0.693147)

    def test_restore(self):
        for error in (True,False):
            def run(*args):
                self.assertIsNot(ng.learn.task_ce,ng.worker.task_ce)
                if error:
                    raise RuntimeError("stop")
                return 7
            args = (None,None,dict(null_gradient="both"),None,0,io.StringIO())
            with patch.object(ng.learn,"train",run):
                if error:
                    with self.assertRaisesRegex(RuntimeError,"stop"):
                        ng.replay(*args)
                else:
                    self.assertEqual(ng.replay(*args),7)
            self.assertIs(ng.learn.task_ce,ng.worker.task_ce)


def exercise():
    """CPU feasibility on all original training menus, using random logits only."""
    import gzip
    import os
    import sys
    from collections import defaultdict
    from pathlib import Path

    out = Path(sys.argv[1])
    ng.check(out.parent == ng.ROOT/"scores" and out.name.startswith("null-gradient-") and
             os.environ["CUDA_VISIBLE_DEVICES"] == "" and __debug__, "CPU scratch only")
    rows = ng.worker.load_rows(ng.PANEL)
    checked = ng.fit.training()[ng.PANEL.stem]
    runs = {}
    for arch,key in ng.BASE.items():
        rec, = ng.read(ng.TRAINING)["runs"][key]["runs"]
        d = ng.ROOT/"runs"/rec["run"]
        cfg = ng.read(d/"config.json")
        ng.check(ng.learn.stream(rows,cfg) == ng.read(d/"stream.json"), "parent inputs")
        for mode in ng.MODES:
            c = dict(cfg,label=f"A10-{mode}-{arch}",null_gradient=mode,require_cache=True,
                     parents=[d.name],save_steps=ng.STEPS)
            ng.precheck(c)
            for invalid in (dict(init="x"),dict(seed=7),dict(auxiliary=[]),dict(parents=[]),
                            dict(panels=["warm"]),dict(lr=.01),dict(epochs=2)):
                try:
                    ng.precheck(dict(c,**invalid))
                except ValueError:
                    continue
                raise AssertionError(invalid)
    torch.use_deterministic_algorithms(True)
    for mode in ng.MODES:
        gen = torch.Generator().manual_seed(42)
        path = out/(mode+".gz")
        losses = []
        with gzip.open(path,"xt") as trace:
            for row in rows:
                qs = [row["questions"][f] for f in ng.worker.SINGLES]
                examples = [((None,None,[ord(a)-33 for a in q["letters"]]),q) for q in qs]
                x = (torch.randn(3,64,generator=gen)*3).requires_grad_()
                ce = ng.surrogate(x,examples,mode,trace)
                ng.check(torch.equal(ce,ng.worker.task_ce(x,examples)), "changed CE")
                (ce.mean()/8).backward()
                losses.append(ce.detach().tolist())
        groups = defaultdict(list)
        ng.gradients(path,checked,losses,mode,groups)
        runs[mode] = {k:ng.summarize(v) for k,v in groups.items()}
        print(mode, sum(v["treated"] for v in runs[mode].values()),
              max(v["max_error"] for v in runs[mode].values()), flush=True)
    ng.worker.put(out,"summary.json",dict(arms=runs,argv=sys.orig_argv,torch=torch.__version__,
                                          training=ng.LOCK,source=ng.digest(ng.__file__),
                                          tests=ng.digest(__file__),affinity=sorted(os.sched_getaffinity(0)),
                                          files={p.name:ng.digest(p) for p in out.glob("*.gz")}))


if __name__ == "__main__":
    exercise()
