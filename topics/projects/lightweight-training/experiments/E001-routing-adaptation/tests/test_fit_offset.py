"""Synthetic tests of train-only offset extraction and intervention replay."""
from unittest import TestCase

import torch

from lt.fit_offset import MODES, components, probe, template, tensor_hash


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.up.weight.copy_(torch.eye(2)*.0001)

    def forward(self, z):
        return (z.float()+self.up(z.float())).bfloat16()


class Offset(TestCase):
    def test_precast_small_values_and_order(self):
        x = torch.arange(1, 13).reshape(3, 2, 2).bfloat16()
        model = Toy().eval()
        self.assertTrue(torch.equal(x, model(x)))
        s, stats = template(model, x)
        self.assertTrue(torch.equal(s, (x.float()*.0001).double().mean(1).mean(0).float()))
        self.assertGreater(stats["norm"], 0.)

    def test_complete_factorial(self):
        u = torch.tensor([[1., 6.], [5., 8.]])
        m = u.mean(0)
        s = torch.tensor([1., 2.])
        arms = components(u, m, s)
        self.assertEqual(tuple(arms), MODES)
        for name, bits in zip(MODES, [0,1,2,4,3,6,5,7], strict=True):
            value = torch.zeros_like(u)
            for j, v in enumerate([s, m-s, u-m]):
                if bits & 1 << j:
                    value += v
            self.assertTrue(torch.equal(value, arms[name]))
        self.assertTrue(torch.equal(arms["spatial"].mean(0), torch.zeros_like(m)))

    def test_gpu_proof(self):
        z = torch.arange(1, 7).reshape(3, 2).bfloat16()
        model = Toy().eval()
        u = model.up(z.float()).detach()
        m = u.mean(0)
        s = torch.tensor([1., 2.])
        item = dict(view_id="a", z=z, u=u, m=m)
        evidence = {name: dict(update=tensor_hash(u), mean=tensor_hash(m), applied=tensor_hash(d),
                               after=tensor_hash((z.float()+d).bfloat16()))
                    for name, d in components(u, m, s).items()}
        probe(model, item, z, "a", s, evidence)
        with self.assertRaisesRegex(ValueError, "mean"):
            probe(model, dict(item, m=m+1), z, "a", s, evidence)
        evidence["object"]["after"] = "0"*64
        with self.assertRaisesRegex(ValueError, "after"):
            probe(model, item, z, "a", s, evidence)

    def test_full_input_audit(self):
        from pathlib import Path
        from unittest.mock import patch
        from lt.fit_offset import job
        from lt.offset_intervention import coefficient

        model = Toy().eval()
        k, b, a = 16, "wide", "m128"
        s = torch.tensor([1., 2.])
        z = torch.arange(1, 33).reshape(k, 2).bfloat16()
        u = model.up(z.float()).detach()
        m, branches = coefficient(u, s)
        h = tensor_hash(s)
        trace = dict(update=tensor_hash(u), mean=tensor_hash(m), shared=h)
        layouts = [dict(positions=["p"], slots=["a"], offset=dict(
            **trace, mode=name, applied=tensor_hash(d), after=tensor_hash((z.float()+d).bfloat16())
        )) for name, d in branches.items()]
        rows = [dict(view_id=str(i)) for i in range(4)]
        recorded = [dict(**r, z=z, u=u, m=m) for r in rows]
        frames = {(i, k, b):z for i in range(4)}
        known = {(i, k, b):(["a"], ["p"]) for i in range(4)}
        spec = dict(k=k, offset_base=b, arch=a, label="synthetic")
        args = (Path("unused"), spec, {a:dict(tensor_sha256=h)}, {a:s}, {a:model}, rows, known, frames)
        counts = {name: 4*int(not torch.equal(z, (z.float()+d).bfloat16())) for name,d in branches.items()}
        with patch("lt.fit_offset.load_run", return_value=(dict(routes=[]),dict(changed=counts),{})), \
             patch("lt.fit_offset.records", return_value=list(enumerate([layouts]*4))), \
             patch("lt.fit_offset.digest", return_value="synthetic"), \
             patch("lt.fit_offset.torch.load", return_value=recorded):
            self.assertEqual(job(*args)["changes"], counts)
            layouts[2]["positions"] = ["other"]
            with self.assertRaisesRegex(ValueError, "intervention input"):
                job(*args)
