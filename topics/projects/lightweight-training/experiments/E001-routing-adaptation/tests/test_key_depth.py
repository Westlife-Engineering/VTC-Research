"""K4 CPU proofs on four differently padded questions and a miniature Qwen."""
import inspect
import math
import unittest

import torch
from torch.nn import functional as F

from lt.key_access import restriction
from lt.key_depth import ARMS, SOURCE, VERSION, DepthMode, masks, modeling_hash, validate
from lt.mass import mask


class Call(torch.nn.Module):
    def __init__(self, index):
        super().__init__()
        self.layer_idx = index
        self.eval()

    def forward(self, x, incoming):
        return F.scaled_dot_product_attention(x, x, x, attn_mask=incoming, dropout_p=0., is_causal=False)


class Depth(unittest.TestCase):
    def setUp(self):
        self.idx = torch.arange(64)*3 + 10
        self.core = self.idx[2::4]
        self.lengths = [90, 94, 92, 95]
        self.batch = [(torch.zeros(n, 16, dtype=torch.bfloat16), torch.zeros(3, n), [],
                       [(2, 18), (22, 86)]) for n in self.lengths]
        self.x = torch.randn((4, 2, 95, 8), generator=torch.Generator().manual_seed(911)).bfloat16()
        self.layers = [Call(i) for i in range(28)]
        self.bank = {g:masks(self.batch, self.idx, self.core, g)[1] for g in (1,4)}

    def test_subset(self):
        c = dict(action="eval", panels=["dev1"], stop=8, start=0, stride=1, key_depth="div",
                 side=448, slots=[0], ref_k=[16], taps=[16], k=64, arch="m512", adapter="k4_full",
                 require_cache=True, init="init", fields=["vis", "type", "loc", "binding"],
                 micro_eval=4, deterministic=True, depth_version=VERSION, routes=["div__late4","div__core1"])
        validate(c)
        validate(dict(c, stop=None, panels=["dev1","dev2"], routes=["div__"+a for a in ARMS]))
        for override in [dict(routes=["wide__open1"]), dict(routes=["div__core1"]*2), dict(routes=[]),
                         dict(key_share="div"), dict(stop=None), dict(micro_eval=1)]:
            with self.assertRaises(ValueError):
                validate(dict(c, **override))

    def test_masks(self):
        for g, mode, k1 in [(1,"open","tail"), (1,"core","both"), (4,"open","compensate")]:
            self.assertTrue(torch.equal(self.bank[g][mode], mask(self.batch,restriction(self.idx,self.core,k1)[0])))
        for g, bank in self.bank.items():
            for mode, m in bank.items():
                future = torch.ones((95,95),dtype=torch.bool).triu(1)
                self.assertTrue((m[:,:,future] == torch.finfo(torch.bfloat16).min).all())
                if mode == "dense":
                    continue
                self.assertTrue(torch.equal(m[:,:,:22], bank["dense"][:,:,:22]))
                self.assertTrue(torch.equal(m[:,:,:, :22], bank["dense"][:,:,:, :22]))
                self.assertTrue(torch.equal(m[:,:,:,86:], bank["dense"][:,:,:,86:]))
                for i,n in enumerate(self.lengths):
                    self.assertTrue(torch.equal(m[i,:,n:],bank["dense"][i,:,n:]))
                    for j in range(22,n):
                        visible = self.idx[:min(j-21,64)]
                        core = torch.isin(visible,self.core)
                        seen = m[i,0,j,22:22+len(visible)]
                        self.assertTrue((seen[core] == (math.log(g) if j >= 86 else 0.)).all())
                        self.assertTrue((seen[~core] == (0. if j < 86 and mode=="open" else -torch.inf)).all())

    @torch.no_grad()
    def test_mode_and_layer_order(self):
        for arm, opened in zip(ARMS, [[],range(28),[],range(28),range(14),range(14,28)], strict=True):
            bank = self.bank[int(arm[-1])]
            mode = DepthMode(arm, bank, heads=2, width=8)
            control = {k:self.layers[0](self.x, m) for k,m in bank.items()}
            with mode.track(self.layers):
                for i, layer in enumerate(self.layers):
                    obs = layer(self.x, bank["dense"])
                    self.assertTrue(torch.equal(obs,control["open" if i in opened else "core"]))
            self.assertEqual(mode.layers,list(range(28)))
            self.assertTrue(torch.equal(control["dense"], self.layers[0](self.x, bank["dense"])))

    @torch.no_grad()
    def test_failure_cleanup(self):
        bank = self.bank[1]
        for sequence in ([1], [0,0], range(27), range(28)):
            mode = DepthMode("core1", bank, heads=2, width=8)
            with self.assertRaises(ValueError), mode.track(self.layers):
                for i in sequence:
                    self.layers[i](self.x, bank["core"] if len(sequence)==28 else bank["dense"])
            for m in self.layers:
                self.assertFalse(m._forward_hooks or m._forward_pre_hooks)

    @torch.no_grad()
    def test_qwen_cpu(self):
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            Qwen2_5_VLSdpaAttention as A, Qwen2_5_VLConfig as C)
        self.assertEqual(modeling_hash(inspect.getfile(A)),SOURCE)
        cfg = C(hidden_size=16,num_attention_heads=2,num_key_value_heads=1)
        cfg.rope_scaling = {"rope_type":"default", "mrope_section":[1,1,2]}
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20261228)
            modules = [A(cfg,i).bfloat16().eval() for i in range(28)]
        x = self.x.transpose(1,2).reshape(4,95,16)
        pos = (x.new_ones(3,4,95,8),x.new_zeros(3,4,95,8))
        bank = self.bank[4]
        reference = [m(x,attention_mask=bank["open" if i<14 else "core"],position_embeddings=pos)[0]
                     for i,m in enumerate(modules)]
        mode = DepthMode("early4",bank,heads=2,width=8)
        with mode.track(modules):
            for i,m in enumerate(modules):
                z = m(x,attention_mask=bank["dense"],position_embeddings=pos)[0]
                self.assertTrue(torch.equal(z,reference[i]))

    @torch.no_grad()
    def test_indirect_path(self):
        # The suffix cannot detect noncore changes in the same layer, and never
        # detects them with all layers restricted. An open first layer creates a path.
        x = self.x.float()
        y = x.clone()
        y[:,:,22,:] += 1
        for g in (1,4):
            def step(t, which):
                return F.scaled_dot_product_attention(t,t,t,attn_mask=self.bank[g][which].float())
            for name in ("core","open"):
                a,b = step(x,name),step(y,name)
                self.assertTrue(torch.equal(a[:,:,86:90],b[:,:,86:90]))
                a,b = step(a,"core"),step(b,"core")
                self.assertEqual(torch.equal(a[:,:,86:90],b[:,:,86:90]), name=="core")


if __name__ == "__main__":
    unittest.main()
