"""K8: local CPU tests including a training-only, real feature/adapter pass."""
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from lt import hidden_reference as k8
from lt.host import Host, WIDTH
from lt.locks import ROOT, digest
from lt.mass import mask


def config():
    spec=json.loads((Path(os.environ["LT_EXP"])/"configs/k8-ref.json").read_text())
    return dict(**spec["common"],**spec["jobs"][0],init_sha256=k8.SOURCE,
                seed=42,side=448,taps=[16],slots=[0],ref_k=[16],start=0,stop=None,stride=1,
                manifests={"tune":k8.TUNE})


class Attn(nn.Module):
    def __init__(self,i):
        super().__init__()
        self.layer_idx=i

    def forward(self,x,bias):
        return F.scaled_dot_product_attention(x,x,x,attn_mask=bias,dropout_p=0.,is_causal=False)


class Block(nn.Module):
    def __init__(self,i):
        super().__init__()
        self.self_attn=Attn(i)
        self.eval()

    def forward(self,x,bias):
        portion=x[:,:,:8].unsqueeze(1).contiguous()
        if bias is None:
            y=F.scaled_dot_product_attention(portion,portion,portion,is_causal=True)
        else:
            y=self.self_attn(portion,bias)
        return (torch.cat((x[:,:,:8]+.125*y[:,0],x[:,:,8:]),-1),)


class Tiny:
    """Actual Host.pack, synthetic input text and head. Three distinct suffix lengths."""
    pack=Host.pack
    device="cpu"
    n=256

    def __init__(self,pair):
        self.images=lambda row,slots,must_hit:pair
        self.lm=NS(layers=nn.ModuleList(Block(i) for i in range(28)))
        self.model=NS(get_input_embeddings=lambda: lambda ids: torch.ones(len(ids),WIDTH,dtype=torch.bfloat16))
        self.text=self

    def encode(self,prompt,letters,n):
        L=522+len(prompt)%7
        ids=torch.arange(L)
        return ids,ids.repeat(3,1),[(0,2),(258,261),(517,L)],[],None

    def logits(self,batch,mass=None):
        x=nn.utils.rnn.pad_sequence([b[0] for b in batch],batch_first=True)
        bias=mask(batch,mass) if mass is not None else None
        for m in self.lm.layers:
            x=m(x,bias)[0]
        return x[:,-1,:8].float()


class Trace(unittest.TestCase):
    def test_grad_and_hook_removal(self):
        layers=nn.ModuleList(nn.Identity() for _ in range(28))
        h=torch.ones(3,33,3584,dtype=torch.bfloat16,requires_grad=True)
        indices=torch.arange(1,33,2)
        with k8.capture(layers,indices) as outputs:
            layers[13](h)
        outputs[13].sum().backward()
        self.assertEqual(h.grad[:,0::2].count_nonzero(),0)
        self.assertTrue((h.grad[:,indices]==1).all())
        with self.assertRaises(ValueError),k8.capture(layers,indices):
            layers[13](h.float())
        with self.assertRaises(ValueError),k8.capture(layers,indices):
            pass
        with self.assertRaises(ValueError),k8.capture(layers,indices.flip(0)):
            pass
        self.assertTrue(all(not layer._forward_hooks for layer in layers))

    def test_energy(self):
        data=torch.randn(3,3,16,17,generator=torch.Generator().manual_seed(1))
        d=k8.diagnostics(data)
        self.assertAlmostEqual(d["effect"],d["common"]+d["spatial"],places=5)
        data[2]=data[1]
        self.assertEqual(k8.diagnostics(data)["zero"],48)
        data[2,0,0,0]=float("inf")
        with self.assertRaises(ValueError):
            k8.diagnostics(data)

    def test_scope(self):
        c=config()
        k8.validate(c)
        for opts in [dict(panels=["dev1"]),dict(k=16),dict(init_sha256=""),
                     dict(core_context="cross"),dict(stop=32),dict(fields=["vis"])]:
            with self.assertRaises(ValueError):
                k8.validate(dict(c,**opts))

    @unittest.skipUnless(os.environ.get("K8_TUNE")=="1","training-only cache replay")
    def test_train_prefix(self):
        from lt.data import load_rows
        from lt.learn import frozen_init
        from lt.routes import Routes
        from lt.routes_map_extract import load
        path=ROOT/"manifests/tune.jsonl"
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        self.assertEqual(digest(path),k8.TUNE)
        row=load_rows(path)[0]
        self.assertEqual((row["role"],row["support_role"]),("train","train"))
        a=load(row["view_id"],row["image_sha256"])[0]
        b=load(row["support_view_ids"][0],row["support_sha256s"][0])[0]
        host=Tiny(Routes(a,[b]))
        m=frozen_init(config(),host).eval().requires_grad_(False)
        mode=k8.DepthMode
        with patch.object(k8,"DepthMode",lambda arm,bank:mode(arm,bank,heads=1,width=8)):
            info,cache=k8.example(host,m,row,repeat=True)
        self.assertEqual(cache.shape,(3,3,16,WIDTH))
        self.assertEqual(info["blocks"]["13"]["sha256"],k8.tensor_hash(cache))
        self.assertEqual(tuple(info["blocks"]),("0","6","13","27"))
        self.assertEqual(info["long_pack"]["spans"][-1],(21,85))
        self.assertEqual(info["short_pack"]["spans"][-1],(21,37))
        self.assertTrue(torch.equal(cache,cache[:,0:1].expand_as(cache)))
        self.assertLessEqual(info["blocks"]["13"]["question_spread"],1e-12)
        self.assertGreater(info["blocks"]["0"]["effect"],0)
        self.assertTrue(all(not m._forward_hooks for m in host.lm.layers.modules()))
