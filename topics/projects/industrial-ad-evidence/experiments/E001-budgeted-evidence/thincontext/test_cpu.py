import unittest
import torch
from thincontext.layers import schedule,selector,context,PLANS


class Check(unittest.TestCase):
    def test_cycle(self):
        for g in (4,48,56,64):
            x=torch.arange(0,1+g*g).float().reshape(1,-1,1)
            seen=[]
            for j in range(4):
                r=selector(g,j,"cpu")
                self.assertEqual(r[0],0)
                out=context(x,r)
                self.assertEqual(tuple(out.shape),(1,1+g*g//4,1))
                grid=out.flatten()[1:].view(g//2,g//2)
                torch.testing.assert_close(grid,x.flatten()[1:].view(g,g)[j//2::2,j%2::2])
                seen.append(out)
            torch.testing.assert_close(torch.cat(seen,dim=-1).mean(-1,keepdim=True),context(x,"mean"))
            self.assertEqual(sorted(torch.cat([selector(g,k,"cpu")[1:] for k in ("even","odd")]).tolist()),
                             list(range(1,g*g+1)))

    def test_schedule(self):
        for side,m in PLANS.values():
            self.assertEqual(len(schedule(m)),12)
            self.assertEqual(side%28,0)
        self.assertEqual(schedule("ends").count("native"),4)
        self.assertEqual(schedule("front").count("native"),3)
        self.assertEqual(schedule("back").count("native"),3)
        for k in range(4):
            self.assertEqual(schedule("cycle").count(k),3)


class GroupedTest(unittest.TestCase):
    @torch.inference_mode()
    def test_dense_equivalence(self):
        from transformers.models.dinov2.modeling_dinov2 import Dinov2Layer,Dinov2Config
        from thincontext.grouped import Layout,VARIANTS
        import math
        torch.manual_seed(331)
        cfg=Dinov2Config(hidden_size=32,num_attention_heads=4,mlp_ratio=2)
        cfg._attn_implementation="sdpa"
        layer=Dinov2Layer(cfg).eval()
        x=torch.randn(1,65,32)
        phase=torch.arange(64)
        row=(phase//8)%2;col=phase%2
        for mode in VARIANTS:
            lay=Layout(8,mode,"cpu",torch.float32)
            out=lay.finish(lay.patch(layer,lay.start(x)))
            if mode.startswith("I"):
                # Independent CLS has identical initial state in the first layer.
                # Patch paths and first group CLS should match a masked calculation.
                horizontal=torch.zeros(64,dtype=torch.bool)
                horizontal[lay.order[:lay.n]]=True
            else:
                horizontal=torch.ones(64,dtype=torch.bool)
            logits=torch.zeros(65,65)
            cl=2*row+col if lay.m==4 else row^col
            other=3-cl if mode=="X0" else cl
            logits[1:,1:].masked_fill_(other[:,None]!=cl[None,:],-torch.inf)
            logits[0,1:].masked_fill_(~horizontal,-torch.inf)
            if mode in ("I1","SB"):
                logits[1:,0]=math.log(lay.n/1369)
                logits[0,0]=math.log(int(horizontal.sum())/1369)
            gold=layer(x,head_mask=logits[None,None])[0]
            torch.testing.assert_close(out,gold,atol=1e-6,rtol=1e-5)


class RemoveTest(unittest.TestCase):
    @torch.inference_mode()
    def test_removed_key(self):
        from transformers.models.dinov2.modeling_dinov2 import Dinov2Layer,Dinov2Config
        from thincontext.grouped import Layout
        from thincontext.ablate import masked_layout
        torch.manual_seed(31)
        cfg=Dinov2Config(hidden_size=32,num_attention_heads=4,mlp_ratio=2)
        cfg._attn_implementation="sdpa"
        layer=Dinov2Layer(cfg).eval()
        x=torch.randn(1,65,32)
        layout=Layout(8,"S0","cpu",torch.float32)
        ix=torch.arange(64)
        group=2*(ix//8%2)+ix%2
        for offset in (0,1):
            rule=masked_layout(layout,offset,"cpu",torch.float32)
            y=rule.finish(rule.patch(layer,rule.start(x)))
            bias=torch.zeros(65,65)
            bias[1:,1:].masked_fill_(group[:,None]!=group[None,:],-torch.inf)
            for index in range(4):
                ids=1+ix[group==index]
                bias[ids,ids.roll(-offset)]=-torch.inf
            ref=layer(x,head_mask=bias[None,None])[0]
            torch.testing.assert_close(y,ref,atol=1e-6,rtol=1e-5)
