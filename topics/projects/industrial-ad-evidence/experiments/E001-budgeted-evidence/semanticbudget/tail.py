"""OS00. Last-block CLS can be evaluated exactly from attention sums for each proposed group."""
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F

from semanticbudget.groups import bank,spans


class Last:
    def __init__(self,model):
        self.b = deepcopy(model.vision_model.encoder.layers[-1]).float()
        self.proj = deepcopy(model.visual_projection).float()
        self.post = deepcopy(model.vision_model.post_layernorm).float()
        self.attn = self.b.self_attn
        assert (self.attn.num_heads,self.attn.head_dim)==(16,64)

    def finish(self,h):
        return F.normalize(self.proj(self.post(h)),dim=-1)

    def direct(self,x,levels):
        # Independent check, from original source indices all the way through the standard module.
        h = torch.stack([x[1:][torch.as_tensor(q,device=x.device)].float().mean(0) for q in spans(levels)])
        t = torch.cat((x[:1].float(),h))[None]
        return self.finish(self.b(t,None,None)[0][0,0])

    def summary(self,x):
        """For all 36 regions, record the contributions to each head for its 1, 4 or 16 representatives."""
        assert x.shape==(577,1024) and x.isfinite().all()
        x = x.float()
        self.cls = x[0]
        values = [x[1:][torch.as_tensor(cell,device=x.device)].mean(2) for cell in bank()]
        z = torch.cat([x[:1],*(v.flatten(0,1) for v in values)])
        a = self.attn
        y = self.b.layer_norm1(z)
        q = a.q_proj(y[:1]).view(1,16,64)*a.scale
        k = a.k_proj(y).view(-1,16,64)
        v = a.v_proj(y).view(-1,16,64)
        logits = (q*k).sum(-1)
        w = (logits-logits.amax(0)).exp()
        stats = torch.cat([w[:,:,None],w[:,:,None]*v],-1)
        self.anchor = stats[0]
        self.cache = torch.stack([t.view(36,n,16,65).sum(1) for n,t in
                       zip((1,4,16),stats[1:].split([36,144,576]),strict=True)],1)
        assert self.cache.shape==(36,3,16,65) and self.cache.isfinite().all()
        self.raw = values

    def mix(self,layouts):
        t = torch.as_tensor(np.asarray(layouts),device=self.cls.device,dtype=torch.long)
        assert t.ndim==2 and t.shape[1]==36 and (t>=0).all() and (t<=2).all()
        # Sum complete layouts. No linearization of the normalization or the residual MLP.
        s = self.anchor+self.cache[torch.arange(36,device=t.device),t].sum(1)
        assert (s[:,:,0]>0).all()
        h = (s[:,:,1:]/s[:,:,:1]).reshape(len(t),-1)
        u = self.cls+self.attn.out_proj(h)
        r = u+self.b.mlp(self.b.layer_norm2(u))
        result = self.finish(r)
        assert result.isfinite().all()
        return result
