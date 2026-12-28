"""Optional comparison residual written to existing query tokens. Never receives labels."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from .host import WIDTH
from .quadrants import FEATURES as QUAD
from .context_type import FEATURES as CONTEXT
from .type_signal import FEATURES as TYPE
from .quadrant_signal import FEATURES as W1

CONTENT = QUAD + CONTEXT + W1 + TYPE


AFFINE = {'affine':1,'constant':1,'xy_affine':4,'rank_affine':1,'center_affine':1}


class Comparison(nn.Module):
    """Freeze the exact A checkpoint, and add a new zero-initialized residual after it."""
    def __init__(self, base, feature):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.feature = feature
        self.postmean = False
        self.name = f'{base.name}+{feature}'
        if feature in AFFINE:
            dim, width = None, AFFINE[feature]
        elif feature in ('h16', 'absolute', 'query', 'h16_local', 'energy'):
            dim, width = 5120, 128
        elif feature in ('merge', 'original'):
            dim, width = WIDTH, 155
        elif feature in ('xy','xy_only','xy_null','xy_common','rank_xy'):
            dim, width = 16, 128
        elif feature in ('map','level','map_local') or feature in CONTENT:
            dim, width = 8, 128
        else:
            raise ValueError(feature)
        self.down = nn.Linear(dim,width) if dim else nn.Identity()
        self.up = nn.Linear(width,WIDTH,bias=feature!='constant')
        nn.init.zeros_(self.up.weight)
        if self.up.bias is not None:
            nn.init.zeros_(self.up.bias)

        if feature in CONTENT:
            # Create after the shared map path so common parameters consume the same RNG stream.
            in_size = WIDTH if feature in ('v_merger','ctx_merger') else 1280
            if feature in W1 or feature in TYPE:
                in_size = 4 if feature in W1 else 8
            self.content_down = nn.Linear(in_size,64,bias=feature not in W1)
            self.content_up = nn.Linear(64,WIDTH,bias=False)
            nn.init.zeros_(self.content_up.weight)

    def forward(self, z, extra):
        with torch.no_grad():
            base = self.base(z)
        if self.feature in CONTENT:
            extra, mask, vector = extra[:,:8], extra[:,8:9], extra[:,9:]
        hidden = extra.float() if self.feature in AFFINE else F.gelu(self.down(extra.float()))
        update = self.up(hidden)
        if self.feature in CONTENT:
            assert not self.postmean
            signal = self.content_up(F.gelu(self.content_down(vector.float())))
            update = update + mask * signal
        if self.postmean:
            update = update.mean(0, keepdim=True)
        return (base.float() + update).to(z.dtype)


def rms(z):
    return F.normalize(z, dim=-1, eps=1e-6) * math.sqrt(z.shape[-1])


@torch.no_grad()
def add_evidence(routes, slot, feature, control='aligned', *, quadrant_flip=None, type_control=None):
    """Read only query and locked normal supports. Each merge supplies its own aggregate score."""
    if feature in CONTENT:
        if feature in W1:
            from .quadrant_signal import content
        elif feature in TYPE:
            from .type_signal import content
        elif feature in CONTEXT:
            from .context_type import content
        else:
            from .quadrants import content
        assert control == 'aligned'
        add_evidence(routes, slot, 'map', control)
        if feature in W1 or feature in TYPE:
            values = content(routes, slot, feature, quadrant_flip if feature in W1 else type_control)
        else:
            values = content(routes, slot, feature)
        slot['extra'] = torch.cat([slot['extra'], values], -1)
        slot['meta']['evidence'] = feature
        return slot
    if any(len(g)!=1 for g in slot['sources']):
        assert 'selected_wide' in slot['meta'] and (feature in AFFINE or feature in (
            'map','level','xy','xy_only','xy_null','xy_common','rank_xy'))
    assert control in ('aligned','shift','within','mean','zero','postmean','mirror_x','mirror_y','mirror_xy')
    idx = slot['idx']
    source = routes.q
    n, k = routes.n, len(idx)
    meta = slot['meta']
    meta['evidence'] = feature
    meta['control'] = control
    if feature in ('h16','absolute','query','h16_local','energy'):
        query = source['h16'][idx].float()
        if feature == 'query':
            extra = rms(query).flatten(1)
        else:
            x = F.normalize(query,dim=-1)
            refs = torch.stack([r['h16'].float().flatten(0,1) for r in routes.refs])
            y = F.normalize(refs,dim=-1)
            sim = (x.flatten(0,1) @ y.flatten(0,1).T).view(k,4,len(y),n,4)
            if feature == 'h16_local':
                sim.masked_fill_(routes.far[idx,None,None,:,None], -torch.inf)
            cos, best = sim.flatten(2).max(2)
            match = y.flatten(0,1)[best]
            meta['patch_match'] = best.tolist()
            delta = math.sqrt(query.shape[-1]) * (x-match)
            if feature == 'absolute':
                delta = delta.abs()
            elif feature == 'energy':
                delta = (1-cos).clamp_min(0).mul(2).sqrt().unsqueeze(-1).expand_as(delta)
            extra = delta.flatten(1)
    elif feature in ('merge','original'):
        x = rms(source['z'][idx].float())
        if feature == 'original':
            extra = x
        else:
            refs = rms(torch.cat([r['z'] for r in routes.refs]).float())
            best = (x @ refs.T).argmax(-1)
            meta['merger_match'] = best.tolist()
            extra = x - refs[best]
    elif feature in AFFINE or feature in ('map','level','map_local','xy','xy_only','xy_null','xy_common','rank_xy'):
        vals = routes.deviation if feature == 'map_local' else routes.wide
        d = routes.z.new_tensor(vals, dtype=torch.float32)
        med = d.median()
        scale = (d-med).abs().median().clamp_min(1e-4)*1.4826
        v = d.new_tensor(meta['selected_wide']) if 'selected_wide' in meta and feature != 'map_local' else d[idx]
        assert v.shape==(k,)
        meta['selected_wide' if feature != 'map_local' else 'selected_local'] = v.tolist()
        rel = ((v-med)/scale).clamp(-4,12)
        top = d.topk(2).values.mean()
        prof = torch.stack([v, rel/4, rel.relu()/4, (rel-2).relu()/4, (rel-4).relu()/4,
                            top.expand_as(v), med.expand_as(v), scale.expand_as(v)],-1)
        extra = prof.mean(0,keepdim=True).expand_as(prof) if feature == 'level' else prof
        if feature in AFFINE:
            extra = prof[:,1:2]
            if feature == 'constant':
                extra = torch.ones_like(extra)
            elif feature == 'center_affine':
                extra = extra - extra.mean(0,keepdim=True)
            elif feature == 'rank_affine':
                ranks = v.argsort(descending=True,stable=True).argsort()
                extra = 1. / torch.sqrt(1.+ranks[:,None])
        if feature in ('xy','xy_only','xy_null','xy_common','rank_xy','xy_affine'):
            h,w = routes.hw
            x = 2*((idx%w).float()+.5)/w-1
            y = 2*((idx//w).float()+.5)/h-1
            if control in ('mirror_x','mirror_xy'):
                x = -x
            if control in ('mirror_y','mirror_xy'):
                y = -y
            coords = torch.stack((x,y,x*y,x.square()-y.square()),-1)
            g = prof[:,2:3]
            if feature == 'rank_xy':
                ranks = v.argsort(descending=True,stable=True).argsort()
                g = 1. / torch.sqrt(1.+ranks[:,None])
            spatial = torch.cat([coords,coords*g],-1)
            if feature == 'xy_null':
                spatial = torch.zeros_like(spatial)
            elif feature == 'xy_only':
                spatial = torch.cat([coords,coords*g.mean()],-1)
            elif feature == 'xy_common':
                spatial = spatial.mean(0,keepdim=True).expand_as(spatial)
            if feature=='xy_affine':
                extra = torch.cat([extra,coords[:,:3]*g],-1)
            else:
                extra = torch.cat([extra,spatial],-1)
    else:
        raise ValueError(feature)
    if control in ('shift','within'):
        donors = torch.arange(k,device=idx.device)
        if control == 'shift':
            donors = donors.roll(k//2,0)
        else:
            h,w = routes.hw
            quadrant = 2*((idx // w)*2 >= h).long() + ((idx % w)*2 >= w).long()
            for band in range(4):
                members = (quadrant == band).nonzero().flatten()
                donors[members] = members.roll(len(members)//2)
        extra = extra[donors]
        meta['donors'] = donors.tolist()
    elif control == 'mean':
        extra = extra.mean(0,keepdim=True).expand_as(extra)
    elif control == 'zero':
        extra = torch.zeros_like(extra)
    slot['extra'] = extra.contiguous()
    return slot
