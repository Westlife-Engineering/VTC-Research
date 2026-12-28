"""M3. A single frozen A checkpoint after a trainable merge or a diagonal gain."""
import json
from pathlib import Path

import torch
from torch import nn

from .adaptive_pool import AdaptivePool
from .locks import digest
from .routes import route


class PoolAdapter(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.layout = cfg['routes'][0]
        self.k = cfg['k']
        self.mode = cfg['pool']
        self.control = cfg.get('pool_control','aligned')
        if not (cfg['routes']==[self.layout] and self.layout in ('merge_anchor','reserve_mean')
                and self.k in (16,64) and cfg['slots']==[0] and cfg['ref_k']==[16]
                and not any(cfg.get(k) for k in
                    ('budgets','feature','train_mass','mass_base','pair_mode','auxiliary','resolution'))):
            raise ValueError('M3 uses a fixed layout, budget, and checkpoint')
        if cfg['action']=='train' and (self.control!='aligned' or self.mode not in ('post','learn')):
            raise ValueError('training only for aligned learn or post')
        source=Path(cfg['temperature_file'])
        if digest(source)!=cfg['temperature_sha256']:
            raise ValueError('pool training panel or temperature file changed')
        temp=json.loads(source.read_text())['values'][self.layout][str(self.k)]['T']
        if temp != cfg['temperature'] or temp<=0:
            raise ValueError('mismatched pool temperature')
        self.pool=AdaptivePool(self.mode,temp)
        self.name=f'{base.name}+{self.layout}@{self.k}+{self.mode}'

    def slots(self, pair, name, k, c):
        if (name,k)!=(self.layout,self.k):
            raise ValueError('layout or temperature mismatch')
        query=self.pool(pair,name,k,self.control,audit=c['action']=='eval')
        reference=route('pool',pair.refs[0],[],16)
        if c['action']=='train':
            assert torch.is_grad_enabled() and query['z'].requires_grad
        return [reference,query]

    def forward(self, z):
        # No gradient on base parameters. The input Jacobian is required for the pool.
        return self.base(z)

    def projection_gradients(self):
        if self.mode=='post':
            return float(self.pool.gain.grad.norm()),None
        return float(self.pool.up.weight.grad.norm()),float(self.pool.down.weight.grad.norm())
