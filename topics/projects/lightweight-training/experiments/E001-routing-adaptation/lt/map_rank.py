"""Training-only analysis of the learned comparison vector field on an independent route panel."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .records import labels, ROOT, read, digest, new
from .routes_map_extract import panel, TRAIN
from .evidence import add_evidence
from .routes import _top
from .host import tensor_hash

MAPS = ROOT/'logs/map-20261227T212843Z-gpu41-3170433f-32d7-405b-8ac3-ff7c91581179/maps.jsonl'
SHA = 'b788bfb8445026153fa2d86b5652102f74cd60d65432b97f3cc83106fdb20706'


class Features:
    q = None
    n = 256
    z = torch.empty(0)
    hw = 16,16


def profiles():
    assert digest(MAPS)==SHA
    r = Features()
    parts=[]
    ids=[]
    with MAPS.open() as file:
        for row,line in zip(panel(),file,strict=True):
            v=json.loads(line)
            assert v['group']==row['group_id'] and v['view']==row['view_id']
            r.wide=v['maps']['wide']
            ids.append(v['group'])
            idx=torch.tensor(sorted(_top(r.wide,64)))
            slot=dict(sources=idx[:,None].tolist(),meta={},idx=idx)
            parts.append(add_evidence(r,slot,'map')['extra'])
    assert len(set(ids))==768
    return torch.stack(parts)


def pca(code, projection):
    # In double precision, W = Q @ R and product uses the reduced coordinates h @ R.T.
    q, r = torch.linalg.qr(projection.double(), mode='reduced')
    compact = code.double() @ r.T
    b,k,h=compact.shape
    mean = compact.mean(1,keepdim=True)
    global_mean = compact.mean((0,1),keepdim=True)
    energy = lambda x: float(x.square().sum(-1).mean())
    stats = dict(mean_norm2=energy(compact),between=energy(mean-global_mean),
                 within=energy(compact-mean),common=energy(global_mean))
    assert abs(stats['mean_norm2']-sum(stats[x] for x in ('between','within','common'))) < 1e-7
    bases={}
    for name,x in [('all',compact),('centered',compact-global_mean),('spatial',compact-mean)]:
        m=x.reshape(-1,h)
        vals, vec = torch.linalg.eigh(m.T @ m)
        vals=vals.flip(0).clamp_min(0)
        columns=vec.flip(1)[:,:4]
        bases[name]=(q @ columns).float().contiguous()
        frac=vals/vals.sum()
        stats[name]=dict(explained=[float(v) for v in frac[:4]],
                         effective_rank=float(1/(frac.square().sum())),rank95=int((frac.cumsum(0)<.95).sum())+1)
        if name=='spatial':
            pos=(m @ columns[:,0]).view(b,k)
            stats['spatial_peak']=float(pos.abs().amax(1).median())
            stats['spatial_correlation']=float(torch.corrcoef(torch.stack([pos.flatten(),(code[:,:,0]-code[:,:,0].mean(1,keepdim=True)).flatten()]))[0,1].abs())
    return stats,bases


@torch.no_grad()
def run(out):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    start=time.monotonic()
    p=labels('E1-map')[0]
    assert read(p/'config.json')['feature']=='map'
    state=p/'step-00048.pt'
    assert digest(state)==read(p/'evidence.json')[state.name]['sha256']
    w=torch.load(state,map_location='cpu',weights_only=False)['weights']
    x=profiles()
    z=F.gelu(F.linear(x,w['down.weight'],w['down.bias']))
    h=torch.cat([z,torch.ones(*z.shape[:2],1)],2)
    m=torch.cat([w['up.weight'],w['up.bias'][:,None]],1)
    stats,bases=pca(h,m)
    # Separate direct correlation with the raw continuous feature from a hidden channel.
    rank1=(m.T @ bases['spatial'][:,0])
    residual=h @ rank1
    def demean(u):return (u-u.mean(1,keepdim=True)).flatten()
    stats['abs_corr_raw']=float(torch.corrcoef(torch.stack([demean(residual),demean(x[:,:,0])]))[0,1].abs())
    stats['abs_corr_relative']=float(torch.corrcoef(torch.stack([demean(residual),demean(x[:,:,1])]))[0,1].abs())
    out.mkdir(parents=True)
    torch.save(bases,out/'directions.pt')
    # Regress the entire 3584-d update onto a bias plus the normalized per-location deviation.
    t=x[:,:,1].reshape(-1).double()
    design=torch.stack([torch.ones_like(t), t],1)
    hc=h.reshape(len(t),-1).double()
    coef=torch.linalg.lstsq(design,hc,driver='gelsd').solution @ m.double().T
    approx=design.T @ design
    var=float((coef.T @ approx * coef.T).sum()/len(t))
    stats['affine_total_fraction']=var/stats['mean_norm2']
    stats['affine_centered_fraction']=(var-stats['common'])/(stats['between']+stats['within'])
    stats['offset_and_slope_norm']=coef.norm(dim=-1).tolist()
    from .learn import model_hash
    from .host import Adapter
    base=Adapter('m512')
    base.load_state_dict({k[5:]:v for k,v in w.items() if k.startswith('base.')})
    params=dict(weight=coef[1].float()[:,None].contiguous(),bias=coef[0].float().contiguous())
    torch.save(dict(params=params,base=model_hash(base)),out/'affine.pt')
    rec=dict(run=p.name,weights=digest(state),source=digest(__file__),manifest=digest(TRAIN),maps=SHA,
             features=tensor_hash(x),stats=stats,basis=digest(out/'directions.pt'),project=digest(out/'affine.pt'),seconds=time.monotonic()-start)
    new(out/'summary.json',rec)
    print(json.dumps(rec['stats'],allow_nan=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    run(ap.parse_args().out)
