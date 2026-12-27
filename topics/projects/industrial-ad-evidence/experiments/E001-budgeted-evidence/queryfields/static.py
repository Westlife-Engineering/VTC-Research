"""OK02. Offline geometric diagnostic of QK weights, without any image or language pass."""
from mqtqa.engine import module,ENV
from mqtqa.assets import check,PROJ,WEIGHTS
from types import SimpleNamespace

import numpy as np
from safetensors import safe_open
import torch

from common import save
from scorecard import read,parents,table


@torch.inference_mode()
def main():
    ids = parents()
    h = read(ids[1])
    assert h["receipt"]==check(read(h["inputs"][0]),False)
    assert read(ids[5])["inputs"]==ids[:5]
    torch.set_num_threads(1)
    torch.manual_seed(42)
    lib = module(PROJ,"pinned_operator")
    m = lib.build_matryoshka_query_transformer(SimpleNamespace(hidden_size=4096)).float()
    with safe_open(WEIGHTS/"model-00003-of-00003.safetensors",framework="pt",device="cpu") as f:
        m.load_state_dict({k:f.get_tensor("model.query_abstractor."+k).half().float()
                           for k in m.state_dict()},strict=True)
    m.eval()
    # Use the pinned operator's normalization and interpolation with the actual MHA module.
    q = m.ln_q((m.query+m.pos_embed)[:,None,:])
    k = m.ln_k(lib.get_abs_pos(m.pos_embed,(24,24))[:,None,:])
    def run(v):
        out,p = m.attn(q,k,m.ln_v(v),need_weights=True,average_attn_weights=False)
        assert p.shape==(1,16,256,576) and torch.isfinite(out).all()
        return p[0],out.permute(1,0,2)@m.proj
    zero = torch.zeros_like(k)
    p,x = run(zero)
    other,y = run(torch.randn_like(zero))
    assert torch.equal(p,other) and not torch.equal(x,y)
    raw = m(zero.transpose(0,1),num_visual_tokens=256)
    err = float((raw-x).abs().max())
    assert err<1e-4
    p = p.double().numpy()
    assert np.allclose(p.sum(-1),1,atol=1e-6)
    cells = np.arange(576)
    profiles,centers = [],[]
    for axis,value in (("x",cells%24),("y",cells//24)):
        w = (value+.5)/24
        centroid = p@w
        mass = p@(w>.5).astype(float)
        for i in range(256):
            centers.append(dict(axis=axis,query=i,mean=centroid[:,i].mean(),
                         mass_high=mass[:,i].mean(),spread=centroid[:,i].std()))
        for name,start,n in (("q64",0,64),("tail64",192,64),("q256",0,256)):
            for hidx in [-1,*range(16)]:
                v = centroid[hidx] if hidx>=0 else centroid.mean(0)
                a = v[start:start+n]
                idx = np.arange(n)
                for coord,unit in (("index",idx),("row",idx//16),("column",idx%16)):
                    coeff = np.corrcoef(unit,a)[0,1]
                    assert np.isfinite(coeff)
                    profiles.append(dict(group=name,axis=axis,head=hidx,coord=coord,r=coeff,
                      low=a.min(),high=a.max(),mean=a.mean(),sd=a.std(),
                      start=a[:n//4].mean(),end=a[-n//4:].mean()))
    table("profiles.csv",profiles)
    table("centers.csv",centers)
    save("summary.json",dict(inputs=ids,env=ENV,dtype="float32 from loaded fp16",zero_err=err,
          identical_weights=True, heads=16, queries=256, keys=576))


if __name__=="__main__":
    main()
