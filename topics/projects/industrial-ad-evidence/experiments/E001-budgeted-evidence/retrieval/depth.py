"""P20. Decompose every 392-square response by reference item and tower depth."""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save,sha
from contrast.score import P,load,NAMES
from contrast.standalone import VisualOnly
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank
from vision import prefix

DEPTHS=tuple(range(1,25))


def taps(e,im):
    state=prefix.start(e,im,392)
    for k in DEPTHS:
        yield prefix.advance(e,state,k).raster()


def banks(e,ref):
    stored=[list(taps(e,load_rgb(r))) for r in ref]
    return [BlockBank(F.normalize(torch.stack(v).float(),dim=-1),7) for v in zip(*stored,strict=True)]


def distances(bank,x):
    """Keep reference axis. Min over refs gives the original subpatch NN."""
    g,q,d=bank.shape
    assert x.shape==(196,4,1280)==bank.shape
    rows=F.normalize(x.float().reshape(-1,d),dim=1)
    y=rows.view(g,q,d).index_select(0,bank.order).reshape(len(bank.keys),-1,d)
    values=torch.bmm(y,bank.keys.transpose(1,2))
    scores=values.view(len(y),49,4,81,8,4)
    nearest=scores.masked_fill_(bank.far.unsqueeze(-1),-torch.inf).amax((3,5))
    return (1-nearest).reshape(196,4,8).index_select(0,bank.inverse)


@torch.inference_mode()
def main():
    m,p=sys.argv[1:]
    assert m in ("3B","7B") and p in P
    ctrl,base=parents()[:2]
    original=read(base)["index"][p]["392"][m]
    name,side,model,rows,h,g,maps,_=load(original)
    assert (name,side,model)==(p,392,m)
    ref=groups(p)[3]
    ids=[r["id"] for r in rows+h]
    independent=None
    if m=="7B":
        check=parents()[2]
        key=read(check,p+".json")
        independent=np.load(parent_file(check,p+".npy"),allow_pickle=False)
        assert independent.shape==(len(rows),196)
        assert set(ids[:len(rows)])==set(key["ids"])
        position={t:i for i,t in enumerate(key["ids"])}
        independent=independent[[position[k] for k in ids[:len(rows)]]]
    e=VisualOnly(read(ctrl)["source"],m)
    memory=banks(e,ref)
    save("design.json",dict(model=m,product=p,source=original,root=base,taps=DEPTHS,
        refs=[r["id"] for r in ref],score="FP32 nearest in local 3x3 cells per reference, query subpatch and depth.",
        shape="N,24,196,4,8. Min over references then max over subpatches.",
        t4m=check if m=="7B" else None,verification="all M02 depths through 24; all T4m fit/dev on 7B"))
    out=np.lib.format.open_memmap(OUT/"distance.npy",mode="w+",dtype=np.float32,shape=(len(ids),24,196,4,8))
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,r in enumerate(rows+h):
            expired()
            raw=[]
            for j,(x,bank) in enumerate(zip(taps(e,load_rgb(r)),memory,strict=True)):
                result=distances(bank,x)
                if i==0:
                    assert torch.equal(result.amin(-1).amax(-1),bank(x))
                raw.append(result)
            z=torch.stack(raw).cpu().numpy()
            full=z.min(-1).max(-1)
            assert np.isfinite(z).all()
            for k in DEPTHS:
                arm=f"b{k}"
                if arm in NAMES:
                    assert np.array_equal(full[k-1],maps[i,NAMES.index(arm)])
            if independent is not None and i<len(rows):
                assert np.array_equal(full[13],independent[i])
            out[i]=z
            row=dict(product=p,id=r["id"],role=r["role"],sha=sha(z.tobytes()))
            f.write(json.dumps(row)+"\n")
            if i%20==0:
                f.flush()
                print(p,m,i,len(ids),torch.cuda.max_memory_allocated()/2**20)
    out.flush()
    save("summary.json",dict(n=len(ids),source=original,product=p,model=m,bytes=out.nbytes,
        maps_verified=len(ids)*sum(f"b{d}" in NAMES for d in DEPTHS),t4m_verified=len(rows) if m=="7B" else 0,
        peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
