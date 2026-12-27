"""DINO77a. Adjacent readouts on native towers with no token reduction."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare
from nativerange.dense import TILE_ALL,encode
from reexpand.blend_bank import FieldBank
from reexpand.dense import head
from reexpand.exit_depth import collect
from reexpand.folds import data
from scorecard import read,parents,table
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from subpatch.online import grid,local

SIZES=(588,616,644,672,700,784)
SINGLE=((10,),(11,),(12,))
PAIRS=((10,11),(11,12))
ALL=SINGLE+PAIRS
TILE={**TILE_ALL,700:5}


def name(side,link):
    stem="b" if len(link)==1 else "map."
    return f"s{side}."+stem+".".join(map(str,link))


def measure(taps,banks,dual,tab,verify):
    h=taps[0]
    q={d:F.normalize(taps[d-9].float().view(-1,384),dim=1) for d in (10,11,12)}
    dists={d:banks[d].whole(v) for d,v in q.items()}
    out={}
    for link in ALL:
        a=link[0]
        bank=banks[a]
        field=dists[a] if len(link)==1 else .5*(dists[a]+dists[link[1]])
        score,_,ix=bank.choose(field,"far32")
        near=field[tab[1][tab[0][ix]]]
        if verify:
            if len(link)==1:
                val,ids,_,_=bank.complete(taps[a-9],"far32")
                neighbors=local(bank,q[a],ids,tab)[0]
            else:
                joint=dual[link]
                val,ids,_,_=joint.complete(q[a],q[link[1]])
                neighbors=joint.local(q[a],q[link[1]],ids,tab)
            assert torch.equal(score,val) and torch.equal(ids,ix) and torch.equal(near,neighbors)
        pos=tab[1].index_select(0,ix)
        third=F.normalize(h.view(-1,384).index_select(0,pos).float(),dim=1).half()
        out[link]=(float(score),ix.cpu().numpy(),near.cpu().numpy(),third.cpu().numpy())
    return out


def dense(p,program,model,info,base,probe):
    side=program.side
    tab=grid(side)
    rows,h,rest,refs=data(info["pool"],p,0)
    group=refs+rest
    ids=[r["id"] for r in rows+h]
    members=[r["id"] for r in group]
    meta=read(base,p+".json")
    assert meta["ids"]==ids and meta["members"]==members
    cache=encode(model,program,rows+h+group)
    vh=head(info["fit"],p)
    n=len(ids)
    out={}
    checks=[]
    with np.load(parent_file(base,p+".npz")) as f:
        for fold in range(1 if probe else 8):
            k=n+8*fold
            support=range(k,k+8)
            query=list(range(k))+list(range(k+8,n+64))
            banks={d:PeakBank(torch.stack([cache[i][d-9] for i in support]),side,TILE[side])
                   for d in (10,11,12)}
            dual={link:FieldBank([banks[d] for d in link],"map") for link in PAIRS}
            items=[]
            for i in query:
                expired()
                items.append(measure(cache[i],banks,dual,tab,fold==0))
            for link in ALL:
                arm=name(side,link)
                key=f"f{fold}.{arm}."
                result=collect([v[link] for v in items],side//14,vh)
                same=0
                for attr,v in result.items():
                    if attr in ("s","point","ix") or fold==0:
                        out[key+attr]=v
                        if key+attr in f:
                            ref=f[key+attr]
                            np.testing.assert_array_equal(v[:len(ref)],ref)
                            if attr=="s":
                                same=len(ref)
                if link==(11,):
                    assert same==n+56
                checks.append(dict(product=p,arm=arm,fold=fold,items=n+56,replayed=same,
                                   sparse=n+56 if not fold else 0))
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(ids=ids,members=members))
    print(side,p,len(cache),len(checks),flush=True)
    return checks


@torch.inference_mode()
def main():
    side=int(sys.argv[1])
    assert side in SIZES
    probe="probe" in sys.argv
    source,base=parents()[:2]
    info=read(source)
    old=read(base)
    assert not old["probe"] and old["side"]==side and info["fold"]==0 and not info["probe"]
    assert info["asset"]==old.get("asset",old.get("assets")) and info["fit"]==old["fit"] and info["pool"]==old["pool"]
    prepare(side)
    model=Small(info["asset"])
    program=Several(model,side,(3,10,11,12))
    by=[r for p in (P[:1] if probe else P) for r in dense(p,program,model,info,base,probe)]
    table("by.csv",by)
    save("summary.json",dict(asset=info["asset"],source=source,anchor=base,fit=info["fit"],pool=info["pool"],
         side=side,tile=TILE[side],plans=ALL,probe=probe,products=list(P[:1] if probe else P),
         replayed=sum(r["replayed"] for r in by),sparse=sum(r["sparse"] for r in by),
         peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
