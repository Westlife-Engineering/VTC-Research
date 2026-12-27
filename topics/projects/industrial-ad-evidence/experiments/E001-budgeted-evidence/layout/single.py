"""G08. Single-image test of the G07 transport hypothesis, no paired info at inference.

The LM consumes a sorted subsequence with k-4 spread rows, plus either the
predicted or mirror 2x2 region. Swap-in normal rows or a whole normal canvas to
audit content and visible layout. Include direct and equal-length baselines.
"""
import json
import numpy as np
import torch
from common import OUT,expired,save
from engine import Engine
from evidence.memory import build_bank,reference_distance,representation
from evidence.verify import groups,load_map
from roles.data import load_rgb
from scorecard import parents,read
from vision.grid import neighbors
from bias.exchange import propose
from bias.retention import common_rows

G=14
K=(16,49,100)


def spread_order(windows):
    # Nested order for all three budgets. G07's farthest-point order at K=49.
    pos=np.indices((G,G)).reshape(2,-1).T
    forbidden=windows["hot"]+windows["mirror"]
    assert len(set(forbidden))==8
    d=((pos[:,None]-pos[None,:])**2).sum(-1)
    closest=d[:,forbidden].min(-1)
    chosen=[]
    for _ in range(max(K)-4):
        i=int(closest.argmax())
        assert closest[i]>0
        chosen.append(i)
        closest=np.minimum(closest,d[:,i])
    assert sorted(chosen[:45])==common_rows(windows["hot"],windows["mirror"])
    return chosen


@torch.inference_mode()
def main():
    base=parents()[0]
    prod,side,rows,h,g,names,x=load_map(base)
    assert side==392
    ref=groups(prod)[3]
    e=Engine()
    far=neighbors(side,e.device)
    bank=build_bank(e,ref,side,layers=(16,),rep=("raw",))[16,"raw"]
    template=e.prepare(load_rgb(ref[0]),side)["visual"]
    allowed=names.index("16.raw.eight")
    block=torch.arange(196,device=e.device).view(7,2,7,2).permute(0,2,1,3).reshape(49,4)
    uniform=block[:,-1]
    save("design.json",dict(product=prod,parent=base,side=side,budgets=K,source="b16 raw.eight",
                            template=ref[0]["id"],references=[v["id"] for v in ref],
                            uniform=uniform.tolist(),layout="raster except .late",uses_pair=False))
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,row in enumerate(rows+h):
            expired()
            p=e.prepare(load_rgb(row),392,taps=(16,))
            v=p["visual"]
            query=representation(p["blocks"][16],"raw",G)
            heat=reference_distance(query,bank,far).amin(0).amax(-1).cpu().numpy()
            assert np.array_equal(heat,x[i,allowed])
            windows,shift=propose(heat,heat)
            spread=spread_order(windows)
            scores={"full":e.read(p)["score"]}
            def add(name,ix,values=None):
                if not torch.is_tensor(ix):
                    ix=torch.tensor(ix,device=e.device)
                z=e.read(p,v[ix] if values is None else values,ix)
                assert z["k"]==len(ix) and z["first_length"]==37+len(ix)
                scores[name]=z["score"]
            add("uniform",uniform)
            add("mean",uniform,v[block].float().mean(1).half())
            add("top",sorted(np.argsort(-heat,kind="stable")[:49].tolist()))
            for k in K:
                common=spread[:k-4]
                for loc in ("hot","mirror"):
                    seq=sorted(common+windows[loc])
                    key=f"{loc}@{k}"
                    add(key,seq)
                    if k==49:
                        add(loc+".template",seq,template[seq])
                        add(loc+".late",sorted(common)+windows[loc])
                if k==49:
                    ix=sorted(common+windows["hot"])
                    # Use same 45 context rows and unchanged predicted coordinates.
                    u=v.clone()
                    u[windows["hot"]]=template[windows["hot"]]
                    add("replace",ix,u[ix])
            rec=dict(id=row["id"],role=row["role"],product=prod,windows=windows,translated=shift,
                     spread=spread,scores=scores)
            f.write(json.dumps(rec,allow_nan=False)+"\n")
            f.flush()
            if i%10==0:
                print(prod,i,len(rows+h))
    save("summary.json",dict(product=prod,arms=list(scores),verified_queries=i+1,
                              peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
