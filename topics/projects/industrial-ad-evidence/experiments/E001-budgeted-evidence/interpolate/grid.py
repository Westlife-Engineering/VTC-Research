"""I02. Rebuild reference memories after a single arithmetic change of tower."""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save,sha
from contrast.score import P,load,NAMES
from contrast.standalone import VisualOnly
from evidence.verify import groups
from interpolate.probe import mix,read_taps
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank

DEPTH=(12,16,18,20,23)
SIDES=(392,672)


def memory(e,ref,side):
    stack=[read_taps(e,load_rgb(r),side,DEPTH) for r in ref]
    return [BlockBank(F.normalize(torch.stack(v).float(),dim=-1),7 if side==392 else 4)
            for v in zip(*stack,strict=True)]


def calc(e,im,banks,side):
    q=read_taps(e,im,side,DEPTH)
    response=torch.stack([bank(t) for bank,t in zip(banks,q,strict=True)]).cpu().numpy()
    norms=torch.stack([t.float().norm(dim=-1) for t in q]).cpu().numpy()
    assert np.isfinite(response).all() and np.isfinite(norms).all()
    return response,norms


@torch.inference_mode()
def main():
    p=sys.argv[1]
    assert p in P
    alpha=.5
    if len(sys.argv)>2:
        arg=sys.argv[2]
        alpha=arg if "-" in arg else float(arg)
        if isinstance(alpha,str):
            k,a,b=map(int,alpha.split("-"))
            assert a!=b and {a,b}=={0,1} and 1<=k<=23
        else:
            assert 0<=alpha<=1
    i01,root=parents()[:2]
    index=read(root)["index"][p]
    test=read(i01)
    source=test["source"]
    assert test["endpoints_equal"] and test["tensors"]==385
    rows,h,g,ref=groups(p)
    ids=[r["id"] for r in rows+h]
    maps={};norm={};verify={}
    a,b=[VisualOnly(source,key) for key in ("3B","7B")]
    # Check the two processed banks against the verified endpoints on a
    # fixed subset that includes trainfit, dev, and the auxiliary cohort.
    for side in SIDES:
        for key,e in [("3B",a),("7B",b)]:
            expired()
            name,size,model,rr,hh,_,orig,normal=load(index[str(side)][key])
            assert (name,size,model,rr,hh)==(p,side,key,rows,h)
            bank=memory(e,ref,side)
            selected=[0,16,len(rows)-1,len(rows)]
            it=[NAMES.index("b"+str(k)) for k in DEPTH]
            for j in selected:
                q,z=calc(e,load_rgb((rows+h)[j]),bank,side)
                assert np.array_equal(q,orig[j,it])
                assert np.array_equal(z.reshape(len(it),-1),normal[j,it])
            del bank
            verify[f"{key}.{side}"]=[ids[j] for j in selected]
    mix(a,b,alpha)
    del b
    save("design.json",dict(product=p,i01=i01,root=root,endpoints=index,alpha=alpha,
        taps=DEPTH,sides=SIDES,references=[r["id"] for r in ref],regression=verify,
        interpolation="0=3B. 1=7B. Scalar lerp FP32, cast FP16. String n-a-b means a through depth n, b later.",
        scope="Visual prefix. Merger and language unused. Same original input positions."))
    banks={side:memory(a,ref,side) for side in SIDES}
    for side in SIDES:
        maps[side]=[]
        norm[side]=[]
    with (OUT/"predictions.jsonl").open("x") as f:
        for j,r in enumerate(rows+h):
            expired()
            im=load_rgb(r)
            rec=dict(id=r["id"],product=p,role=r["role"],sha={})
            for side in SIDES:
                q,z=calc(a,im,banks[side],side)
                maps[side].append(q)
                norm[side].append(z)
                rec["sha"][str(side)]=sha(q.tobytes()+z.tobytes())
            f.write(json.dumps(rec,allow_nan=False)+"\n")
            f.flush()
            if j%20==0:
                print(p,alpha,j,len(ids))
    for side in SIDES:
        np.savez(OUT/f"grid{side}.npz",maps=np.stack(maps[side]),norms=np.stack(norm[side]))
    save("summary.json",dict(product=p,alpha=alpha,root=root,n=len(ids),endpoint_check=16,
        precision="fp16, normalized retrieval fp32",peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
