"""D45c. One matched bank, swap the query layout at fixed cardinality."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import expired,parent_file,save,sha,OUT
from crossdata.records import CATS,V03,LOCK,samples
from peakspace.peaks import select
from roles.data import load_rgb
from scorecard import parents,read,table
from shiftlight.extract import Branch,predict,prefix,priority
from shiftlight.plan import PLAN,regular
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from transfergeometry.locations import locate


def indices(rows):
    ids=np.array([r["id"] for r in rows])
    reg=np.array(regular(rows))
    lights=np.array([r["source_lighting"] for r in rows])
    assignments=np.zeros((5,len(rows)),int)
    key=np.array([sha(("D45c/"+uid).encode()) for uid in ids[reg]])
    for ix in (np.arange(16),*(16+np.flatnonzero(lights[16:]==x) for x in np.unique(lights[16:]))):
        n=len(ix)
        assert n>=16
        order=ix[key[ix].argsort()]
        for j,k in enumerate((0,1,n//3,2*n//3,-1)):
            assignments[j,order]=np.roll(order,-k)
    assert np.array_equal(assignments[0],np.arange(len(ids)))
    assert np.all(np.sort(assignments,axis=1)==assignments[0])
    assert np.all(np.diff(np.sort(assignments,axis=0),axis=0)>0)
    assert np.all(lights[assignments]==lights)
    assert np.all(reg[assignments]==assignments[:,reg])
    return assignments


def product(t,p,old,k,heads):
    refs,rows=samples(p)
    meta=read(old,p+".json")
    assert meta["ids"]==[r["id"] for r in rows] and meta["refs"]==[r["id"] for r in refs]
    key="live"+str(k)
    with np.load(parent_file(old,p+".npz")) as f:
        z={a:f[key+"."+a] for a in ("field","score","point","ix","refs","third")}
        b3=torch.tensor(f["b3"],device=t.device)
    packet=[prefix(t,load_rgb(r)) for r in refs]
    early=F.normalize(torch.stack([q[1] for q in packet]).float(),dim=-1)
    early=early.permute(1,0,2,3).reshape(784,32,384).contiguous()
    branch=Branch(t,PLAN[key],early)
    full=[]
    for i,(x,h,_) in enumerate(packet):
        out,ix=branch.selected(x,priority(F.normalize(h.float(),dim=-1),early,i))
        np.testing.assert_array_equal(ix.cpu().numpy(),z["refs"][i])
        full.append(t.tap(out,784))
    bank=PeakBank(torch.stack(full),784,tile=0)
    donor=indices(rows)
    logs=[[] for _ in donor]
    for i,r in enumerate(rows):
        expired()
        x,h,_=prefix(t,load_rgb(r))
        assert torch.equal(b3[i],priority(F.normalize(h.float(),dim=-1),early))
        for j,q in enumerate(donor[:,i]):
            out,_=branch.selected(x,b3[q])
            result=predict(bank,t.tap(out,784),h,56)
            logs[j].append(result)
        if i%60==0:
            print(p,k,i,len(rows),flush=True)
    output=dict(donor=donor)
    for j,each in enumerate(logs):
        field,score,ix,third=map(np.stack,zip(*each,strict=True))
        peak=select(field,56,"far32")
        np.testing.assert_array_equal(score,peak.score)
        np.testing.assert_array_equal(ix,peak.positions)
        fit=z["score"][:16]
        a=(field.astype(float)-fit.mean())/fit.std()
        point=locate(a,third,ix,56,heads)[0][2]
        for name,values in dict(field=field,score=score,point=point,ix=ix,third=third).items():
            if j==0:
                np.testing.assert_array_equal(values,z[name])
            output.setdefault(name,[]).append(values)
    np.savez_compressed(OUT/(p+".npz"),**output)
    save(p+".json",dict(ids=meta["ids"],refs=meta["refs"]))
    return dict(product=p,n=len(rows),controls=len(logs)-1,checked=z["field"].size)


@torch.inference_mode()
def main():
    v03,old,asset,fit=parents()[:4]
    k=int(sys.argv[1])
    cfg=read(old)
    assert v03==V03 and cfg["manifest"]==LOCK and cfg["asset"]==asset and cfg["fit"]==fit
    assert k in (98,392)
    heads=[]
    for p,digest in sorted(read(cfg["source"])["weights"].items()):
        with np.load(parent_file(fit,p+".models.npz")) as f:
            w,b=f["VH.weight"],f["VH.bias"]
            assert digest==sha(w.tobytes()+b.tobytes())
            heads.append((w,b))
    assert len(heads)==6
    tower=Small(asset)
    results=[product(tower,p,old,k,heads) for p in CATS]
    table("verified.csv",results)
    save("summary.json",dict(manifest=LOCK,source=old,fit=fit,k=k,checked=sum(r["checked"] for r in results),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,assignments=["own","one","third","two_thirds","last"]))


if __name__=="__main__":
    main()
