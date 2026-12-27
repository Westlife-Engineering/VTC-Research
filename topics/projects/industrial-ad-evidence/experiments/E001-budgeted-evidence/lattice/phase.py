"""DINO59a. Remove query candidates on the final grid without changing the evidence field."""
from itertools import product
import numpy as np
from accelerated.tail import bootstrap
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups,mask_cells
from mapfusion.subpixel import move,SUB
from nativerange.dense import TARGET
from peakspace.peaks import select
from reexpand.robust import quality_at
from reservoir.guard import targets
from reviewpath.cpu import Review
from scale.score import alerts
from scorecard import read,parents,table
from subpatch.features import average,quantize
from subpatch.online import DELTA,neighborhoods

ARMS={"anchor":"s672.b11","native":"s784.b11","compressed":TARGET.name}
PHASES=tuple(product(range(7),repeat=2))
MAIN=("tp","fp","micro","half","cover","pure","first_patch","any_patch","m14","m14_half")
HEADS=("median","zero")


def keep(y,x):
    i,j=np.divmod(np.arange(56*56),56)
    q=(i%7!=y)&(j%7!=x)
    assert q.sum()==48**2
    return q


def movement(near,ix,s,n):
    z=(near.astype(float)-s[:16].mean())/s[:16].std()
    weights=(z-np.median(z,axis=2,keepdims=True)).clip(0)
    delta=quantize(average(weights,DELTA))
    return {"median":move(ix,n,delta),"zero":move(ix,n,np.zeros_like(delta))}


def measure(rows,h,g,tiny,labels,truth,dense,keep_and_phase,n,engine,cache,baseline=None):
    field=dense
    phase,subset=keep_and_phase
    peak=select(field if subset is None else np.where(subset[None],field,-np.inf),n,"far32")
    ix=peak.positions
    s=peak.score
    near=field[np.arange(len(s))[:,None,None],neighborhoods(n)[ix]]
    np.testing.assert_array_equal(near[:,:,4].astype(float).mean(1),s)
    if subset is not None:
        assert subset[ix].all()
    loc=movement(near,ix,s,n)
    sel=slice(16,len(rows))
    ids=ix[sel]
    hits=labels[np.arange(len(tiny))[:,None],ids]>0
    y=np.array([v["label"] for v in rows[sel]],bool)
    a=s[sel]>s[:16].max()
    w=alerts(s[sel,None]>s[sel][~y],14)
    gap=s[g["ix"]]-s[len(rows):]
    record=dict(score=s,ix=ix,**loc)
    outputs={}
    for head,pts in loc.items():
        q,_=quality_at(truth,pts[sel],n*SUB,tiny,engine,cache)
        pure=q[:,1,1]
        record[head+"_half"]=pure
        ref=record if baseline is None else baseline
        first=ref["score"]
        old=first[sel]>first[:16].max()
        old_at_cut=s[sel]>first[:16].max()
        oldpos=ref[head+"_half"]
        up=a*pure*(1-old*oldpos)
        down=old*oldpos*(1-a*pure)
        common=(old&a)*(pure-oldpos)
        left=(a&~old)*pure
        right=(old&~a)*oldpos
        np.testing.assert_array_equal(common+left-right,up-down)
        old_ids=ref["ix"][sel]
        data=dict(tp=y&a,fp=~y&a,micro=tiny&a,half=a*pure,cover=a*q[:,1,2]/213,pure=pure,
                  first_patch=hits[:,0],any_patch=hits.any(1),m14=w*tiny/(tiny.sum()*len(P)),
                  m14_half=w*pure/(tiny.sum()*len(P)),old_cut_half=old_at_cut*pure,
                  new_alarm=oldpos*a,new_points=old*pure,hit=a*q[:,1,0],up=up,down=down,
                  common=common,new_only=left,old_only=right,old_cut_fp=(~y)&old_at_cut,
                  first_change=ids[:,0]!=old_ids[:,0],any_change=(ids!=old_ids).any(1),
                  same_set=(np.sort(ids,1)==np.sort(old_ids,1)).all(1),
                  tiny_first_change=(ids[:,0]!=old_ids[:,0])&tiny,
                  near_new=((s[sel]>first[sel])&tiny))
        detail=dict(phase=phase,head=head,win=(gap>0).sum(),tie=(gap==0).sum(),
                    cut=s[:16].max(),prev=first[:16].max(),**{k:v.sum() for k,v in data.items()})
        outputs[head]=(detail,np.stack([data[k] for k in MAIN],axis=1))
    return record,outputs


def setup(p):
    rows,h,g,refs=groups(p)
    dev=rows[16:]
    tiny=np.array([v["tiny"] for v in dev],bool)
    truth=targets(dev)
    labels={}
    for n in (48,56):
        labels[n]=np.zeros((len(dev),n*n),int)
        labels[n][tiny]=mask_cells([r for r in dev if r["tiny"]],n)
    return rows,h,g,refs,tiny,truth,labels


def one(jobs,p,engine):
    rows,h,g,refs,tiny,truth,labels=setup(p)
    ids=[r["id"] for r in rows+h]
    raw={};by=[];cache={};per={}
    with np.load(parent_file(jobs[2],p+".npz")) as heads:
        for k,key in ARMS.items():
            job=jobs[int(k=="compressed")]
            meta=read(job,p+".json")
            assert ids==meta["ids"] and meta["refs"]==[r["id"] for r in refs]
            n=48 if k=="anchor" else 56
            with np.load(parent_file(job,p+".npz")) as src:
                field=src[key+".field"]
                assert field.shape==(len(ids),n*n)
                base=None
                output=[]
                for j,phase in enumerate([None]+(list(PHASES) if n==56 else [])):
                    expired()
                    mask=None if phase is None else keep(*phase)
                    record,stats=measure(rows,h,g,tiny,labels[n],truth,field,(j-1,mask),n,engine,cache,base)
                    if j==0:
                        base=record
                        for name in ("score","ix"):
                            np.testing.assert_array_equal(record[name],src[key+"."+name])
                        if n==56:
                            for hd in HEADS:
                                np.testing.assert_array_equal(heads[k+"."+hd][:len(ids)],record[hd])
                    for name,a in record.items():
                        raw.setdefault(k+"."+name,[]).append(a)
                    by.extend(dict(product=p,arm=k,**stats[hd][0]) for hd in HEADS)
                    output.append(np.stack([stats[hd][1] for hd in HEADS]))
            per[k]=np.stack(output)
            raw[k+".data"]=per[k]
    save(p+".json",dict(ids=ids,phases=PHASES))
    np.savez_compressed(OUT/(p+".npz"),**raw)
    print(p,len(cache),flush=True)
    return by,per,rows[16:]


def reduce(by,keys=("arm","phase","head")):
    out=[]
    groups={}
    for row in by:
        k=tuple(row[a] for a in keys)
        groups.setdefault(k,[]).append(row)
    for k,data in groups.items():
        assert len(data)==len(P)
        out.append(dict(zip(keys,k))|{a:sum(v[a] for v in data) for a in data[0]
                           if a not in keys and a not in ("product","cut","prev")})
    return out


def main():
    jobs=parents()[:3]
    assert np.stack([keep(*xy) for xy in PHASES]).sum(0).min()==36
    engine=Review()
    parts=[one(jobs,p,engine) for p in P]
    by=sum((v for v,_,_ in parts),[])
    rows=sum((r for _,_,r in parts),[])
    macro=reduce(by)
    table("by.csv",by)
    table("phases.csv",macro)
    out=[];checks=[]
    u=bootstrap(rows).astype(float)
    per={k:np.concatenate([part[k] for _,part,_ in parts],2) for k in ARMS}
    for k,vals in per.items():
        for j,head in enumerate(HEADS):
            picked=[r for r in macro if r["arm"]==k and r["head"]==head]
            assert [x["phase"] for x in picked]==list(range(-1,len(vals)-1))
            for mode,sub in (("all",slice(0,1)),("thin",slice(1,None))):
                if mode=="thin" and k=="anchor":
                    continue
                pts=vals[sub,j]
                mu=pts.mean(0)
                obs=pts.sum(1)
                group=picked[sub]
                stats={a:np.mean([x[a] for x in group]) for a in group[0] if a not in ("arm","head","phase")}
                check=np.stack([mu.sum(0),[stats[a] for a in MAIN]])
                np.testing.assert_allclose(check[0],check[1],rtol=0,atol=1.e-9)
                record=dict(arm=k,head=head,mode=mode,**stats)
                for m,a in enumerate(MAIN):
                    record.update({a+"_min":obs[:,m].min(),a+"_max":obs[:,m].max()})
                out.append(record)
                for baseline,z in (("full",vals[0,j]),("anchor",per["anchor"][0,j])):
                    b=u@(mu-z)
                    row=dict(arm=k,head=head,mode=mode,baseline=baseline)
                    for m,a in enumerate(MAIN):
                        lo,hi=np.percentile(b[:,m],[2.5,97.5])
                        row.update({a:(mu-z)[:,m].sum(),a+"_lo":lo,a+"_hi":hi})
                    checks.append(row)
    table("macro.csv",out)
    table("deltas.csv",checks)
    save("summary.json",dict(sources=jobs,arms=ARMS,phases=PHASES,fields=MAIN,heads=HEADS,engine=engine.meta,
       note="D37e first support. Preserve full 3x3 for location. Per-phase refitted T16. Phase -1 unrestricted."))


if __name__=="__main__":
    main()
