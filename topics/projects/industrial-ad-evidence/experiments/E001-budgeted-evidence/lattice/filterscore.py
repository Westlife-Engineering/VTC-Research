"""DINO59c. Refit each support-specific setup. Preserve paired donor draws."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from lattice.keys import BLOCK
from lattice.phase import ARMS
from mapfusion.subpixel import SUB
from nativerange.events import OUTCOMES,RAWS,RULES,effects
from reexpand.dense import head,centers
from reexpand.robust import quality_at
from reservoir.guard import targets
from reviewpath.cpu import Review
from scorecard import read,parents,table

FIELDS=OUTCOMES+("wins",)


def observation(values,k,j,model):
    s=values[k+".score"][j]
    ix=values[k+".ix"][j].astype(int)
    t=values[k+".third"][values[k+".weights"][j]]
    near=values[k+".near"][j]
    assert s[:16].std()>0
    point=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model)
    return s,point


def collect(job,cfg,p,old,engine):
    rows,h,g,refs=groups(p)
    sel=slice(16,len(rows))
    dev=rows[sel]
    tiny=np.array([v["tiny"] for v in dev],bool)
    y=np.array([v["label"] for v in dev],bool)
    masks=targets(dev)
    expected=read(job,p+".json")
    assert expected["ids"]==[v["id"] for v in rows+h] and expected["refs"]==[v["id"] for v in refs]
    assert len(expected["rest"])==56
    prior=read(cfg["source"],p+".json")
    assert prior==expected
    model=head(cfg["fit"],p)
    cache={};save_data={};result={}
    cases=cfg["programs"]
    if cfg["name"]=="native":
        cases=cases+["anchor"]
        anchor=cfg["anchor"]
        meta=read(anchor,p+".json")
        assert meta["ids"]==expected["ids"] and meta["members"]==expected["refs"]+expected["rest"]
        with np.load(parent_file(anchor,p+".npz")) as f:
            small=f["f0.s672.b11.s"],f["f0.s672.b11.point"]
    with np.load(parent_file(job,p+".npz")) as f:
        values=dict(f)
    with np.load(parent_file(cfg["source"],p+".npz")) as f:
        original=f[cfg["route"]+".point"]
    obs=[]
    for k in cases:
        expired()
        count=1 if k=="anchor" else BLOCK+1
        n=48 if k=="anchor" else 56
        parts=[];geometry=[]
        for j in range(count):
            s,pt=small if k=="anchor" else observation(values,k,j,model)
            if not j and k=="raw":
                np.testing.assert_array_equal(pt,original)
            assert len(s)==len(rows+h)+56
            geometry.append(pt[sel])
            q=quality_at(masks,pt[sel],n*SUB,tiny,engine,cache)
            internal=(s[sel],s[-56:],s[:16].max())
            if k=="raw":
                obs.append((internal,q))
            left,quality=obs[j]
            win=np.zeros(len(dev))
            win[g["ix"]-16]=s[g["ix"]]>s[len(rows):len(rows+h)]
            chunk=[]
            for rule in RULES:
                data=effects(left,internal,quality,q,y,tiny,rule)
                chunk.append(np.column_stack((data,win)))
            parts.append(np.stack(chunk))
        items=np.stack(parts)
        save_data[k+".points"]=np.stack(geometry)
        save_data[k+".items"]=items
        result[k]=items
    old_info=read(old)
    for k,name in (("raw",cfg["route"]),("anchor",ARMS["anchor"])):
        if k in result and name in old_info["keys"]:
            prev=np.load(parent_file(old,p+".npy"))
            ix=old_info["keys"].index(name)
            np.testing.assert_allclose(result[k][0,:,:,:len(RAWS)],prev[0,:,ix,:,:len(RAWS)],atol=1.e-12,rtol=0)
    print(p,len(cache),flush=True)
    np.savez_compressed(OUT/(p+".npz"),**save_data)
    save(p+".json",dict(ids=[v["id"] for v in dev]))
    return [dict(product=p,route=cfg["name"],mode=k,rule=rule,layer="all" if not j else "joint",phase=j-1,
                 **dict(zip(FIELDS,a.sum(0),strict=True)))
            for k,z in result.items() for j,b in enumerate(z) for rule,a in zip(RULES,b,strict=True)]


def main():
    job,old=parents()[:2]
    cfg=read(job)
    engine=Review()
    by=[v for p in P for v in collect(job,cfg,p,old,engine)]
    table("scores.csv",by)
    save("summary.json",dict(job=job,name=cfg["name"],fields=FIELDS,rules=RULES,engine=engine.meta,
         old=old,options=cfg["programs"],note="First eight. Paired differences compare raw RGB to the named mode, same reduction. Anchor uses full."))


if __name__=="__main__":
    main()
