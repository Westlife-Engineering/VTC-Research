"""D51p, D56p and D62p. Apply each shared bootstrap draw once, then average the four matched effects."""
from collections import defaultdict
import os
from pathlib import Path
import sys
import numpy as np
from control import get,put,sha
from study import manifest,info,check_stop,path_for,select_paths
from tables import output
import paired as p

C=tuple(f"r51_c{i}" for i in range(4))
D=tuple(f"r51_d{i}" for i in range(4))
REFS=("b6_p_bin","P61-160510","r22_typical_pkb","r22_whole_pkb")
NAMES={"C":C,"D":D,**{r:4*(r,) for r in REFS}}
CHECKS=(("D","C"),*((side,r) for side in ("C","D") for r in REFS))
METRICS=tuple(p.LIMIT)


def family(tag):
    if tag=="D51p":return "S51","G51","D",NAMES,CHECKS
    if tag=="D56p":
        names={s:tuple(f"r56_{s.lower()}{j}" for j in range(4)) for s in ("C","W")}
        names.update({r:4*(r,) for r in REFS})
        checks=(("W","C"),*((side,r) for side in ("C","W") for r in REFS))
        return "S56","G56","W",names,checks
    if tag=="D62p":
        names={s:tuple(f"r62_{s.lower()}{j}" for j in range(4)) for s in ("C","D")}
        names.update({r:4*(r,) for r in REFS})
        return "S62","G62","D",names,CHECKS
    raise ValueError("unknown phase study")


def contrasts(values,design,arms_by_phase=NAMES,checks=CHECKS):
    """Percent point differences, per phase. Row 0 is original, then paired draws."""
    arms=design["arms"]
    pairs=[tuple(q) for q in design["pairs"]]
    assert values.ndim==3 and values.shape[1]==len(arms)+len(pairs) and values.shape[2]>=3
    for candidate,reference in checks:
        take=list(zip(arms_by_phase[candidate],arms_by_phase[reference],strict=True))
        base=values[:,[arms.index(b) for _,b in take],:3]
        own=values[:,[arms.index(a) for a,_ in take],:3]
        fixed=values[:,[len(arms)+pairs.index((a,b)) for a,b in take],:3]
        assert own.shape==base.shape==fixed.shape==(len(values),4,3)
        yield candidate,reference,own,base,own-base,fixed-base


def validate(value,expected):
    actual=p.interval(value)
    assert actual["valid"]==expected["valid"]
    for k in ("point","lo","hi"):
        a,b=actual[k],expected[k]
        assert (a is b is None) or abs(a-b)<1.e-8,(a,b)


def matched(own,base):
    if own.shape!=base.shape or own.ndim!=3 or own.shape[1]!=4:
        raise ValueError("four aligned effects required")
    return (own-base).mean(axis=1)


def changes(parts,a,b,k,arms_by_phase=NAMES):
    changed=set();nonzero=defaultdict(int);changed_images=0
    for part in parts:
        mask=part["masks"][k]
        d=sum(part["alarms"][x,x].astype(int) for x in arms_by_phase[a])
        c=sum(part["alarms"][x,x].astype(int) for x in arms_by_phase[b])
        for i in np.flatnonzero(mask & (d!=c)):
            group=part["rows"][i]["group_id"]
            changed.add(group);changed_images+=1
            nonzero[group]+=int(d[i]-c[i])
    return dict(images_different=changed_images,groups_with_image_change=len(changed),
                groups_nonzero=sum(v!=0 for v in nonzero.values()))


def run_dataset(ds,parts,products,design,witness,arms_by_phase=NAMES,checks=CHECKS):
    raw=p.combine(v["counts"] for v in parts)
    den=p.combine(v["den"] for v in parts)
    values=100*p.divide(raw,den)
    delta=[];by_product=[];by_phase=[]
    checked=0
    # Raw product and delete-one-product values have their own denominators.
    local={}
    for prod,part in zip(products,parts,strict=True):
        single=100*p.divide(part["counts"][:1],part["den"][:1])
        leave=100*p.divide(raw[:1]-part["counts"][:1],den[:1]-part["den"][:1])
        for scope,group in (("only",single),("omit",leave)):
            for a,b,own,base,eff,fr in contrasts(group,design,arms_by_phase,checks):
                local[prod,scope,a,b]=(own,base,eff,fr)
    for a,b,own,base,eff,fr in contrasts(values,design,arms_by_phase,checks):
        meta=dict(dataset=ds,candidate=a,reference=b)
        avg=matched(own,base)
        assert np.allclose(avg,eff.mean(axis=1),equal_nan=True)
        for k,metric in enumerate(METRICS):
            for j,(x,y) in enumerate(zip(arms_by_phase[a],arms_by_phase[b],strict=True)):
                pair=witness[ds,x,y]
                validate(eff[:,j,k],pair[metric])
                validate(fr[:,j,k],pair["fixed_threshold"][metric])
                checked+=2
                by_phase.append(dict(**meta,metric=metric,phase=j,arm=x,parent=y,own=own[0,j,k],
                                     base=base[0,j,k],difference=eff[0,j,k],fixed=fr[0,j,k]))
            omit=[]
            for prod,part in zip(products,parts,strict=True):
                u,v,l,f=local[prod,"only",a,b]
                removed=local[prod,"omit",a,b][2][0,:,k].mean()
                omit.append(removed)
                n=int(part["masks"][k].sum())
                by_product.append(dict(**meta,metric=metric,product=prod,n=n,
                                    own=u[0,:,k].mean() if n else None,base=v[0,:,k].mean() if n else None,
                                    difference=l[0,:,k].mean() if n else None,
                                    fixed=f[0,:,k].mean() if n else None,delete=removed))
            assert np.all(np.isfinite(omit))
            support=p.endpoint_support([r for part in parts for r in part["rows"]],
                                       np.concatenate([part["masks"][k] for part in parts]))
            flip=changes(parts,a,b,k,arms_by_phase)
            v=avg[:,k]
            guard=p.guard(v,metric,flip["groups_nonzero"],support)
            fixed=p.interval(fr[:,:,k].mean(axis=1))
            delta.append(dict(**meta,metric=metric,images=support["images"],groups=support["groups"],
                       own=own[0,:,k].mean(),base=base[0,:,k].mean(),**p.interval(v),
                       fixed=fixed["point"],fixed_lo=fixed["lo"],fixed_hi=fixed["hi"],fixed_valid=fixed["valid"],
                       phase_min=eff[0,:,k].min(),phase_max=eff[0,:,k].max(),
                       omit_min=min(omit),omit_max=max(omit),
                       delete_group_min=guard["delete_min"],delete_group_max=guard["delete_max"],
                       flags="|".join(guard["flags"]),**flip))
    return delta,by_product,by_phase,checked


def main(path):
    state=get(path)
    cfg=state["config"]
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    label,source,other,arms_by_phase,checks=family(cfg["name"])
    assert cfg["samples"]==["A","calibration"] and cfg["parents"]==[label,*cfg["pred"]]
    runs={k:info(k) for k in cfg["parents"]}
    assert state["parents"]==[v[0].name for v in runs.values()]
    assert state["receipts"]=={k:v[2]["receipt"] for k,v in runs.items()}
    score=runs[label][1]
    assert score["samples"]==state["samples"]=={s:sha(manifest(s)) for s in cfg["samples"]}
    assert score["config"]["pred"]==cfg["pred"] and score["code"]["paired.py"]==state["code"]["paired.py"]
    assert all(score["receipts"][k]==state["receipts"][k] for k in cfg["pred"])
    report=get(path_for(label,"out/summary.json"))
    design=report["design"];p.design(design)
    assert report["split"]=="A" and set(arms_by_phase[other]+arms_by_phase["C"])==set(runs[source][1]["config"]["arms"])
    witness={(r["dataset"],r["candidate"],r["reference"]):r for r in report["pairs"]}
    ids=p.manifests(manifest("A"),manifest("calibration"))
    pred,_,_=p.predictions(ids,design,select_paths(cfg["pred"]),True)
    assert len(ids)==12221 and p.REPS==2000 and p.SEED==42
    groups=p.bucket(sorted(ids.values(),key=lambda r:r["id"]),lambda r:(*p.product(r),r["role"]))
    rng1,rng2=[np.random.default_rng(x) for x in np.random.SeedSequence(42).spawn(2)]
    delta=[];products=[];phases=[];n=0
    for ds in sorted({d for d,_,g in groups if g=="A"}):
        parts=[];names=[]
        for d,prod,g in sorted(groups):
            if d!=ds or g!="A":continue
            check_stop()
            names.append(prod)
            parts.append(p.per_product(groups[d,prod,"A"],groups[d,prod,"calibration"],pred,
                                       list(map(tuple,design["pairs"])),rng1,rng2))
        a,b,c,x=run_dataset(ds,parts,names,design,witness,arms_by_phase,checks)
        delta+=a;products+=b;phases+=c;n+=x
    assert len(products)==27*len(checks)*3 and n==len(delta)*8==432
    out=path.parent/"out";out.mkdir()
    output(out,"delta",delta);output(out,"by_product",products);output(out,"by_phase",phases)
    put(out/"summary.json",dict(score=label,phases=4,checked_intervals=n,receipts=state["receipts"],
                               bootstrap_draws=p.REPS,seed=p.SEED))


if __name__=="__main__":main(Path(sys.argv[1]))
