"""V7d. Intervene on a single learned projection by a fixed training-panel shift."""
import argparse
from collections import Counter
import csv
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from . import decay_exchange as v7, exchange_validity as ev, tune_exchange as tx
from .locks import ROOT, digest
from .records import EXP, labels, new, read
from .score import bootstrap, interval
from .score_io import check, load_predictions
from .tune_path_eval import DEV, expect, receipt
from .worker import put

PLAN = "6dd31d463a0a99bc93734c2044b40118196bceeed24ff25eaef940276761cedd"
FEATURE = "v_peak"
MODES = ("mean","residual","scale","constant")
COMMON = {k:v for k,v in v7.COMMON.items() if k!="decay_exchange"}
COMMON.update(projection_shift="V7d", feature=FEATURE, shift_plan=PLAN, v6_training=v7.LOCK)
SPEC = EXP/"configs/v7d-dev.json"
VECTOR = ROOT/"scores/v7d-mean/summary.json"
DRAW_SEED = 20261228


def load_stats():
    from . import projection_mean as pm
    for d in (EXP/"records",ROOT/"scores/v7d-prereg"):
        check(digest(d/"DECAY-SHIFT.md")==PLAN,"V7d plan drift")
    delta, scale = pm.load()
    target = pm.load_target()
    check(type(scale) is float and scale>0 and math.isfinite(scale) and
          all(v.device.type=="cpu" and v.dtype==torch.float32 and v.shape==(3584,) and
              torch.isfinite(v).all() and v.norm()>0 for v in (delta,target)), "mean statistics")
    return delta, scale, target


def config(mode):
    check(mode in MODES, "unknown shift")
    arms = v7.endpoints(FEATURE,"KD")
    path = v7.path(arms["L" if mode in ("residual","constant") else "E"])
    return dict(label="V7d-"+mode,shift_mode=mode,adapter="v7d_"+mode,init=str(path),
                init_sha256=digest(path),parents=[arms[k]["run"] for k in ("E","L")],
                shift_source=digest(VECTOR))


def spec():
    # Cache-only eval, four small workers with no optimizer or saved model.
    return dict(batch="V7d.dev",common=COMMON,jobs=[config(m) for m in MODES],reserve_gib=8)


def validate(c):
    expected = {**COMMON,**tx.DEFAULTS,**config(c["shift_mode"])}
    expect(c,**expected)
    check(set(c)<=set(expected)|tx.RUNTIME, "extra V7d option")
    check(read(SPEC)==spec(), "V7d grid")
    if "source_dir" in c:
        d=Path(c["source_dir"])
        idx=read(d/"sha256.json")
        check(d.resolve()==d and d.parent==ROOT/"provenance" and
              digest(d/"sha256.json")==c["source_hash"],"worker snapshot")
        for rel in ("configs/v7d-dev.json","lt/worker.py","lt/projection_shift.py",
                    "lt/projection_mean.py","lt/decay_exchange.py","lt/tune_exchange.py"):
            check(idx[rel]==digest(d/rel)==digest(EXP/rel),"shift source "+rel)


def intervene(states, mode, stats):
    """This returns a new state dictionary. Neither frozen endpoint is mutated."""
    check(mode in MODES,"shift mode")
    d,s,u = stats
    weights=tx.compose(states,"LE" if mode in ("residual","constant") else "EE")
    w,b = weights["up.weight"],weights["up.bias"]
    check(d.shape==b.shape==u.shape and w.shape[0]==len(b) and d.dtype==u.dtype==b.dtype
          and torch.isfinite(d).all() and torch.isfinite(u).all() and
          math.isfinite(s) and s>0, "shift dimensions or scale")
    if mode=="mean":
        weights["up.bias"]=b+d
    elif mode=="residual":
        weights["up.bias"]=b-d
    elif mode=="scale":
        weights["up.weight"],weights["up.bias"]=s*w,s*b
    else:
        weights["up.weight"],weights["up.bias"]=torch.zeros_like(w),u.clone()
    return weights


@torch.no_grad()
def build(states,mode,stats):
    adjusted=intervene(states,mode,stats)
    model=tx.instantiate(adjusted,FEATURE)
    base,m,content=tx.split(adjusted)
    info=dict(mode=mode,base=tx.state_hash(base),map=tx.state_hash(m),content=tx.state_hash(content),
              weights=tx.learn.model_hash(model),mean=digest(VECTOR))
    return model,info


@torch.no_grad()
def exercise(states,stats):
    d,s,u=stats
    rng=torch.Generator().manual_seed(711)
    inputs=torch.randn(64,8,generator=rng)
    def project(w):
        h=F.gelu(F.linear(inputs,w["down.weight"],w["down.bias"]))
        return F.linear(h,w["up.weight"],w["up.bias"])
    e,l=map(project,(states["E"],states["L"]))
    expected=dict(mean=e+d,residual=l-d,scale=e*s,constant=u.expand_as(e))
    hashes,errors={},{}
    base=tx.split(states["E"])
    for mode in MODES:
        model,info=build(states,mode,stats)
        check(info["base"]==tx.state_hash(base[0]) and info["content"]==tx.state_hash(base[2]),
              "base or content drift")
        error=(project(model.state_dict())-expected[mode]).abs().max().item()
        check(error<1e-5,"FP32 output mismatch")
        hashes[mode],errors[mode]=info,error
    check(len({v["weights"] for v in hashes.values()})==len(MODES), "duplicate states")
    return hashes,errors


@torch.no_grad()
def evaluate(host,rows,c,out,start):
    validate(c)
    check(len(rows)==384 and all(r["role"]=="design" and r["support_role"]=="bank" for r in rows),
          "development only")
    states=v7.load(FEATURE,v7.endpoints(FEATURE,"KD"))
    model,info=build(states,c["shift_mode"],load_stats())
    put(out,"shift.json",info)
    result=tx.replay(host,rows,c,out,start,model.to(host.device),info["weights"])
    check(result["processed"]==384 and host.writes==0 and host.hits==768,"cache only")
    return dict(result,shift=info)


def runs(hashes):
    check(digest(ev.SOURCE)==ev.LOCK,"V7 results")
    v=read(ev.SOURCE)["results"]["v_peak_KD"]
    original={r["weights"]["cell"]:r for r in v["runs"].values()}
    out={k:original[k] for k in ("EE","LE")}
    for mode in MODES:
        label="V7d-"+mode
        d,=labels(label)
        files,h=receipt(d,"eval",label)
        c,result=tx.tp.ta.common(d,"eval",FEATURE)
        validate(c)
        info=hashes[mode]
        expect(result,processed=384,predictions=1536,layouts=384,panels={d:768 for d in DEV},
               weights=info["weights"],shift=info,cache_hits=768,cache_writes=0)
        check(read(d/"shift.json")==info and digest(d/"shift.json")==files["shift.json"]["sha256"],
              "active shift")
        out[mode]=dict(run=d.name,adapter=c["adapter"],weights=info,config=digest(d/"config.json"),
                       evidence=h,parents=c["parents"])
    return out


def inputs(dev,rows,qs,sources):
    arms={}
    geometry=set()
    for mode,r in sources.items():
        d=ROOT/"runs"/r["run"]
        config=read(d/"config.json")
        files,h=receipt(d,"eval",config["label"])
        check(h==r["evidence"] and r["config"]==digest(d/"config.json") and
              read(d/"result.json")["weights"]==r["weights"]["weights"],"wrong source")
        path=d/("panel-"+dev+".jsonl")
        for file in (path,d/"layouts.jsonl.gz"):
            check(files[file.name]["sha256"]==digest(file),"shift evidence")
        geometry.add(tx.tp.ta.layout(d,FEATURE,dev,rows))
        data=load_predictions([path],qs,[])
        key=r["adapter"],"quad"
        check(set(data)=={key} and list(data[key])==list(qs),"shift arm alignment")
        arm=data[key]
        for i,(qid,(_,_,q)) in enumerate(qs.items()):
            expect(arm[qid],run_id=d.name,kq=64,kr=[16],kextra=0,
                   option_order=[q["option_ids"][k] for k in q["letters"]],
                   layout_id=i//4+192*DEV.index(dev))
        arms[mode]=arm
    check(len(geometry)==1,"input mismatch")
    return arms,geometry.pop()


def paired(dev,rows,arms):
    values={}
    for name,arm in arms.items():
        counter=Counter()
        values[name]=[ev.measure(row,arm,counter) for row in rows]
    for subset in ("all","visible","normal","invisible"):
        ids=[i for i,r in enumerate(rows) if subset=="all" or r["visibility"]==subset]
        groups=[rows[i]["group_id"] for i in ids]
        check(len(ids)==len(set(groups))>=2,"group alignment")
        metrics=["valid","vis_valid","vis_alarm","menu_alarm","actual","menu"]
        if subset=="visible":
            metrics.append("strict_attrs")
        for m in metrics:
            x=np.asarray([[v[i][m] for v in values.values()] for i in ids],dtype=float)
            check(np.isin(x,(0,1)).all(),"indicator")
            draws=bootstrap(x,groups,2000,DRAW_SEED)
            for i,name in enumerate(arms):
                for b,base in enumerate(arms):
                    if base not in ("EE","LE") or name==base:
                        continue
                    diff=x[:,i]-x[:,b]
                    yield dict(dev=dev,subset=subset,metric=m,arm=name,base=base,n=len(ids),
                        before=int(x[:,b].sum()),after=int(x[:,i].sum()),
                        up=int((diff>0).sum()),down=int((diff<0).sum()),delta=diff.mean(),
                        **interval(draws[:,i]-draws[:,b]))


def audit(dest,hashes,errors):
    sources=runs(hashes)
    effects,geom=[],{}
    groups=set()
    for dev in DEV:
        _,rows,qs,_=tx.tp.ta.datasets(ROOT,dev)
        arms,geom[dev]=inputs(dev,rows,qs,sources)
        groups.update(r["group_id"] for r in rows)
        effects.extend(paired(dev,rows,arms))
    check(len(groups)==384,"dev overlap")
    dest.mkdir()
    path=dest/"effects.csv"
    with path.open("x") as stream:
        w=csv.DictWriter(stream,fieldnames=list(effects[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(effects)
    new(dest/"summary.json",dict(command=sys.orig_argv,plan=PLAN,seed=DRAW_SEED,draws=2000,
        config=digest(SPEC),vector=digest(VECTOR),modules={k:digest(EXP/"lt"/(k+".py")) for k
            in ("projection_shift","projection_mean","exchange_validity","decay_exchange","tune_exchange")},
        runs=sources,geometry=geom,synthetic_max_error=errors,outputs={path.name:digest(path)}))
    print(dest,digest(dest/"summary.json"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write-configs",action="store_true")
    g.add_argument("--out",type=Path)
    a=p.parse_args()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU audit only")
    stats=load_stats()
    states=v7.load(FEATURE,v7.endpoints(FEATURE,"KD"))
    hashes,errors=exercise(states,stats)
    if a.write_configs and not SPEC.exists():
        new(SPEC,spec())
    for j in spec()["jobs"]:
        validate({**COMMON,**tx.DEFAULTS,**j})
    if a.out:
        check(a.out.parent==ROOT/"scores" and a.out.resolve()==a.out and
              a.out.name.startswith("v7d-") and not a.out.exists(),"fresh score directory")
        audit(a.out,hashes,errors)
    else:
        print(digest(SPEC),max(errors.values()))


if __name__=="__main__":
    main()
