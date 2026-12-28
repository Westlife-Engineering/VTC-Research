"""Z4 CPU audit. Verify frozen Z2 support, routing and signals before testing attribute shifts."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer

from . import coordinate_edit as edit,coordinate_probe as cp,coordinate_probe_replay as replay
from . import field_order as fo,pixel_audit as px,reference_score as rs,tile_audit as z2
from .control_score import digest,load_panels,read,stable
from .coordinate_probe_heads import load_head
from .locks import ROOT
from .score_io import check,FIELDS,NONE

CONFIG="4880912c1c1b2061867d9c4dd3ec585e792fac419d7e70aa0fa5aec0974df72f"
OPERATOR="c9da939c44334e2ad1a751f21a814615fb8c474e8a61d6ef8ca2b6ef9cad47ca"
PACKAGE="a8c3d4b379ea47d86195f7448bfffad4972c3844b6a618d16f3ea1b33dc4777a"
BASE="pos_original"
VIEWS=("WW","TW")
MODES=("read","matched","both","kernel","random")
AXES=("horizontal","vertical")


def validate(d,jobs):
    # Refuse unregistered paths before opening any run outputs.
    reg=read(z2.EXP/"results"/"runs"/(d.name+".json"))
    check(reg["status"]=="passed" and reg["label"] in jobs and
          d.resolve()==(ROOT/"runs"/d.name).resolve(),"unregistered Z4 job")
    c=read(d/"config.json")
    spec=jobs[reg["label"]]
    edit.validate(c)
    check(reg["config_hash"]==digest(d/"config.json") and reg["working_tree_hash"]==c["source_hash"]
          and reg["evidence"][0]["sha256"]==digest(d/"evidence.json")
          and all(c[k]==v for k,v in spec.items() if k!="parents")
          and set(spec["parents"])<=set(c["parents"]),"Z4 registration/config")
    src=Path(c["source_dir"])
    check(digest(src/"configs/z4.json")==CONFIG and digest(src/"lt/coordinate_edit.py")==OPERATOR
          and digest(src/"lt/tile_views.py")==z2.OPERATOR,"source drift")
    for path in ("lt/coordinate_probe.py","lt/coordinate_probe_heads.py","lt/worker.py","lt/learn.py",
                 "lt/routes.py","lt/host.py","lt/evidence.py"):
        check(digest(src/path)==read(src/"sha256.json")[path],"snapshot "+path)
    r=read(d/"result.json")
    check(c["manifests"]=={str(ROOT/"manifests"/(p+".jsonl")):rs.LOCKS[p] for p in z2.DEVS} and
          c["model_revision"]==rs.MODEL and c["dataset_revision"]==rs.DATA and
          r["cache_hits"]==768 and r["cache_writes"]==r["tile_calls"]==0,"Z4 input path")
    return c


def add_layout(t,key,base,ledger,name):
    ad,view,vid=key
    ref,q=t["slots"]
    z2.geometry(q,ad,"wide")
    if name=="wide":
        check(key not in base,"duplicate Z2 slot")
        base[key]=(ref,q,t["positions"])
        return
    ref0,q0,positions=base[key]
    check(ref==ref0 and positions==t["positions"],"support or M-RoPE drift")
    meta=q["meta"].pop("coordinate_edit")
    check(meta["name"]==name and meta["original"]==q0["feature_sha256"],"edit origin")
    after=q["feature_sha256"]
    if name!=BASE:
        q["feature_sha256"]=meta["original"]
        if ad=="e1_map":
            q["adapted_sha256"]=q0["adapted_sha256"]
    check(q==q0,"indices, sources, original or deviation signal changed")
    a=np.asarray(meta["measurements"],dtype=float)
    check(a.shape==(64,9) and np.isfinite(a).all() and
          abs(meta["max_error"]-abs(a[:,4:6]-a[:,2:4]-a[:,:2]).max())<1e-9,"invalid measurements")
    k=(view,vid,name)
    if k in ledger:
        sig,prior=ledger[k]
        check(sig==after and np.max(abs(a-prior))<1e-6,"cross-adapter mismatch")
    else:
        ledger[k]=(after,a)


def collect(paths):
    config=z2.EXP/"configs/z4.json"
    check(digest(config)==CONFIG and digest(Path(edit.__file__))==OPERATOR and digest(edit.FILE)==PACKAGE
          and digest(fo.TOKENIZER)==rs.TOKENIZER,"local Z4 lock")
    plan=read(config)
    jobs={j["label"]:{**plan["common"],**j} for j in plan["jobs"]}
    parents={ROOT/"runs"/p for j in jobs.values() for p in j["parents"]}
    check(len(parents)==4 and len(jobs)==8 and (not paths or len(set(paths))==8),"run coverage")
    files,runs=[],[]
    panels=load_panels(ROOT/"manifests",z2.DEVS,1,files)
    rows=[r for p in z2.DEVS for r in panels[p]]
    traces={v:[z2.tv.TileHost(SimpleNamespace(side=448,n=256,taps=(16,)),v).trace(r) for r in rows]
            for v in VIEWS}
    tok=Tokenizer.from_file(str(fo.TOKENIZER))
    base,ledger,protocol,old_outputs,new_outputs={},{},{},{},{}
    values=defaultdict(dict)
    seen=set()
    for d in [*sorted(parents),*paths]:
        old=d in parents
        if old:
            c,ad,view,_=z2.job(ROOT,d,False)
            check(view in VIEWS,"Z2 view")
            names=["wide"]
        else:
            c=validate(d,jobs)
            ad="e1_map" if c.get("feature") else "m512"
            view=c["tile_views"]
            names=c["routes"]
            check(c["label"] not in seen,"duplicate shard")
            seen.add(c["label"])
        check(digest(d/"preprocess.json")==read(d/"evidence.json")["preprocess.json"]["sha256"]
              and read(d/"preprocess.json")==traces[view],"preprocessing")
        block=defaultdict(dict)
        run=fo.collect(d,panels,1,tok,defaultdict(dict),block,files)
        stable(protocol,ad,run["protocol"],"Z2 training/inference protocol")
        runs.append(dict(label=c["label"],receipt=digest(d/"evidence.json"),**run))
        with gzip.open(d/"layouts.jsonl.gz") as stream:
            for r in rows:
                vid=r["view_id"]
                for name in c["routes"]:
                    t=rs.parse(next(stream))
                    check((t["view_id"],t["route"])==(vid,name),"layout order")
                    if name in names:
                        add_layout(t,(ad,view,vid),base,ledger,name)
            check(not stream.read(),"layout tail")
        for name in names:
            raw=block[c["adapter"]+"/"+name]
            if old or name==BASE:
                (old_outputs if old else new_outputs)[ad,view]={k:(p["first_id"],p["logits"]) for k,p in raw.items()}
            if not old or not paths:
                arm=name if not old else BASE
                check(arm not in values[ad,view],"repeated arm")
                values[ad,view][arm]=[px.decode(r,{f:raw[r["questions"][f]["question_id"]] for f in FIELDS},
                                                "identity") for r in rows]
    check(not paths or seen==set(jobs),"missing shard")
    for view in VIEWS:
        for ad in z2.WEIGHTS:
            check(set(values[ad,view])==set(edit.names(view) if paths else [BASE]),"missing routes")
    checks=[]
    if paths:
        for key,b in old_outputs.items():
            a=px.compare(b,new_outputs[key])
            check(a["first_changed"]==a["logits_changed"]==0 and a["n"]==1536,"Z2 original replay failed")
            checks.append(dict(adapter=key[0],view=key[1],**a))
        check(len(checks)==4,"missing replay")
    return rows,base,ledger,values,checks,dict(runs=runs,files=files,tokenizer=rs.TOKENIZER)


@lru_cache(maxsize=1)
def axes():
    # QR basis independent of the edit implementation's dual projector.
    h=load_head(edit.FILE,PACKAGE)
    w,b,s=[torch.from_numpy(h[k]) for k in ("weight","bias","slope_G")]
    basis=torch.linalg.qr(w,mode="reduced")[0]
    noise=torch.from_numpy(np.random.default_rng(20261228).normal(size=w.shape))
    return w,b,s,basis,torch.nn.functional.normalize(noise,dim=0)


def unit(v):
    return torch.nn.functional.normalize(v,dim=-1)


def length(v):
    return torch.sqrt((v*v).sum(1,keepdim=True))


def movements(idx):
    xy=torch.stack((idx%16,idx//16),1).double()
    g=(xy+.5)/8-1
    local=(xy%8+.5)/4-1
    x=2*g[:,0]
    y=2*g[:,1]
    zero=torch.zeros_like(x)
    return dict(original=g-g,horizontal=torch.stack([-x,zero],1),vertical=torch.stack([zero,-y],1),
                fold=local-g,restore=g-local,reverse=local-g)


def expected(z,xy,mode):
    w,b,s,Q,rng=axes()
    def project(x):
        return (x@Q)@Q.T
    old=unit(z.double())
    parallel=project(old)
    rem=old-parallel
    radius=length(rem)
    normal=rem/radius
    raw=xy@s.T
    intended=raw@w
    def tangent(v):
        ker=v-project(v)
        return ker-(normal*ker).sum(1,keepdim=True)*normal
    signal=tangent(raw)
    linear=parallel+project(raw)
    fixed=linear if mode in ("read","matched") else linear+signal
    direct=fixed+torch.sqrt(1-length(fixed)**2)*normal
    if mode=="original":
        exact=old
    elif mode in ("both","read"):
        exact=direct
    else:
        check(mode in ("matched","kernel","random"),"unknown mode")
        direction=unit(tangent(xy@rng.T) if mode=="random" else signal)
        half_angle=torch.asin(length(direct-old)/(2*radius))
        exact=parallel+torch.cos(2*half_angle)*rem+torch.sin(2*half_angle)*radius*direction
    target=intended if mode in ("read","both") else torch.zeros_like(xy)
    check(float((length(exact)-1).abs().max())<1e-10 and
          float(((exact-old)@w-target).abs().max())<1e-10,"CPU reconstruction")
    out=(length(z.double())*exact).bfloat16()
    initial=unit(z.float()).double()
    final=unit(out.float()).double()
    measured=torch.cat((target,initial@w+b,final@w+b,length(exact-old),
                       length(unit(out.double())-old),length(out.double())/length(z.double())-1),1)
    return out,measured.numpy(),intended.numpy(),initial.numpy(),final.numpy()


def verify_dose(arr,observed,signature,sha):
    check(signature==sha,"post-edit BF16 mismatch")
    error=abs(arr-observed)
    check(error.shape==(64,9) and np.isfinite(error).all() and error[:,2:6].max()<1e-5
          and error[:,[0,1,6,7,8]].max()<1e-9,"dose disagrees with replay")
    return float(error.max())


def gain(projected,goal):
    return float((projected*goal).sum()/np.square(goal).sum()) if np.square(goal).sum()>0 else 0.


@torch.no_grad()
def doses(rows,base,ledger,preflight):
    refs,cache,_=replay.registered()
    check([r["view_id"] for r in rows]==[r["view_id"] for r in refs],"Z2 identity")
    folds=cp.folds(rows)
    records=[]
    for i,(r,f) in enumerate(zip(rows,folds)):
        vid=r["view_id"]
        h=load_head(edit.FILE,PACKAGE,"z",int(f))
        for view in VIEWS:
            ref,q,pos=base["m512",view,vid]
            ref2,q2,pos2=base["e1_map",view,vid]
            check(ref==ref2 and pos==pos2 and q["idx"]==q2["idx"] and
                  q["feature_sha256"]==q2["feature_sha256"],"Z2 layout between adapters")
            idx=torch.tensor(q["idx"])
            z=replay.features(r,z2.tv.PLANS[view][0],cache[vid])["z"][idx]
            check(rs.signature(z)==q["feature_sha256"],"Z2 input features changed")
            delta=movements(idx)
            stored={}
            for name in edit.names(view):
                target,mode=name.split("_")[1:] if name!=BASE else ("original","original")
                out,a,goal,u,v=expected(z,delta[target],mode)
                signature=rs.signature(out)
                if preflight:
                    cpu,meta=edit.transform(z,idx,name)
                    sha,observed=rs.signature(cpu),np.array(meta["measurements"])
                else:
                    sha,observed=ledger[view,vid,name]
                drift=verify_dose(a,observed,signature,sha)
                stored[target,mode]=a
                full=a[:,4:6]-a[:,2:4]
                held=(v-u)@h["weight"]
                err=abs(full-a[:,:2])
                hold_goal=delta[target].numpy()@h["slope_G"].T@h["weight"]
                dist=a[:,7]
                pair={"matched":"read","kernel":"both","random":"both"}.get(mode)
                ideal_match=real_match=0.
                if pair:
                    prior=stored[target,pair]
                    ideal_match=float(abs(a[:,6]-prior[:,6]).max())
                    real_match=float(abs(dist-prior[:,7]).max())
                    check(ideal_match<1e-9,"pre-quantization dose imbalance")
                records.append(dict(view=view,route=name,group=r["group_id"],category=r["category"],
                    visibility=r["visibility"],fold=int(f),pre_sha=q["feature_sha256"],post_sha=signature,
                    cpu_max=drift,ideal_l2=float(a[:,6].mean()),actual_l2=float(dist.mean()),
                    norm_max=float(abs(a[:,8]).max()),norm_mean=float(abs(a[:,8]).mean()),
                    ideal_pair_max=ideal_match,actual_pair_max=real_match,readout_error_max=float(err.max()),
                    target_norm=float(np.linalg.norm(a[:,:2],axis=1).mean()),
                    full_norm=float(np.linalg.norm(full,axis=1).mean()),
                    held_norm=float(np.linalg.norm(held,axis=1).mean()),
                    full_gain=gain(full,goal),held_gain=gain(held,goal),held_own_gain=gain(held,hold_goal)))
        if i%64==0:
            print("Z2 CPU dose replay",i,flush=True)
    return records


def stats(r,answer,axis=None):
    """Keep the actual first symbol even if it is invalid or no-defect."""
    flags=z2.performance(r,answer)
    loc=answer["loc"]
    y=loc["truth"]
    score=loc["scores"]
    flags.update(loc_none=loc["raw"]==NONE,loc_all_margin=px.lead(loc),
                 loc_invalid=loc["raw"]=="invalid",loc_alarm=max(score[q] for q in px.QUADS)-score[NONE])
    if axis is None:
        return flags
    check(axis in AXES and y==r["loc"] and y in px.QUADS,"axis requires visible field")
    target=px.mirror(y,"h" if axis=="horizontal" else "v")
    orth=px.mirror(y,"v" if axis=="horizontal" else "h")
    item=dict(target_truth=score[target]-score[y],target_orth=score[target]-score[orth],
              target_null=score[target]-score[NONE],true_forced_margin=flags["loc_margin"])
    for mode in ("raw","forced"):
        item[mode+"_target"]=loc[mode]==target
        item[mode+"_orth"]=loc[mode]==orth
        item[mode+"_truth"]=loc[mode]==y
        item[mode+"_target_orth"]=int(loc[mode]==target)-int(loc[mode]==orth)
    return item


def arm(target,mode):
    return "pos_"+target+"_"+mode


def comparisons(view):
    pairs=[(s,BASE) for s in edit.names(view) if s!=BASE]
    for target in edit.TARGETS[view]:
        for a,b in (("read","matched"),("both","kernel"),("both","random"),("kernel","random")):
            pairs.append((arm(target,a),arm(target,b)))
    if view=="TW":
        pairs.extend((arm("restore",m),arm("reverse",m)) for m in MODES)
    return pairs


class Paired:
    def __init__(self,rows,draws,seed):
        products,self.pid=np.unique([r["category"] for r in rows],return_inverse=True)
        self.weights=np.random.default_rng(seed).multinomial(len(products),[1/len(products)]*len(products),
                                                           size=draws)
        self.rows=rows

    def compare(self,tag,ids,a,b):
        """Means per workpiece. Product draws are shared across all contrasts."""
        keys=list(a[0])
        check(len(a)==len(b)==len(ids) and all(list(x)==keys for x in a+b),"paired metrics")
        x,y=[np.array([[row[k] for k in keys] for row in val],dtype=float) for val in (a,b)]
        check(np.isfinite(x).all() and np.isfinite(y).all(),"nonfinite metric")
        d=x-y
        group=self.pid[ids]
        p=self.weights.shape[1]
        den=self.weights@np.bincount(group,minlength=p)
        sums=np.column_stack([np.bincount(group,v,minlength=p) for v in d.T])
        valid=den>0
        dist=(self.weights[valid]@sums)/den[valid,None]
        lo,hi=np.percentile(dist,[2.5,97.5],axis=0)
        return [dict(**tag,metric=k,n=len(ids),products=len(set(group)),a_mean=float(x[:,i].mean()),
                     b_mean=float(y[:,i].mean()),delta=float(d[:,i].mean()),lo=float(lo[i]),hi=float(hi[i]),
                     up=int((d[:,i]>0).sum()),down=int((d[:,i]<0).sum()),valid=int(valid.sum()))
                for i,k in enumerate(keys)]


def joint_response(view,rows,by,ids,mode):
    """Within-workpiece averages for the axis pair or restore minus reverse."""
    result=[]
    for i in ids:
        if view=="WW":
            a=stats(rows[i],by[arm("horizontal",mode)][i],"horizontal")
            b=stats(rows[i],by[arm("vertical",mode)][i],"vertical")
            result.append({k:(a[k]+b[k])*.5 for k in a})
        else:
            a=stats(rows[i],by[arm("restore",mode)][i])
            b=stats(rows[i],by[arm("reverse",mode)][i])
            result.append({k:float(a[k])-float(b[k]) for k in a})
    return result


def summarize(rows,values,draws,seed):
    paired=Paired(rows,draws,seed)
    result=defaultdict(list)
    masks={s:[i for i,r in enumerate(rows) if r["visibility"]==s] for s in ("visible","normal","invisible")}
    masks["negative"]=sorted(masks["normal"]+masks["invisible"])
    check([len(masks[s]) for s in ("visible","normal","invisible")]==[192,96,96],"panel composition")
    ids=masks["visible"]
    for (ad,view),by in values.items():
        panels={s:{k:[stats(rows[i],v[i]) for i in sel] for k,v in by.items()} for s,sel in masks.items()}
        for a,b in comparisons(view):
            prefix=dict(adapter=ad,view=view,a=a,b=b)
            for subset,sel in masks.items():
                p=panels[subset]
                result["effects"].extend(paired.compare(dict(**prefix,subset=subset),sel,p[a],p[b]))
            axis=a.split("_")[1]
            if axis in AXES:
                aa,bb=([stats(rows[i],by[name][i],axis) for i in ids] for name in (a,b))
                result["induction"].extend(paired.compare(dict(**prefix,axis=axis),ids,aa,bb))
        for subset,sel in masks.items():
            if view=="WW" and subset!="visible":
                continue
            joint={m:joint_response(view,rows,by,sel,m) for m in MODES}
            for a,b in (("read","matched"),("both","kernel"),("both","random"),("kernel","random")):
                tag=dict(adapter=ad,view=view,subset=subset,a=a,b=b,
                         contrast="mean_axis" if view=="WW" else "restore_minus_reverse")
                result["specificity"].extend(paired.compare(tag,sel,joint[a],joint[b]))
    return result


def dose_summary(records,rows,draws,seed):
    tables=[]
    paired=Paired(rows,draws,seed)
    for view in VIEWS:
        for name in edit.names(view):
            group=[x for x in records if (x["view"],x["route"])==(view,name)]
            check([x["group"] for x in group]==[r["group_id"] for r in rows],"dose coverage")
            keys=list(group[0])[list(group[0]).index("cpu_max"):]
            for subset in ("all","visible","negative"):
                sel=[i for i,r in enumerate(rows) if subset=="all" or
                     (r["visibility"]=="visible")== (subset=="visible")]
                a=[{k:group[i][k] for k in keys} for i in sel]
                tag=dict(view=view,route=name,subset=subset)
                for row in paired.compare(tag,sel,a,[dict.fromkeys(keys,0.)]*len(sel)):
                    tables.append(dict(**tag,metric=row["metric"],n=len(sel),mean=row["a_mean"],
                                      lo=row["lo"],hi=row["hi"],maximum=max(r[row["metric"]] for r in a)))
    return tables


def run(paths,out,draws,seed):
    cp.cpu()
    check(out.resolve().parent==ROOT/"scores" and not out.exists() and draws>0,"new score directory")
    rows,base,ledger,values,checks,meta=collect(paths)
    measurements=doses(rows,base,ledger,not paths)
    tables=dict(measurements=measurements,dose=dose_summary(measurements,rows,draws,seed))
    if paths:
        tables["replay"]=checks
        tables.update(summarize(rows,values,draws,seed))
    else:
        # Identity responses exercise all scoring keys, without inventing any Z4 observations.
        same={key:dict.fromkeys(edit.names(key[1]),b[BASE]) for key,b in values.items()}
        smoke=summarize(rows,same,64,seed)
        check(all(r["delta"]==0 and r["up"]==r["down"]==0 for t in smoke.values() for r in t),
              "identity comparison")
    px.save(out,tables,dict(**meta,code=digest(Path(__file__)),operator=OPERATOR,config=CONFIG,
                            command=sys.argv,bootstrap=draws,seed=seed,preflight=not paths,
                            dose_source="CPU on Z2" if not paths else "Z4 with CPU replay",
                            package=PACKAGE,z2_cache=replay.SUMMARY))
    print(out,digest(out/"summary.json"))


def main():
    parser=argparse.ArgumentParser()
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs",type=Path,nargs=8)
    source.add_argument("--preflight",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    a=parser.parse_args()
    run(a.runs or [],a.out,a.bootstrap,a.seed)


if __name__=="__main__":
    main()
