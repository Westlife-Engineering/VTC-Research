"""K7. Source of concrete class evidence by groups of downstream readers.

All contrasts are within the original common-menu X views. Switching sources
creates counterfactual answers, never new accuracy measurements. A full model
comparison here is a difference of event rates, not a difference of logits.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shlex
import sys
import numpy as np

from . import inc_label_stats as j8, inc_ordinal as k4
from .config import digest
from .inc_account import table
from .inc_stats import bootstrap
from .runlog import write_json

ARMS=tuple(f"{k:03b}" for k in range(8))
MENUS=(*j8.MENU,"joint")
GROUPS=("stem","menu","tail")
READOUTS=("correct","rank1","invalid","concrete","library_changed","bf16_tie","forced_tie")
TARGET="corrected_both"
EXTRA=("both_minus_normal","flip","flip_N","flip_minus_normal","flip125","flip125_N","flip125_minus_normal")
METRICS=(*j8.TESTS,*EXTRA)
PRINCIPAL=(TARGET,"both","normal_both","both_minus_normal","flip","flip_minus_normal","flip125_minus_normal")


def factorial(levels):
    """Average paired switches, open alone, and leave-one-group-out separately."""
    assert set(levels)==set(ARMS)
    diff={"all":levels["111"]-levels["000"]}
    for i,group in enumerate(GROUPS):
        def bit(a,v):
            return a[:i]+v+a[i+1:]
        low=bit("000","1")
        high=bit("111","0")
        deltas=[levels[bit(a,"1")]-levels[a] for a in ARMS if a[i]=="0"]
        diff[group]=np.mean(deltas,0)
        diff[group+"_only"]=levels[low]-levels["000"]
        diff[group+"_drop"]=levels["111"]-levels[high]
    return diff


def interactions(levels):
    result={}
    for bits in ((0,1),(0,2),(1,2),(0,1,2)):
        x=sum((-1)**sum(k[j]=="0" for j in bits)*levels[k] for k in ARMS)/(2**(3-len(bits)))
        result["_".join(GROUPS[j] for j in bits)]=x
    return result


def read(root,folder):
    original,items,by,hashes=j8.load(root)
    def get(name):
        p=root/"summary"/name
        a=p.with_name("audit.json")
        hashes[str(a)]=digest(a)
        hashes[str(p)]=digest(p)
        assert hashes[str(p)]==json.loads(a.read_bytes())["sha"][p.name]
        with p.open() as f:
            return list(csv.DictReader(f))
    data={}
    for row in get(folder+"/cases.csv"):
        pid,role=row["pair_id"],row["role"]
        key=row["model"],row["arm"],row["menu"],pid,role
        assert key not in data and row["arm"] in ARMS
        ref=original[(key[0],"SS",*key[2:])]
        assert all(row[k]==ref[k] for k in (*j8.CELL,"truth","menu_pair_id","question_id","truth_letter"))
        assert int(row["correct"])==int(row["actual"]==row["truth"])
        scores=np.asarray([float(row["logp_"+k]) for k in j8.CODES])
        assert np.isfinite(scores).all() and abs(np.exp(scores).sum()-1)<1.e-5
        idx=j8.CODES.index(row["code"])
        assert int(row["rank1"])==int(scores[idx]>np.max(np.delete(scores,idx)))
        if row["arm"]=="111":
            for t in (*j8.READ,"letter","forced","library","gate"):
                assert row[t]==ref[t],(key,t,row[t],ref[t])
            assert np.array_equal(ref["p"],scores)
        data[key]=dict(row,p=scores)
    assert len(data)==23040
    edges=j8.graph(items,by,j8.binary_filter(root,hashes))
    successors={a:b for g in by.values() for a,b in zip(g,g[1:]+g[:1])}
    for edge in edges:
        i,k=edge["left"],edge["right"]
        edge["independent"]=int(successors[i]!=k and successors[k]!=i)
    assert sum(e["independent"] for e in edges)==123
    baseline={(r["model"],r["menu"],r["metric"]):r for r in get("label-stats/main.csv")
              if r["subset"]=="all" and r["arm"]=="SS"}
    return data,items,edges,hashes,baseline


def ordinals(data,edges,model,arm):
    """Count crossings against six other classes, never the other target class."""
    matrices=[]
    for e in edges:
        labels=(e["A"],e["B"])
        idx=[j8.CODES.index(k) for k in (*labels,*(k for k in j8.CODES if k not in labels))]
        block=np.stack([data[model,arm,m,e[side],r]["p"][idx]
                        for r in j8.ROLE for m in j8.MENU for side in ("left","right")])
        matrices.append(block.reshape(2,2,2,8))
    arrays=np.stack(matrices)
    criteria={}
    for key,eps in (("flip",0.),("flip125",.125)):
        counts=k4.flips(arrays,eps)[3]
        passed=np.all(counts["gain"]>counts["loss"],axis=-1)
        assert passed.shape==(len(edges),2,2)
        for idx,menu in enumerate(j8.MENU):
            criteria[menu,key]=passed[:,0,idx]
            criteria[menu,key+"_N"]=passed[:,1,idx]
    return criteria


def edge_values(data,edges,model,arm):
    ords=ordinals(data,edges,model,arm)
    single={}
    for menu in j8.MENU:
        events=j8.evaluate(data,edges,model,arm,menu)
        single[menu]={k:np.asarray([z[k] for z in events],float) for k in j8.TESTS}
        single[menu].update({key:values.astype(float) for (m,key),values in ords.items() if menu==m})
    single["joint"]={k:np.minimum(single["base"][k],single["shift"][k]) for k in single["base"]}
    for d in single.values():
        d["both_minus_normal"]=d["both"]-d["normal_both"]
        for k in ("flip","flip125"):
            d[k+"_minus_normal"]=d[k]-d[k+"_N"]
        assert set(d)==set(METRICS)
    return {m:np.stack([d[k] for k in METRICS],1) for m,d in single.items()}


def image_values(data,ids,model,arm,role):
    raw={}
    for menu in j8.MENU:
        rows=[data[model,arm,menu,pid,role] for pid in ids]
        raw[menu]=np.asarray([[int(r["actual"] in j8.CODES) if k=="concrete" else int(r[k])
                               for k in READOUTS] for r in rows],float)
    raw["joint"]=np.minimum(raw["base"],raw["shift"])
    return raw


def effects(levels):
    return {**factorial(levels),**interactions(levels)}


def cluster_value(x,inv,weights,products):
    return np.stack([np.bincount(inv,weights*col,minlength=len(products)) for col in x.T],axis=1)


def switches():
    for a in ARMS:
        for j,g in enumerate(GROUPS):
            if a[j]=="0":
                b=a[:j]+"1"+a[j+1:]
                yield g,a,b


def compare(values,active,context,metrics,products,inv,weight,out,baseline=None):
    """All values have a row per case. Shared cluster draws across model/arm."""
    assert active.dtype==bool and int(active.sum())==len(inv)==len(weight)
    draws=bootstrap(len(products),4000,42)
    model_values={m:{a:values[m,a][active] for a in ARMS} for m in j8.MODELS}
    model_values["ad-qwen"]={a:model_values["ad"][a]-model_values["qwen"][a] for a in ARMS}
    n=len(inv)
    for model,blocks in model_values.items():
        clusters={arm:cluster_value(x,inv,weight,products) for arm,x in blocks.items()}
        base=dict(**context,model=model,n=n,products=len(products))
        for arm,x in clusters.items():
            for j,k in enumerate(metrics):
                val=dict(**base,arm=arm,metric=k,count=int(blocks[arm][:,j].sum()),weighted=float(x[:,j].mean()))
                if baseline and arm=="111" and model in j8.MODELS and k in j8.TESTS:
                    old=baseline[model,context["menu"],k]
                    assert val["count"]==int(old["count"]) and val["n"]==int(old["n"])
                    assert abs(val["weighted"]-float(old["weighted"]))<1.e-12
                out["main"].append(val)
        if model in j8.MODELS and context["menu"]=="joint" and context["subset"]=="all":
            for group,a,b in switches():
                for i,k in enumerate(metrics):
                    if k.endswith("minus_normal"):
                        continue
                    x,y=blocks[b][:,i],blocks[a][:,i]
                    out["transitions"].append(dict(**base,group=group,metric=k,before=a,after=b,
                        original=int(y.sum()),proposed=int(x.sum()),gained=int((x>y).sum()),lost=int((x<y).sum())))
        factor=effects(clusters)
        for name,diff in factor.items():
            if context["menu"]!="joint" and name not in GROUPS:
                continue
            if context["subset"]!="all" and name not in (*GROUPS,"menu_only","menu_drop","all"):
                continue
            sample=draws@diff/len(products)
            low,high=np.quantile(sample[1:],[.025,.975],axis=0)
            for i,k in enumerate(metrics):
                if context["subset"]!="all" and k not in PRINCIPAL:
                    continue
                out["effects"].append(dict(**base,contrast=name,metric=k,value=float(sample[0,i]),
                   lo=float(low[i]),hi=float(high[i]),positive=int(np.sum(diff[:,i]>1e-12)),
                   negative=int(np.sum(diff[:,i]< -1e-12))))
                if context["menu"]=="joint" and context["subset"]=="all" and name in (
                        *GROUPS,"all","menu_only","menu_drop") and k in (TARGET,"both","flip_minus_normal"):
                    for t,v in zip(products,diff[:,i],strict=True):
                        out["products"].append(dict(**base,contrast=name,metric=k,product=t,value=float(v)))


def summarize(data,items,edges,baseline):
    result={k:[] for k in ("main","effects","products","transitions","cases")}
    vectors={(m,a):edge_values(data,edges,m,a) for m in j8.MODELS for a in ARMS}
    for (m,a),tableau in vectors.items():
        for edge,row in zip(edges,tableau["joint"],strict=True):
            result["cases"].append(dict(model=m,arm=a,**edge,**dict(zip(METRICS,row))))
    for name in ("all","no_QS","independent","equal_bin","both_yes"):
        take=np.asarray([name=="all" or e[name] for e in edges],dtype=bool)
        products,inv,w=j8.get_weights([e for i,e in enumerate(edges) if take[i]])
        for menu in MENUS if name=="all" else ("joint",):
            context=dict(role="edge",subset=name,menu=menu)
            selected={k:group[menu] for k,group in vectors.items()}
            compare(selected,take,context,METRICS,products,inv,w,result,baseline if name=="all" else None)
    ids=sorted(items)
    products,inv=np.unique([items[k]["product"] for k in ids],return_inverse=True)
    assert len(products)==18 and (np.bincount(inv)==20).all()
    weights=np.full(len(inv),1./20)
    for role in j8.ROLE:
        images={(m,a):image_values(data,ids,m,a,role) for m in j8.MODELS for a in ARMS}
        for menu in MENUS:
            context=dict(role=role,subset="all",menu=menu)
            selected={k:group[menu] for k,group in images.items()}
            compare(selected,np.ones(len(inv),bool),context,READOUTS,products,inv,weights,result)
    return result


def run(root,out):
    assert not out.exists()
    data,items,edges,inputs,baseline=read(root,"text-source")
    tables=summarize(data,items,edges,baseline)
    out.mkdir(exist_ok=False,parents=True)
    sha={}
    for name,rows in tables.items():
        p=out/(name+".csv")
        table(p,rows)
        sha[p.name]=digest(p)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),source=str(root),
        inputs=inputs,sha=sha,controls=2*3*len(j8.TESTS),
        modules={str(p):digest(p) for p in (__file__,j8.__file__,k4.__file__)},
        primary="all edge joint menu corrected_both ad-qwen",seed=42,draws=4000,
        definition="Bit 1/2/3 stem/menu/tail source. A switch replaces donor with real image on that "
        "group. Single group name is its marginal over 4 backgrounds. only compares 000 to one group. "
        "drop equals 111 minus the arm lacking it. Multi-group terms are differences of differences.",
        interpretation="J8 within-group responses, joint requires both menus. Image accuracy fields are "
        "readout relative to the original label, including counterfactual inputs. N rank1 is relative to "
        "the paired defect label. Positive and negative gains are with the original label, "
        "not expected truth of a mixed input. K4 flip uses six competitors, both directions net positive "
        "in each menu, N as placebo. independent excludes pairs sharing an endpoint and any donor.",
        weighting="Unchanged J8 product, then camera, then image, then incident edges, paired whole product "
                  "bootstrap. Controls check SS count, N, weighted mean. Multiple comparisons exploratory."))
    print(out,{k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    run(args.root.resolve(),args.out.resolve())
