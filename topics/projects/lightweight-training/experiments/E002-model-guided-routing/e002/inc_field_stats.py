"""S4. Change the source of outer windows entering early and late global visual attention.

Mixed inputs have no natural ground truth. 'correct' means the response agrees
with the original item's label, including for normal counterfactuals. Product
intervals are paired across arms. Menus, cameras and incident edges follow J8.
"""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_label_stats as j8, inc_text_estimate as k7, inc_ordinal as k4
from .config import digest
from .inc_account import table
from .inc_stats import bootstrap
from .runlog import write_json


ARMS=("00","01","10","11")
DESIGNS=(("own","next"),("own","prev"),("matched","next"))
EDGE=("corrected_both","both","normal_both","flip_minus_normal","flip","flip_N",
      "flip125_minus_normal","both_rank1","both_correct","separate","specific_lift")
EFFECTS={"late":("10","11"),"early":("01","11"),"joint":("00","11"),
         "late_no_early":("00","01"),"early_no_late":("00","10")}


def effects(levels):
    assert set(levels)==set(ARMS)
    result={k:levels[b]-levels[a] for k,(a,b) in EFFECTS.items()}
    result["interaction"]=result["late"]-result["late_no_early"]
    assert np.allclose(result["interaction"],result["early"]-result["early_no_late"])
    assert np.allclose(result["late"]+result["early_no_late"],result["joint"])
    return result


def flags(items,design,edges,by):
    info={p:dict(all=True,window_full=bool(int(design[p]["window_full"])),
                 window_partial=not int(design[p]["window_full"]),
                 cell_full=bool(int(design[p]["coverage_full"])),no_QS=d["code"]!="QS")
          for p,d in items.items()}
    assert sum(z["window_full"] for z in info.values())==281
    assert sum(z["cell_full"] for z in info.values())==81
    assert all(not z["cell_full"] or z["window_full"] for z in info.values())
    succ={i:g[(j+1)%4] for g in by.values() for j,i in enumerate(g)}
    for e in edges:
        i,k=e["left"],e["right"]
        for t in ("all","window_full","cell_full","no_QS"):
            val=int(info[i][t] and info[k][t])
            assert e.setdefault(t,val)==val
        e["window_any_partial"]=1-e["window_full"]
        e["independent"]=int(succ[i]!=k and succ[k]!=i)
    assert sum(e["independent"] for e in edges)==123
    return info


def index(cases,original):
    keys={}
    for z in cases:
        route,d=z["route"],z["direction"]
        pid,role,menu,model=z["pair_id"],z["role"],z["menu"],z["model"]
        arm=z["arm"]
        assert (route,d) in DESIGNS and (route=="own" or role=="N")
        assert arm in ARMS
        ref=original[model,"SS",menu,pid,role]
        assert all(z[k]==ref[k] for k in (*j8.CELL,"truth","menu_pair_id","question_id","truth_letter"))
        scores=np.asarray([float(z["logp_"+k]) for k in j8.CODES])
        assert np.isfinite(scores).all() and abs(np.exp(scores).sum()-1)<1e-5
        z=dict(z,correct=str(int(z["actual"]==z["truth"])),p=scores)
        i=j8.CODES.index(z["code"])
        assert int(z["rank1"])==int(scores[i]>np.max(np.delete(scores,i)))
        if arm=="11" and route=="own":
            assert all(z[t]==ref[t] for t in (*j8.READ,"letter","forced","library","gate"))
            assert np.array_equal(scores,ref["p"])
        key=route,d,model,arm,menu,pid,role
        assert key not in keys
        keys[key]=z
    assert len(keys)==28800
    return keys


def load(root):
    original,items,by,hashes=j8.load(root)
    edges=j8.graph(items,by,j8.binary_filter(root,hashes))
    def get(name):
        f=root/"summary"/name
        a=f.with_name("audit.json")
        hashes[str(a)]=digest(a)
        hashes[str(f)]=digest(f)
        assert hashes[str(f)]==json.loads(a.read_bytes())["sha"][f.name]
        with f.open() as stream:
            return list(csv.DictReader(stream))
    design={z["pair_id"]:z for z in get("field/design.csv") if z["role"]=="V" and z["route"]=="own"}
    assert design.keys()==items.keys()
    info=flags(items,design,edges,by)
    cases=index(get("field/cases.csv"),original)
    baseline={(z["model"],z["menu"],z["metric"]):z for z in get("label-stats/main.csv")
              if z["subset"]=="all" and z["arm"]=="SS"}
    return cases,items,info,edges,baseline,hashes


def collect(keys,items,route,d):
    by={}
    for key in product(j8.MODELS,ARMS,j8.MENU,sorted(items),j8.ROLE):
        t="own" if key[-1]=="V" else route
        by[key]=keys[(t,d,*key)]
    return by


def select_edges(edges,subset):
    pick=np.asarray([bool(e[subset]) for e in edges])
    products,inv,w=j8.get_weights([z for z,t in zip(edges,pick,strict=True) if t])
    return pick,products,inv,w


def select_items(items,info,subset):
    ids=sorted(items)
    pick=np.asarray([info[i][subset] for i in ids],dtype=bool)
    products,inv=np.unique([items[i]["product"] for i in ids if info[i][subset]],return_inverse=True)
    return pick,products,inv,1./np.bincount(inv)[inv]


def compare(vectors,metrics,selected,ctx,out,baseline=None):
    pick,products,inv,weights=selected
    assert pick.sum()==len(weights)==len(inv) and len(products)>1
    draws=bootstrap(len(products),4000,42)
    values={m:{a:vectors[m,a][pick] for a in ARMS} for m in j8.MODELS}
    values["ad-qwen"]={a:values["ad"][a]-values["qwen"][a] for a in ARMS}
    detailed=ctx["subset"]=="all" and ctx["menu"]=="joint"
    for model,blocks in values.items():
        base=dict(**ctx,model=model,n=len(inv),products=len(products))
        series={a:k7.cluster_value(x,inv,weights,products) for a,x in blocks.items()}
        for a,x in series.items():
            for i,k in enumerate(metrics):
                val=dict(**base,arm=a,metric=k,count=int(blocks[a][:,i].sum()),weighted=float(x[:,i].mean()))
                if baseline and model in j8.MODELS and a=="11" and k in j8.TESTS:
                    z=baseline[model,ctx["menu"],k]
                    assert val["count"]==int(z["count"]) and abs(val["weighted"]-float(z["weighted"]))<1e-12
                out["main"].append(val)
        if detailed and model in j8.MODELS:
            for contrast,(a,b) in EFFECTS.items():
                x,y=blocks[a],blocks[b]
                for i,k in enumerate(metrics):
                    if k.endswith("minus_normal"):
                        continue
                    original=int(x[:,i].sum())
                    proposed=int(y[:,i].sum())
                    gained=int((y[:,i]>x[:,i]).sum())
                    lost=int((y[:,i]<x[:,i]).sum())
                    assert proposed-original==gained-lost
                    out["flips"].append(dict(**base,contrast=contrast,metric=k,before=a,after=b,
                        original=original,proposed=proposed,gained=gained,lost=lost))
        for name,diff in effects(series).items():
            sample=draws@diff/len(products)
            lo,hi=np.quantile(sample[1:],[.025,.975],axis=0)
            for i,k in enumerate(metrics):
                out["effects"].append(dict(**base,contrast=name,metric=k,
                    value=sample[0,i],lo=lo[i],hi=hi[i],positive=int((diff[:,i]>1e-12).sum()),
                    negative=int((diff[:,i]<-1e-12).sum())))
                if detailed and k in ("corrected_both","flip_minus_normal","correct","rank1"):
                    for t,v in zip(products,diff[:,i],strict=True):
                        out["products"].append(dict(**base,contrast=name,metric=k,product=t,value=v))

def summarize(keys,items,info,edges,baseline):
    out={k:[] for k in ("main","effects","flips","products","edges","images")}
    emask=[k7.METRICS.index(k) for k in EDGE]
    for route,d in DESIGNS:
        data=collect(keys,items,route,d)
        ctx=dict(route=route,direction=d)
        vectors={(m,a):k7.edge_values(data,edges,m,a) for m in j8.MODELS for a in ARMS}
        for (m,a),v in vectors.items():
            for e,row in zip(edges,v["joint"],strict=True):
                out["edges"].append(dict(**ctx,model=m,arm=a,**e,**dict(zip(EDGE,row[emask],strict=True))))
        for subset in ("all","independent","window_full","window_any_partial","no_QS","equal_bin","both_yes"):
            selection=select_edges(edges,subset)
            for menu in k7.MENUS if subset=="all" else ("joint",):
                context=dict(**ctx,role="edge",subset=subset,menu=menu)
                mats={k:v[menu][:,emask] for k,v in vectors.items()}
                verify=baseline if subset=="all" and route=="own" else None
                compare(mats,EDGE,selection,context,out,verify)
        for role in j8.ROLE:
            if role=="V" and route=="matched":
                continue
            ids=sorted(items)
            images={(m,a):k7.image_values(data,ids,m,a,role) for m in j8.MODELS for a in ARMS}
            for (m,a),v in images.items():
                for pid,row in zip(ids,v["joint"],strict=True):
                    x=data[m,a,"base",pid,role]
                    out["images"].append(dict(**ctx,model=m,arm=a,role=role,**items[pid],
                        windows=x["windows"],window_full=info[pid]["window_full"],
                        cell_full=info[pid]["cell_full"],angle=x["angle"],l2=x["l2"],changed=x["changed"],
                        **dict(zip(k7.READOUTS,row,strict=True))))
            for subset in ("all","window_full","cell_full","window_partial","no_QS"):
                selection=select_items(items,info,subset)
                for menu in k7.MENUS if subset=="all" else ("joint",):
                    context=dict(**ctx,role=role,subset=subset,menu=menu)
                    mats={k:v[menu] for k,v in images.items()}
                    compare(mats,k7.READOUTS,selection,context,out)
    assert len(out["edges"])==3*2*4*355 and len(out["images"])==5*2*4*360
    return out


def run(root,out):
    assert not out.exists()
    keys,items,info,edges,baseline,hashes=load(root)
    results=summarize(keys,items,info,edges,baseline)
    out.mkdir(exist_ok=False,parents=True)
    sha={}
    for k,v in results.items():
        path=out/f"{k}.csv"
        table(path,v)
        sha[path.name]=digest(path)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),source=str(root),
        inputs=hashes,sha=sha,modules={str(p):digest(p) for p in (__file__,j8.__file__,k7.__file__,k4.__file__)},
        primary="own, joint, all edges, late = 11-10, corrected_both. next and prev normals separately",
        weighting="J8 products, cameras, endpoints, incident edges. Individual images use product then image. "
            "Subsets use products present. Paired product bootstrap within each contrast.",
        definitions="Early 1 reads original outer states after blocks 7,15,23 and late 1 after 31. "
            "Zero reads independent normal outer states. 00 uses normal outer states four times. "
            "matched puts normal receiver at the paired abnormal receiver's selected cells. "
            "Item coverage subsets are defined by V. independent excludes donor/endpoint overlap. "
            "Joint image events are intersections across menus, including invalid/tie events. "
            "Image 'correct' counts agreements with original recipients' labels, not counterfactual accuracy.",
        effects=EFFECTS,interaction="late - late_no_early",draws=4000,seed=42))
    print(out,{k:len(v) for k,v in results.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
