"""Validate physical padded paths, prior S5 reuse and matched score tables."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from . import inc_crop_check as old, inc_pad as pad, inc_cascade_check as c
from . import inc_score as score, inc_crop_stats as evals, inc_stats
from .cohort import view_key,Sample
from .config import digest
from .inc_account import table,verify_source
from .inc_fuse import sha,read
from .runlog import tensor_digest,write_json

ROUTE=pad.ROUTE
MODES=pad.crop.ARMS


def check_one(root,z,item,binary,manifest,hashes,proof,earlier,first):
    s,v=z["support"],z["view_id"]
    p=root/"cache"/("features" if s=="R1" else "features-r2")/"qwen"/(view_key(v)+".pt")
    assert digest(p)==proof[str(p)]==binary["selection"]["source_hash"]
    hashes[str(p)]=proof[str(p)]
    raw=torch.load(p,weights_only=True,map_location="cpu")
    assert raw["manifest"]==manifest and raw["support_view_id"]==z["support_view"]
    assert raw["image"]==item["image_sha256"] and all(raw[k]==z[k] for k in ("image","view_id","support","pixels_sha256"))
    assert raw["ref_z"]==z["ref"]["z"] and tensor_digest(raw["z"])==z["feature_hashes"]["z"]
    assert z["prefix"]["traces"]==dict(prefix=[2304]*24)
    for layer in (16,24):
        assert z["feature_hashes"]["h"+str(layer)]==z["prefix"]["hashes"]["h"+str(layer)]
        j=c.TAPS.index(layer)
        for k in pad.crop.TAGS:
            assert tensor_digest(raw[k][j])==z["layers"][str(layer)][k]
        for k,val in (("g",1-raw["top5_cos"][j,:,0]),("h",raw["dev"][j])):
            x=val.numpy().astype(float)
            top=np.argsort(-x,kind="stable")[:4]
            q=[("upper-left","upper-right","lower-left","lower-right")[2*(v//24>=12)+(v%24>=12)] for v in top]
            assert z["geometry"][k+str(layer)]==dict(cells=top.tolist(),score=x[top].mean(),quadrant=max(q,key=q.count))
    votes=[z["geometry"][k]["quadrant"] for k in c.ORDER]
    assert z["vote"]==max(votes,key=votes.count)
    assert list(z["layouts"])==[ROUTE]
    d=z["layouts"][ROUTE]
    check,t,ids=d["check"],d["tail"],d["cells"]
    base=binary["selection"]
    assert d["anchors"]==base["ref_anchors"] and len(d["anchors"])==16
    assert ids==base["query_cells"]==t["cells"] and sorted(set(ids))==ids and len(ids)==12
    windows,pos=old.layout(ids)
    n,h=len(windows),64*len(windows)
    assert t["windows"]==windows and 1<=n==t["n_windows"]<=12
    assert all(t["hashes"][k]==x for k,x in pos.items())
    assert t["hashes"]["support_h31"]==z["ref"]["h31"]
    assert t["filler"]==first and t["padded"]==768-h
    assert t["traces"]==dict(local=[768]*7,filler=[768]*7 if first else [],sparse=[h,h],support=[2304]*2)
    assert check["traces"]==dict(all_local=[2304]*7,all=[2304]*2,control=[2304]*2)
    for key in ("h16","h24","all_h31","all_z"):
        assert check[key]["max_abs"]==check[key]["changed"]==check[key]["changed_rows"]==0
    for key in ("h31","z"):
        assert check["hashes"]["full_"+key]==check["hashes"]["all_"+key]==z["feature_hashes"][key]
    cost=dict(windows=n,padded_windows=12-n,extra_patches=7*(768-h),local=7*768,
              sparse_tokens=24*2304+7*768+h,support_tokens=25*2304+7*768,
              sparse_merger=h,support_merger=2304)
    for tag in ("h31","control","sparse","support","sparse_vs_control","support_vs_control"):
        delta=check[tag]
        assert delta["total"]==(h*1280 if tag=="h31" else 12*3584)
        assert 0<=delta["changed"]<=delta["total"] and np.isfinite(delta["max_abs"])
        cost.update({tag+"_"+k:v for k,v in delta.items()})
    assert check["support_outer_h31"]["changed_rows"]==2304-h
    rows=d["rows"]
    assert rows["original"]==base["row_hashes"] and set(rows)==set(MODES)
    assert d["same"]==pad.origin(rows,earlier)
    for a,b in rows.items():
        assert b[:2]==rows["original"][:2] and b[3]==pos["cells"]
        assert b[2]==(t["hashes"][a] if a in ("sparse","support") else
                      check["hashes"]["baseline" if a=="original" else "control"])
    if earlier:
        assert earlier["rows"]["original"]==rows["original"]
        assert all(earlier["tail"]["hashes"][k]==t["hashes"][k] for k in
                   ("cells","rows","selected","support_h31","cos","sin"))
        cost["prior_h31"]=earlier["check"]["h31"]["changed"]
        cost["prior_control"]=earlier["check"]["control"]["changed"]
        if not earlier["check"]["h31"]["changed"] and not check["h31"]["changed"]:
            assert earlier["rows"]==rows
    return cost


def process(root,wave):
    src=root/"dataset"
    hashes={}
    pairs,groups,manifest=c.cohort(src/"data",hashes)
    assert len(groups)==2*len(pairs)
    sample=Sample(src)
    assert sample.manifest_sha256==manifest
    qs=sample.by_question
    spec=c.load(root/"config"/(wave+".queue.json"),hashes)
    snap=verify_source(root,wave,spec)
    hashes[str(root/f"provenance/{wave}/source.tar.gz")]=snap["tar_sha256"]
    parents=old.bases(root,qs,manifest,hashes)
    cache,earlier,histories={},{},{}
    for s,base in zip(c.SUPPORTS,("direct","direct2"),strict=True):
        cert=c.load(root/f"summary/{base}/audit.json",hashes)
        assert cert["support"]==s and cert["manifest"]==manifest
        cache[s]=cert["hashes"]
        histories[s]={}
        earlier[s]=pad.history(root,manifest,s,histories[s])
        hashes.update(histories[s])
    prior={}
    if manifest==pad.X_MANIFEST:
        sig,cnt,anc,_,prior,*_=old.process(root,"crop01")
        meta=c.load(root/"summary/crop/audit.json",hashes)
        assert sig==manifest and meta["counts"]==cnt
        assert all(meta["inputs"][k]==v for k,v in anc.items())
    costs=[]
    seen=set()
    refs={}
    preds=defaultdict(dict)
    cells={}
    counts=Counter()
    g={}
    for folder,part,s,files,cmd in c.jobs(root,wave,manifest,hashes,"e002.inc_pad"):
        f=folder/"provenance/pad.json"
        meta=c.load(f,hashes)
        assert meta==pad.provenance(root,sample,s,folder/"pairs.json",histories[s])
        for name,key in (("inc_pad","module"),("inc_window_tail","tail"),("inc_crop","crop")):
            assert files["e002/"+name+".py"]==meta[key]
        last=json.loads(read(folder/"logs/timing.jsonl",hashes).splitlines()[-1])
        raw=read(folder/"answers/pad.jsonl",hashes)
        cert=read(folder/"provenance/items.jsonl",hashes)
        assert last["name"]=="inc-pad" and last["status"]=="passed" and last["event"]=="end"
        assert last["notes"]==dict(sha=sha(raw),certificates=sha(cert),rows=len(raw.splitlines()))
        actual={}
        for row in map(json.loads,raw.splitlines()):
            key=tuple(row["key"])
            assert key==(ROUTE,row["mode"],row["question_id"]) and key not in actual
            assert row["fingerprint"]==hashes[str(f)] and row["support"]==s
            actual[key]=row
        cnt=Counter()
        for z in map(json.loads,cert.splitlines()):
            pid,v=z["pair_id"],z["view_id"]
            assert z["key"]==[v] and z["status"]=="passed" and z["fingerprint"]==hashes[str(f)]
            assert pid in part and z["support"]==s and v==pairs[pid][z["role"]]["view_id"]
            assert pairs[pid]["support"][s]==z["support_view"]
            assert refs.setdefault((s,z["support_view"]),z["ref"])==z["ref"]
            assert (s,v) not in seen
            seen.add((s,v))
            d=z["layouts"][ROUTE]
            metrics=check_one(root,z,sample.items[v],parents[s,ROUTE,v+"::binary"],manifest,
                              hashes,cache[s],earlier[s].get(v),pid==part[0])
            costs.append(dict(support=s,role=z["role"],pair_id=pid,product=pairs[pid]["product"],**metrics))
            cells[s,v]=d["cells"]
            g[s,pid,c.SIDES[z["role"]]]=z["geometry"]["g16"]["score"]
            for q in sample.questions_of(v):
                key=q["question_id"]
                hist=parents[s,ROUTE,key]
                inputs={"original":score.join(hist,q)}
                for a in MODES:
                    k=old.name(s,ROUTE,a)
                    alias=d["same"][a]
                    if alias==a and (a!="original" or pid==part[0]):
                        row=actual.pop((ROUTE,a,key))
                        inputs[a]=old.validate_answer(row,hist,q,d)
                        cnt["answers"]+=1
                        cnt["replays"]+=int(a=="original")
                    else:
                        if alias.startswith("prior-"):
                            mode=alias[len("prior-"):]
                            assert d["rows"][a]==earlier[s][v]["rows"][mode]
                            inputs[a]=prior[old.name(s,ROUTE,mode)][key]
                            cnt["s5"]+=1
                        else:
                            assert d["rows"][a]==d["rows"][alias]
                            inputs[a]=inputs[alias]
                        cnt["reuse"]+=1
                    assert key not in preds[k]
                    preds[k][key]=dict(inputs[a],budget=(16,12))
        assert not actual and all(last["counts"].get(k,0)==cnt[k] for k in ("reuse","answers","replays"))
        assert last["counts"]["prefixes"]==2*len(part)==last["counts"]["full_audits"]
        counts.update(cnt)
    assert len(seen)==4*len(pairs) and len(costs)==len(seen)
    assert len(preds)==len(c.SUPPORTS)*len(MODES)
    assert all(d.keys()==qs.keys() for d in preds.values())
    return manifest,dict(counts),hashes,costs,preds,pairs,sample.items,cells,g


def report(root,wave,out):
    assert __debug__ and not out.exists() and out.parent==root/"summary"
    manifest,counts,hashes,costs,preds,pairs,items,cells,g=process(root,wave)
    totals=defaultdict(list)
    totals["cost"]=costs
    before={x["arm"]:x for x in c.rows(root/"summary/short",manifest,hashes,"main.csv")}
    geo={}
    for z in c.rows(root/"summary/geom-fuse",manifest,hashes):
        if z["arm"]==ROUTE and z["method"] in ("m","m+g16") and z["policy"]=="batch":
            k=z["support"],ROUTE,z["method"],z["pair_id"]
            assert k not in geo
            geo[k]=z
    assert len(geo)==4*len(pairs)
    data={}
    for s in c.SUPPORTS:
        cs={v:b for (support,v),b in cells.items() if support==s}
        names=[old.name(s,ROUTE,k) for k in MODES]
        base=names[0]
        for a in names:
            summary,each,products=score.metrics(a,preds[a],pairs,items,cs)
            totals["scores"].append(summary)
            totals["products"].extend(products)
            if a==base:
                for metric in ("within_auc","hits","fp","V_type","V_location","N_type","V_joint","pair_wins"):
                    assert np.isclose(summary[metric],float(before[a][metric]))
                ref=each
            else:
                for event in score.compare(ref,each):
                    totals["changes"].append(dict(reference=base,arm=a,**event))
            cases={i:dict(**z,batch=pairs[i]["batch"],g_v=g[s,i,"v"],g_n=g[s,i,"n"]) for i,z in each.items()}
            totals["cases"].extend(cases.values())
            data[a]=cases
    # Use the same numerical inputs as the CSV-based S5 code.
    for n in ("cases","cost","scores","products","changes"):
        assert totals[n]
    out.mkdir(exist_ok=False)
    for n in ("cases","cost","scores","products","changes"):
        table(out/(n+".csv"),totals[n])
    data=defaultdict(dict)
    with (out/"cases.csv").open() as f:
        for z in csv.DictReader(f):
            assert z["pair_id"] not in data[z["arm"]]
            data[z["arm"]][z["pair_id"]]=z
    for s in c.SUPPORTS:
        names=[old.name(s,ROUTE,k) for k in MODES]
        point=inc_stats.estimate({k:data[k] for k in names},[names[0]],4000,42,
                                 batches={i:p["batch"] for i,p in pairs.items()})
        totals["paired"].extend(point)
        ci={(x["arm"],x["metric"]):x for x in point if not x["reference"]}
        evals.events(data,s,ROUTE,geo,ci,totals["main"],totals["flips"],totals["decisions"])
    for n in ("main","decisions","flips","paired"):
        table(out/(n+".csv"),totals[n])
    for s in c.SUPPORTS:
        x=[z for z in costs if z["support"]==s]
        for k in ("h31","control","support","sparse"):
            changed=[z[k+"_changed"] for z in x]
            totals["drift"].append(dict(support=s,stage=k,n=len(x),any=sum(bool(t) for t in changed),
                  maximum=max(z[k+"_max_abs"] for z in x),changed=sum(changed),
                  total=sum(z[k+"_total"] for z in x),mean_windows=np.mean([z["windows"] for z in x]),
                  mean_pad=np.mean([z["padded_windows"] for z in x]),
                  mean_tokens=np.mean([z[k+"_tokens"] for z in x]) if k in ("sparse","support") else ""))
    table(out/"drift.csv",totals["drift"])
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=manifest,stage=wave,inputs=hashes,
        counts=counts,sha={p.name:digest(p) for p in sorted(out.glob("*.csv"))},
        module=digest(__file__),scorer=digest(score.__file__),n=len(pairs),seed=42,draws=4000,
        scope="Exactness tested on individual inputs, not guaranteed across hardware or kernels. "
              "Fixed and batch thresholds use S5 batch-wise other-product calibration. "
              "Time excludes all diagnostic passes only in separately scoped timing measurements."))
    print(out,{k:len(v) for k,v in totals.items()},counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",default="pad01")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    report(args.root.resolve(strict=True),args.stage,args.out.resolve())
