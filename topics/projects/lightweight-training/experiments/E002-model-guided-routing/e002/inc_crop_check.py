"""Verify S5 against native answers, established taps, and an independent window map."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from . import inc_crop as w, inc_cascade_check as c, inc_score as score, inc_window_tail as tail
from .cohort import view_key
from .config import digest
from .inc_account import table
from .inc_native import same
from .inc_fuse import read,sha
from .runlog import tensor_digest,write_json


def bases(root,questions,manifest,hashes):
    """Keep joint anchors and provenance of actual prompts on both supports."""
    audit=c.load(root/"summary/short/audit.json",hashes)
    assert audit["manifest"]==manifest and Path(audit["source"])==root/"dataset"
    data={}
    for name,record in audit["shards"].items():
        path=Path(name)
        assert path.resolve().is_relative_to(root/"work")
        hashes[name]=digest(path)
        assert hashes[name]==record["sha256"]
        for line in path.open("rb"):
            z=json.loads(line)
            a=z["arm"]
            if a not in w.ROUTES:
                continue
            s,key=z["support"],z["question_id"]
            assert z["variant"]==("base" if s=="R1" else "r2")
            assert (s,a,key) not in data and len(z["selection"]["row_hashes"])==4
            score.join(z,questions[key])
            data[s,a,key]=z
    assert len(data)==len(w.ROUTES)*len(questions)*len(w.SUPPORTS)
    return data


def layout(cells):
    ids=sorted({(i//96)*6+(i%24)//4 for i in cells})
    idx=[p for t in ids for p in range(64*t,64*(t+1))]
    addr=[ids.index((i//96)*6+(i%24)//4)*16+4*((i//24)%4)+i%4 for i in cells]
    # Lists of int64 entries in physical cell, full patch, and compact merger coordinates.
    return ids,{k:tensor_digest(torch.tensor(x,dtype=torch.long))
                for k,x in (("cells",cells),("rows",idx),("selected",addr))}


def verify_layout(proof,z,route,old):
    t,check,cells=proof["tail"],proof["check"],proof["cells"]
    original=old["selection"]
    assert original["query_cells"]==cells==t["cells"]
    assert original["ref_anchors"]==proof["anchors"]
    nw,k=w.ROUTES[route]
    assert len(cells)==k and cells==sorted(set(cells)) and len(proof["anchors"])==nw*nw
    ids,expected=layout(cells)
    assert t["windows"]==ids and t["n_windows"]==len(ids)<36
    assert all(t["hashes"][tag]==h for tag,h in expected.items())
    assert t["hashes"]["support_h31"]==z["ref"]["h31"]
    assert check["hashes"]["full_z"]==check["hashes"]["all_z"]==z["feature_hashes"]["z"]
    assert check["hashes"]["full_h31"]==z["feature_hashes"]["h31"]
    h=64*len(ids)
    assert t["traces"]=={"local":[h]*7,"sparse":[h,h],"support":[2304,2304]}
    assert check["traces"]=={"control":[2304,2304],"all_local":[2304]*7,"all":[2304,2304]}
    for stage in ("h16","h24","all_h31","all_z"):
        assert check[stage]["max_abs"]==check[stage]["changed"]==check[stage]["changed_rows"]==0
    rows=proof["rows"]
    assert rows["original"]==original["row_hashes"]
    for i,arm in enumerate(w.ARMS):
        r=rows[arm]
        assert r[:2]==rows["original"][:2] and r[3]==rows["original"][3]==expected["cells"]
        if arm in ("sparse","support"):
            assert r[2]==t["hashes"][arm]
        else:
            assert r[2]==check["hashes"]["baseline" if arm=="original" else arm]
        assert proof["same"][arm]==next(a for a in w.ARMS[:i+1] if rows[a]==r)
    assert check["hashes"]["all_h31"]==check["hashes"]["full_h31"]
    assert check["support_outer_h31"]["changed_rows"]==2304-h
    cost=dict(windows=len(ids),prefix=24*2304,local=h*7,global_sparse=h,global_support=2304,merger_sparse=h,merger_support=2304)
    for stage in ("h31","control","sparse","support","sparse_vs_control","support_vs_control"):
        metrics=check[stage]
        assert metrics["total"]==(h*1280 if stage=="h31" else k*3584)
        assert 0<=metrics["changed"]<=metrics["total"] and np.isfinite(metrics["max_abs"])
        cost.update({stage+"_"+tag:metrics[tag] for tag in ("changed","total","changed_rows","max_abs")})
    return cost


def certify(root,z,pair,item,manifest,cache,parents,hashes):
    """Do not trust geometry reconstructed from predictions or the audit control."""
    s,v=z["support"],z["view_id"]
    assert pair["support"][s]==z["support_view"] and item["image_sha256"]==z["image"]
    f=root/"cache"/("features" if s=="R1" else "features-r2")/"qwen"/(view_key(v)+".pt")
    hashes[str(f)]=digest(f)
    assert hashes[str(f)]==cache[s][str(f)]
    old=torch.load(f,weights_only=True,map_location="cpu")
    assert old["manifest"]==manifest and old["support_view_id"]==z["support_view"]
    assert all(old[k]==z[k] for k in ("view_id","support","pixels_sha256","image"))
    assert tensor_digest(old["z"])==z["feature_hashes"]["z"] and z["ref"]["z"]==old["ref_z"]
    assert z["prefix"]["traces"]=={"prefix":[2304]*24}
    for l in (16,24):
        assert z["prefix"]["hashes"][f"h{l}"]==z["feature_hashes"][f"h{l}"]
        taps=w.TAPS.index(l)
        for k in w.TAGS:
            assert tensor_digest(old[k][taps])==z["layers"][str(l)][k],(s,v,l,k)
        for key,u in (("g",1.-old["top5_cos"][taps,:,0]),("h",old["dev"][taps])):
            x=u.numpy().astype(float)
            rank=np.argsort(-x,kind="stable")[:4]
            quad=[("upper-left","upper-right","lower-left","lower-right")[2*(i//24>=12)+(i%24>=12)] for i in rank]
            assert z["geometry"][key+str(l)]==dict(score=float(x[rank].mean()),cells=rank.tolist(),
                                                  quadrant=max(quad,key=quad.count))
    votes=[z["geometry"][k]["quadrant"] for k in w.ORDER]
    assert z["vote"]==max(votes,key=votes.count)
    assert set(z["layouts"])==set(w.ROUTES)
    costs=[]
    for route in w.ROUTES:
        y=parents[s,route,v+"::binary"]
        assert y["selection"]["source_hash"]==hashes[str(f)]
        costs.append(dict(pair_id=pair["pair_id"],product=pair["product"],camera=pair["camera"],
                          role=z["role"],support=s,route=route,**verify_layout(z["layouts"][route],z,route,y)))
    return costs


def validate_answer(row,parent,question,proof):
    a,b=row["selection"],parent["selection"]
    assert row["test"]=="inc-crop" and row["status"]=="passed" and row["variant"]==parent["variant"]
    assert row["arm"]==parent["arm"] and row["support"]==parent["support"]
    assert a["row_hashes"]==proof["rows"][row["mode"]]
    assert all(a[k]==b[k] for k in ("ref_anchors","query_cells","template_sha256","pos_sha256"))
    assert row["input"]==parent["input"]
    if row["mode"]=="original":
        assert same(row,parent) and row["answer"]==parent["answer"] and row["margin"]==parent["margin"]
    return score.join(row,question)

def name(s,r,a):
    return r+("-"+a if a!="original" else "")+(".r2" if s=="R2" else "")


def process(root,stage):
    hashes={}
    src=root/"dataset"
    pairs,groups,manifest=c.cohort(src/"data",hashes)
    assert len(groups)==2*len(pairs)
    sample=w.Sample(src)
    assert sample.manifest_sha256==manifest
    qs=sample.by_question
    parents=bases(root,qs,manifest,hashes)
    cache={}
    for s,base in zip(w.SUPPORTS,("direct","direct2"),strict=True):
        cert=c.load(root/f"summary/{base}/audit.json",hashes)
        assert cert["support"]==s and cert["manifest"]==manifest
        cache[s]=cert["hashes"]
    costs=[]
    seen=set()
    refs={}
    preds=defaultdict(dict)
    cells=defaultdict(dict)
    counts=Counter()
    signals={}
    for folder,part,s,files,cmd in c.jobs(root,stage,manifest,hashes,"e002.inc_crop"):
        f=folder/"provenance/crop.json"
        meta=c.load(f,hashes)
        assert meta["module"]==files["e002/inc_crop.py"]==digest(w.__file__)
        assert meta["tail"]==files["e002/inc_window_tail.py"]==digest(tail.__file__)
        assert meta["manifest"]==manifest and meta["input"]==digest(folder/"pairs.json")
        assert meta["source"]==str(src) and meta["support"]==s
        assert meta["short"]==hashes[str(root/"summary/short/audit.json")]
        assert meta["routes"]==json.loads(json.dumps(w.ROUTES)) and meta["modes"]==list(w.ARMS)
        last=json.loads(read(folder/"logs/timing.jsonl",hashes).splitlines()[-1])
        raw=read(folder/"answers/crop.jsonl",hashes)
        cert=read(folder/"provenance/crop-items.jsonl",hashes)
        assert last["status"]=="passed" and last["notes"]["sha"]==sha(raw)
        assert last["notes"]["certificates"]==sha(cert)
        actual={}
        for row in map(json.loads,raw.splitlines()):
            key=tuple(row["key"])
            assert key==(row["arm"],row["mode"],row["question_id"]) and key not in actual
            assert row["fingerprint"]==hashes[str(f)] and row["support"]==s
            actual[key]=row
        assert len(actual)==last["counts"]["answers"]
        cnt=Counter()
        for z in map(json.loads,cert.splitlines()):
            pid,v=z["pair_id"],z["view_id"]
            assert z["key"]==[v] and z["status"]=="passed" and z["fingerprint"]==hashes[str(f)]
            assert pid in part and z["support"]==s and v==pairs[pid][z["role"]]["view_id"]
            assert refs.setdefault((s,z["support_view"]),z["ref"])==z["ref"]
            assert (s,v) not in seen
            seen.add((s,v))
            costs.extend(certify(root,z,pairs[pid],sample.items[v],manifest,cache,parents,hashes))
            signals[s,pid,c.SIDES[z["role"]]]=z["geometry"]["g16"]["score"]
            for q in sample.questions_of(v):
                key=q["question_id"]
                for r,d in z["layouts"].items():
                    hist=parents[s,r,key]
                    inputs={"original":score.join(hist,q)}
                    for a in w.ARMS:
                        k=name(s,r,a)
                        origin=d["same"][a]
                        if origin==a and (a!="original" or pid==part[0]):
                            row=actual.pop((r,a,key))
                            inputs[a]=validate_answer(row,hist,q,d)
                            cnt["answers"]+=1
                            cnt["replays"]+=int(a=="original")
                        else:
                            assert d["rows"][a]==d["rows"][origin]
                            cnt["reuse"]+=1
                        assert key not in preds[k]
                        preds[k][key]=dict(inputs[origin],budget=(len(d["anchors"]),len(d["cells"])))
                        if q["kind"]=="binary":
                            cells[k][v]=d["cells"]
        assert not actual and all(last["counts"].get(k,0)==cnt[k] for k in ("reuse","answers","replays"))
        counts.update(cnt)
    assert len(seen)==4*len(pairs) and len(costs)==2*len(seen)
    assert len(preds)==len(w.ROUTES)*len(w.SUPPORTS)*len(w.ARMS)
    assert all(d.keys()==qs.keys() for d in preds.values())
    return manifest,dict(counts),hashes,costs,preds,pairs,sample.items,cells,signals


def save(root,stage,out):
    assert not out.exists()
    manifest,counts,hashes,costs,preds,pairs,items,cells,signals=process(root,stage)
    results=defaultdict(list)
    results["cost"]=costs
    previous={x["arm"]:x for x in c.rows(root/"summary/short",manifest,hashes,"main.csv")}
    for s in w.SUPPORTS:
        for r in w.ROUTES:
            base={}
            ref=name(s,r,"original")
            for a in w.ARMS:
                arm=name(s,r,a)
                rec,rows,goods=score.metrics(arm,preds[arm],pairs,items,cells[arm])
                results["main"].append(rec)
                results["products"].extend(goods)
                if a=="original":
                    for k in ("within_auc","hits","fp","V_location","N_type","V_joint","pair_wins"):
                        assert np.isclose(float(previous[ref][k]),rec[k])
                    base=rows
                else:
                    for v in score.compare(base,rows):
                        results["flips"].append(dict(reference=ref,arm=arm,**v))
                for pid,z in rows.items():
                    results["cases"].append(dict(**z,batch=pairs[pid]["batch"],
                             g_v=signals[s,pid,"v"],g_n=signals[s,pid,"n"]))
    out.mkdir(exist_ok=False,parents=True)
    signs={}
    for k,v in results.items():
        f=out/(k+".csv")
        table(f,v)
        signs[f.name]=digest(f)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=manifest,inputs=hashes,
        counts=counts,sha=signs,module=digest(__file__),scorer=digest(score.__file__),n=len(pairs)))
    print(out,{k:len(v) for k,v in results.items()},counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",default="crop01")
    p.add_argument("--out",type=Path,required=True)
    save(**vars(p.parse_args()))
