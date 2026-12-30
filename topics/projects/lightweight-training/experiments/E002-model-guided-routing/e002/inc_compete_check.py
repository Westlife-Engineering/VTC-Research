"""V7. Join the M7 controls, shifted cameras, actual 32nd-block writes and new answers."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_cascade_check as c, inc_compete as w, inc_score
from . import inc_terminal_check as tm, inc_influence_check as v6
from .config import digest
from .inc_account import table,verify_source
from .inc_fuse import read,require
from .runlog import write_json


def shard(root,folder,part,s,files,cmd,proof):
    cfg = folder/"provenance/compete.json"
    require(cmd==["e002.inc_compete","--source",str(root/"dataset"),"--pairs",str(folder/"pairs.json"),
                  "--support",s] and c.load(cfg,proof)==w.header(root/"dataset",folder/"pairs.json",s,files),
            "configuration")
    fp = proof[str(cfg)]
    stats = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    latest = c.load(folder/"logs/latest.json",proof)
    require(stats["event"]=="end" and stats["name"]==w.TEST and stats["status"]=="passed" and
            latest["pid"]==stats["pid"] and latest["code"]==0 and stats["fingerprint"]==fp,"worker")
    raw,cert = folder/"answers/compete.jsonl",folder/"provenance/items.jsonl"
    for f in (raw,cert):
        proof[str(f)] = digest(f)
    require(stats["notes"]==dict(n=stats["counts"]["generations"],answers=proof[str(raw)],
                                certificates=proof[str(cert)]),"shard")
    return fp,stats["counts"],cert,raw


def identity(z,entry,q,fps,traces,refs,head):
    cells = entry["query_cells"]
    require(z["status"]=="passed" and z["key"]==[head["view_id"]] and z["model"]=="qwen" and
            z["refs"]==refs and refs[0]==entry["ref"] and refs[0]!=refs[1] and
            all(z[k]==x for k,x in head.items()) and z["cells"]==cells and z["row_sha"]==entry["row_sha"]
            and set(z["questions"])=={x["question_id"] for x in q},"identity")
    trace = z["trace"]
    w.vision.check_trace(trace,cells)
    require(trace["rows"]["a"]==entry["row_hashes"][2],"natural rows")
    for tag,v in zip(("query","ref","wrong"),(head["view_id"],*refs),strict=True):
        t = trace[tag]
        expected = (entry["query_pixels"],entry["query_sha"]) if tag=="query" else fps[v]
        require((t["pixels"],t["z"])==expected and traces.setdefault(v,t["sha256"])==t["sha256"],
                "V6 stock replay")


def physical(result,head,trace,coverage,cells):
    wtn = trace["op"]
    px = np.asarray(coverage,dtype=float).reshape(576)[cells] if coverage is not None else None
    require(len(cells)==12 and ((px is None)==(head["role"]=="normal")),"selection")
    scalar = {k:v for k,v in wtn.items() if isinstance(v,(int,float))}
    result["checks"].append(dict(head,**scalar))
    for a in w.op.ARMS:
        z = wtn["dose"][a]
        result["doses"].append(dict(head,arm=a,changed=z["changed_rows"],changed_cells=z["changed_cells"],
            l2=z["l2_mean"],mass=sum(z["head_mass"])/768,energy=sum(z["head_energy"]),
            actual_energy=sum(z["head_actual_energy"]),z_changed=int(trace["rows"][a]!=trace["rows"]["a"]),
            same_y=int(trace["rows"][a]==trace["rows"]["y"])))
        for j in range(16):
            result["heads"].append(dict(head,arm=a,head=j,p=wtn["head_p"][j],true_alpha=wtn["head_mean"][j],
                true_alpha_std=wtn["head_std"][j],alpha=z["head_alpha_sum"][j]/48,mass=z["head_mass"][j]/48,
                energy=z["head_energy"][j],actual_energy=z["head_actual_energy"][j]))
    for k,i in enumerate(cells):
        level = "normal" if px is None else ("touched" if px[k]>0 else "untouched")
        result["cells"].append(dict(head,cell=i,level=level,coverage=float(px[k]) if px is not None else None,
            alpha=wtn["alpha"]["cell_mean"][k],p=wtn["p"]["cell_mean"][k],
            **{a+"_l2":wtn["dose"][a]["cell_l2"][k] for a in w.op.ARMS}))


def geometry(result):
    for name,keys in (("doses",["arm","role"]),("heads",["arm","role","head"]),
                      ("cells",["level"]),("checks",[])):
        groups = defaultdict(list)
        keep = ["support",*keys]
        for row in result[name]:
            groups[tuple(row[k] for k in keep)].append(row)
        for tag,rows in sorted(groups.items()):
            group = dict(zip(keep,tag,strict=True))
            omit = {"pair_id","view_id","cell","camera",*keep}
            for metric,x in rows[0].items():
                if metric in omit or x is None or not isinstance(x,(int,float)):
                    continue
                values = np.array([z[metric] for z in rows],dtype=float)
                require(np.isfinite(values).all(),"dose")
                if name=="doses" and metric in ("changed","z_changed"):
                    require(values.sum()>0,"inactive arm")
                yield dict(source=name,**group,metric=metric,n=len(values),mean=float(values.mean()),
                           minimum=float(values.min()),maximum=float(values.max()),sum=float(values.sum()))


def audit(root,stage):
    proof = {}
    sample,pairs,_,donors,entries,refs,_ = v6.sources(w.history(root),proof)
    prior,raw_m7,_,short = tm.parents(w.history(root),sample,proof)
    require(prior==entries,"M7")
    spec = c.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    module = "e002.inc_compete"
    require(len(spec["jobs"])==16 and all(j["cmd"][0]==module for j in spec["jobs"]),"mixed stage")
    lm = tm.tokenizer("qwen")
    summary,preds = defaultdict(list),defaultdict(dict)
    count,traces,seen = Counter(),{},set()
    for folder,part,s,files,cmd in c.jobs(root,stage,w.X_MANIFEST,proof,module):
        fp,counts,cert,raw = shard(root,folder,part,s,files,cmd,proof)
        used = Counter(pairs=len(part),references=len({donors[i][k] for i in part for k in w.v6.SUP[s]}))
        with cert.open("rb") as docs,raw.open("rb") as data:
            for i in part:
                pair = pairs[i]
                require((i,s) not in seen,"duplicate")
                seen.add((i,s))
                ids = [donors[i][k] for k in w.v6.SUP[s]]
                for role,obj in sample.sides(pair):
                    v = obj["view_id"]
                    entry = entries["qwen",s,v]
                    head = dict(view_id=v,pair_id=i,role=role,support=s)
                    z = json.loads(next(docs))
                    questions = sample.questions_of(v)
                    identity(z,entry,questions,refs,traces,ids,dict(head,image=obj["image_sha256"],fingerprint=fp))
                    coverage = sample.items[v]["coverage"] if role=="visible" else None
                    physical(summary,dict(head,product=pair["product"]),z["trace"],coverage,entry["query_cells"])
                    for q in questions:
                        key = q["question_id"]
                        answers = tm.read_out(q,entry,raw_m7["qwen",s,v],short,lm,z,i==part[0],data,fp,used,
                                              arms=w.ARMS,test=w.TEST,rows_key="trace")
                        for a,x in answers.items():
                            require(key not in preds[s,a],"duplicate answer")
                            preds[s,a][key] = x
                    used.update(queries=1,projection_replays=8,mlp_replays=8,merger_replays=8,
                                true_qk=1,true_av=1,query_qk=1,query_av=1,wrong_qk=1,wrong_av=1,
                                verification_qk=1,verification_av=5)
            require(not any(f.read(1) for f in (docs,data)) and dict(used)==counts,"ledger or trailing data")
        summary["workers"].append(dict(support=s,shard=folder.name,**used))
        count.update(used)
    require(len(seen)==720 and len(traces)==900 and len(preds)==16 and
            all(set(x)==set(sample.by_question) and len(x)==2128 for x in preds.values()),"coverage")
    summary["geometry"] = list(geometry(summary))
    for s in c.SUPPORTS:
        geo = {v:entries["qwen",s,v]["query_cells"] for v in sample.items}
        for a in w.ARMS:
            main,each,products = inc_score.metrics(a,preds[s,a],pairs,sample.items,geo)
            require(main["budget"]=="16+12" and len(each)==360,"budget")
            head = dict(model="qwen",support=s)
            summary["main"].append(dict(tm.pooled(main),**head))
            summary["products"].extend(dict(tm.pooled(z),**head) for z in products)
            summary["cases"].extend(dict(tm.pooled(z),**head,batch=pairs[i]["batch"]) for i,z in each.items())
    return proof,count,summary


def save(root,stage,out):
    require(__debug__ and stage=="compete01" and out==root/"summary/compete" and not out.exists(),"fresh V7")
    proof,count,result = audit(root,stage)
    out.mkdir()
    for k,rows in result.items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=w.X_MANIFEST,
        n=360,stage=stage,inputs=proof,counts=dict(count),module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in
                 (w,w.op,w.vision,w.v6,w.v6.vi,w.tm,tm,tm.base,inc_score,c,v6)},
        sha={f.name:digest(f) for f in out.glob("*.csv")},
        scope="Qwen only. Original per-image M7 cells, true support reads. Wrong camera only in w,d. "
              "The pooled gate columns are descriptive. Refit by batch in compete-stats. "
              "Coverage diagnostic only. Energies sum squared L2 at the last projection input. "
              "Per-cell p and alpha average over four subrows and sixteen heads."))
    print(out,dict(count),{k:len(z) for k,z in result.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--stage",default="compete01")
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
