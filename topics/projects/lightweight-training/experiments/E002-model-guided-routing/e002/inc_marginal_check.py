"""C8. Bind the actual C2 parent endpoint, submatrix checks and raw generations."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_marginal as w,inc_decode_path_check as c2,inc_decode_path_stats as ds
from .inc_marginal import op,base,Study
from .inc_decode_path_check import c,gain,b8
from .config import digest
from .inc_account import table,verify_source
from .inc_fuse import require,read,sha
from .runlog import write_json


def prior(root,proof):
    folder = root/"summary/decode-path"
    meta = c.load(folder/"audit.json",proof)
    raw = read(folder/"cases.csv",proof)
    require(meta["stage"]=="decodepath01" and meta["manifest"]==c.X_MANIFEST and meta["n"]==351 and
            meta["sha"]["cases.csv"]==sha(raw) and meta["recovery"]["replicas"]==2,"C2 crossing")
    pairs,values = ds.index(csv.DictReader(raw.decode().splitlines()))
    require(len(pairs)==351,"parent pairs")
    old = c.load(root/"config/decodepath01.queue.json",proof)
    require(proof[str(root/"config/decodepath01.queue.json")]==meta["inputs"][str(root/"config/decodepath01.queue.json")],
            "accepted C2 queue")
    sources = {}
    for j in old["jobs"]:
        args = dict(zip(j["cmd"][1::2],j["cmd"][2::2],strict=True))
        key = args["--model"],args["--support"],j["pairs_sha256"]
        path = Path(j["run"])
        require(key not in sources and path.parent==root/"work/decodepath01","C2 shard")
        sources[key] = path
    require(len(sources)==32,"C2 partitions")
    return values,sources,meta["inputs"]


def shard(root,folder,s,files,cmd,proof,sources,inputs):
    cfg = folder/"provenance/marginal.json"
    doc = c.load(cfg,proof)
    m,fp = doc["model"],proof[str(cfg)]
    require(m in ds.MODELS and len(cmd)==9 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==
        {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s,"--model":m}
        and doc==Study.header(root/"dataset",folder/"pairs.json",s,m,files),"configuration")
    stats = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    latest = c.load(folder/"logs/latest.json",proof)
    require(stats["event"]=="end" and stats["name"]=="inc-marginal" and stats["status"]=="passed" and
            latest["pid"]==stats["pid"] and latest["code"]==0 and stats["fingerprint"]==fp,"worker")
    ref = sources[m,s,digest(folder/"pairs.json")]
    raw,cert = folder/"answers/marginal.jsonl",folder/"provenance/items.jsonl"
    parents,previous = ref/"answers/decode-path.jsonl",ref/"provenance/items.jsonl"
    for f in (raw,cert,parents,previous):
        proof[str(f)] = digest(f)
    require(all(proof[str(f)]==inputs[str(f)] for f in (parents,previous)) and
            stats["notes"]==dict(n=stats["counts"]["generations"],answers=proof[str(raw)],
                certificates=proof[str(cert)]),"log integrity")
    return m,fp,stats["counts"],cert,raw,previous,parents


def physical(z,before,fp):
    require(set(z)==set(before) and all(z[k]==before[k] for k in before if k not in ("donors","results","fingerprint"))
            and z["fingerprint"]==fp and z["donors"]=={k:before["donors"][k] for k in w.DONORS}
            and set(z["results"])==set(before["results"]),"C2 visual path")


def doses(changes,report,n,mode,first):
    lo,hi,u,stop = report["columns"]
    require(hi-lo==576 and stop-u==n and 0<=lo<hi<=u and report["direct"]==first,"treatment position")
    op.validate(report["doses"],mode,first)
    changes.append(np.array(report["doses"],float))


def readout(i,q,m,s,z,before,fp,lm,raw,old,initial,first,side,count,evidence):
    idx = int(side=="N")
    view = q["view_id"]
    require(z["view_id"]==view and z["pair_id"]==i and z["model"]==m and z["support"]==s,"view")
    for ga in (g+a for g in base.REGIONS for a in base.ARMS):
        g,a = ga
        require(set(z["results"][ga])==set(w.DONORS),"camera donors")
        for k in w.DONORS:
            link = z["results"][ga][k]
            sel = link["selection"]
            require(sel==before["results"][ga]["links"][k+k]["selection"] and
                    set(link["interventions"])==set(op.ARMS if first else op.ARMS[1:]),"same inputs")
            baseline = tuple(old[i,m,g,a,k+k][idx::2])
            for mode in op.ARMS:
                origin = "new" if mode!="a" else "replay" if first else "reuse"
                count.update(tests=1,**{origin:1})
                if origin=="reuse":
                    yield ga,k,mode,baseline
                    continue
                row = json.loads(next(raw))
                require(row["key"]==[g,a,k,mode,q["question_id"]] and row["fingerprint"]==fp and
                        row["model"]==m and row["status"]=="passed" and row["origin"]==origin and
                        row["test"]=="inc-marginal" and row["variant"]==a and row["region"]==g and
                        row["arm"]==mode and row["donor"]==k and row["support"]==base.SUP[k] and row["selection"]==sel
                        and row["asked_id"]==q["question_id"] and 0<=row["seconds"]<np.inf and
                        all(row[f]==q[f] for f in ("pair_id","question_id","view_id","product","camera","role","kind",
                            "small_batch","defect_code","truth_letter","truth_semantic","area_bin")),"C8 answer")
                n = row["input"]["rows_query"]
                require(row["input"]["rows_ref"]==576 and row["input"]["length"]==n+576+row["input"]["text_tokens"]
                        and n==len(row["input"]["query_index"]),"rows")
                doses(evidence[m,k,g,a,side,mode],link["interventions"][mode],n,mode,first)
                count.update(generations=1,tokens=row["answer"]["steps"])
                decoded = gain.decode(row,q,lm)
                data = tuple(decoded[t] for t in ("m","yes","invalid","tie","changed_tie"))
                if mode=="a":
                    ref = initial[g,a,k+k,q["question_id"]]
                    require(data==baseline and all(row[t]==ref[t] for t in (*b8.KEEP,"selection")),"zero change replay")
                yield ga,k,mode,data


def audit(root):
    proof = {}
    old,sources,inputs = prior(root,proof)
    sample = base.Sample(root/"dataset")
    pairs,_,h = c.cohort(root/"dataset/data",proof)
    require(h==sample.manifest_sha256==c.X_MANIFEST,"X only")
    stage = Study.stage
    spec = c.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    module = "e002.inc_marginal"
    require(len(spec["jobs"])==32 and all(j["cmd"][0]==module for j in spec["jobs"]),"jobs")
    lms = {m:gain.tokenizer(m) for m in ds.MODELS}
    choices = Study.choices(sample)
    total = Counter()
    seen,outputs,evidence = set(),[],defaultdict(list)
    for folder,part,s,files,cmd in c.jobs(root,stage,h,proof,module):
        m,fp,counts,cert,raw,previous,parents = shard(root,folder,s,files,cmd,proof,sources,inputs)
        ns = len({v for i in part for v in choices[i].values()})
        count = Counter(pairs=len(part))
        count["donor_pair" if m=="ad" else "donor_single"] = ns
        with parents.open("rb") as f:
            initial = {tuple(z["key"]):z for z in map(json.loads,f) if z["pair_id"]==part[0]}
        require(len(initial)==128,"C2 first pair")
        with cert.open("rb") as docs,previous.open("rb") as ref,raw.open("rb") as stream:
            for i in part:
                require((m,i) not in seen and base.anchor(i)==s,"order")
                seen.add((m,i))
                pair = pairs[i]
                result = defaultdict(dict)
                for role,obj in sample.sides(pair):
                    z,before = json.loads(next(docs)),json.loads(next(ref))
                    physical(z,before,fp)
                    v = obj["view_id"]
                    side = c.SIDES[role].upper()
                    count.update(queries=1,**z["trace"]["counts"])
                    q = sample.by_question[v+"::binary"]
                    for ga,k,mode,u in readout(i,q,m,s,z,before,fp,lms[m],stream,old,initial,
                                                i==part[0],side,count,evidence):
                        key = ga,k,mode
                        require(side not in result[key],"duplicate")
                        result[key][side] = u
                require(len(result)==48,"coverage per pair")
                for (ga,k,mode),data in result.items():
                    row = {t:pair[t] for t in ("pair_id","product","camera","batch","bin","code")}
                    row.update(model=m,anchor=s,same_p=int(z["same_p"]),region=ga[0],arm=ga[1],donor=k,mode=mode)
                    for t in ("V","N"):
                        row[t.lower()] = data[t][0]
                        row.update({t+"_"+f:x for f,x in zip(("yes","invalid","tie","changed_tie"),data[t][1:],strict=True)})
                    outputs.append(row)
            require(not any(f.read(1) for f in (docs,ref,stream)) and dict(count)==counts,"ledger")
        total.update(count)
    require(len(seen)==702 and len(outputs)==33696 and total["tests"]==67392 and total["new"]==44928 and
            total["replay"]==1024,"crossing")
    return proof,total,outputs,evidence


def geometry(evidence):
    for (m,k,g,a,t,b),values in sorted(evidence.items()):
        count = 16 if b=="a" else 351
        require(len(values)==count,"physical cohort")
        x = np.stack(values)
        for j in range(28):
            row = dict(model=m,donor=k,region=g,arm=a,role=t,mode=b,layer=j+1,n=count)
            for p,f in enumerate(op.MEASURES):
                row[f] = float(x[:,j,p].mean())
                row[f+"_max"] = float(x[:,j,p].max())
            yield row


def save(root,out):
    require(__debug__ and out==root/"summary/marginal" and not out.exists(),"fresh C8")
    proof,total,rows,evidence = audit(root)
    physical_rows = list(geometry(evidence))
    out.mkdir()
    table(out/"cases.csv",rows)
    table(out/"geometry.csv",physical_rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=c.X_MANIFEST,n=351,
        stage=Study.stage,counts=dict(total),inputs=proof,module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in (w,op,base,c2,ds,b8,gain,c)},
        sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="C2 identical physical endpoints. The margin constraints refer to live FP32 recomputations. "
              "Apply only their contribution difference to BF16 SDPA. Doses before downstream response."))
    print(out,len(rows),len(physical_rows),dict(total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
