"""CPU acceptance and reporting for D6.9. Standard gate columns use the pooled
cohort. batch_* fields report independently refitted expand_1 and expand_2.
Only SS, SF, FS, FF dense generations contribute to the four-arm comparison.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import torch

from . import inc_readers_x_check as prior, inc_score as score, inc_text_kv as worker
from .cohort import read_lines
from .config import digest
from .inc_parent import emit
from .inc_readers_check import recheck
from .inc_readers_x import MANIFEST, VARIANT
from .inc_text_kv import ARMS, ENDS, PRIOR
from .runlog import write_json

load = score.load


def endpoints(root, supports, questions):
    """Use the signed-off D6.4 question index and rehash just the required raw sources."""
    folder = root/"summary/readers"
    assert digest(folder/"audit.json")==PRIOR
    proof = load(folder/"audit.json")
    index = folder/"questions.csv"
    assert proof["manifest"]==MANIFEST and digest(index)==proof["sha"]["questions.csv"]
    names = {prior.label(b,s):(s,a) for s in supports for a,b in ENDS.items()}
    requests = defaultdict(dict)
    with index.open(newline="") as stream:
        for z in csv.DictReader(stream):
            if z["arm"] not in names:
                continue
            sup,arm = names[z["arm"]]
            n,path = int(z["line"]),Path(z["file"])
            assert sup==z["support"] and n not in requests[path]
            requests[path][n] = sup,arm,z["question_id"],z["raw_arm"]
    data,files = {},{}
    for path,targets in requests.items():
        assert path.resolve()==path and path.is_relative_to(root/"work")
        check = proof["shards"][str(path)]
        assert digest(path)==check["sha256"]
        files[str(path)] = check
        with path.open() as stream:
            for n,line in enumerate(stream,1):
                if n not in targets:
                    continue
                sup,arm,qid,raw = targets[n]
                row = json.loads(line)
                assert row["arm"]==raw==("kv24.thin" if arm=="SS" else "010")
                prior.validate(row,questions[qid],sup)
                assert (sup,qid,arm) not in data
                data[sup,qid,arm] = dict(row,file=str(path),line=n)
            assert n==check["rows"]
    assert set(data)=={(s,q,a) for s in supports for q in questions for a in ENDS}
    return data,files


def trace_check(row, ff, diag, witness):
    """Verify actual live and exposed tensors, A/Q isolation, and per-step cache checks."""
    a,h = row["arm"],row["text_kv"]
    assert row["input"]==ff["input"] and row["selection"]==ff["selection"]
    ref = ff["readers"]
    assert all(h[k]==ref[k] for k in ("A_sha256","full_hash","prefix_sha256","thin_columns","suffix","widths"))
    length = row["input"]["length"]
    assert h["cache_checks"]==h["steps"]==row["answer"]["steps"]
    assert h["last_widths"]==[length+h["steps"]-1]*28
    assert h["widths"]==[591]*28 and h["suffix"]==length-591
    for name in ("live","exposed"):
        assert len(h[name])==2 and all(len(bytes.fromhex(x))==32 for x in h[name])
    if a=="FF":
        assert h["Q_sha256"]==ref["Q_sha256"]
        assert h["Q_sha256"]!=diag["S"]["Q_sha256"]
        assert all(x!=y for x,y in zip(h["live"],diag["S"]["live"]))
    else:
        assert h["Q_sha256"]==diag["S"]["Q_sha256"] and h["live"]==diag["S"]["live"]
    assert h["exposed"]==[diag[s]["live"][j] for j,s in enumerate(a)]
    counts = torch.tensor(h["changes"])
    assert counts.shape==(28,3) and counts.dtype==torch.int64 and (counts>=0).all()
    assert (counts<=torch.tensor([2,24,length-617])).all()
    delta = counts.sum(0).tolist()
    if a=="SS":
        assert min(delta)>0
    elif a=="FF":
        assert delta[0]==delta[2]==0 and delta[1]>0
    else:
        # K and V are formed before layer 1 attention and cannot yet differ.
        assert delta[:2]==[0,0] and delta[2]>0 and counts[0,2]==0
    error = None
    if witness:
        x = torch.tensor(h["witness"],dtype=torch.float64)
        assert x.shape==(28,2) and torch.isfinite(x).all() and (x>=0).all()
        error = x[:,1].max().item()
        assert error<.02
    else:
        assert h["witness"]==[]
    return dict(delta_A=delta[0],delta_Q=delta[1],delta_T=delta[2],max_relative=error,
                cache_checks=h["cache_checks"],suffix=h["suffix"],suffix_sdpa=56,
                live_K=h["live"][0],live_V=h["live"][1],read_K=h["exposed"][0],read_V=h["exposed"][1])


def verify_shard(root,stage,job,saved,sup,by_pair):
    shard = root/"work"/stage/job["name"]
    src,split,cache = root/"dataset",shard/"pairs.json",root/"cache"
    cmd = ["e002.inc_text_kv","--source",str(src),"--pairs",str(split)]
    tail = job["cmd"][len(cmd):]
    assert job["cmd"]==cmd+tail and len(tail)==4
    assert dict(zip(tail[::2],tail[1::2]))=={"--cache":str(cache),"--support":sup}
    assert Path(job["run"])==shard.resolve()==shard and job["data_sha256"]==MANIFEST
    ids = load(split)
    assert digest(split)==job["pairs_sha256"] and len(ids)==len(set(ids))==job["n"]
    assert set(ids)<=by_pair.keys()
    meta,path = shard/"provenance/text_kv.json",shard/"answers/text_kv.jsonl"
    fp = digest(meta)
    obj = load(meta)
    assert obj==worker.metadata(src,split,cache,sup) and all(saved[k]==v for k,v in obj["files"].items())
    latest = load(shard/"logs/latest.json")
    assert latest["passed"] and latest["code"]==0 and latest["name"]==shard.name and latest["stage"]==stage
    assert latest["argv"][-len(job["cmd"]):]==job["cmd"]
    log = Path(latest["log"])
    assert log.resolve(strict=True).parent==shard/"logs"
    timing = shard/"logs/timing.jsonl"
    end = read_lines(timing)[-1]
    assert end["status"]=="passed" and end["event"]=="end" and end["fingerprint"]==fp
    expected = worker.expected(ids,by_pair,sup)
    rows,sha = read_lines(path),digest(path)
    assert [tuple(r["key"]) for r in rows]==expected and all(r["fingerprint"]==fp for r in rows)
    assert end["notes"]==dict(expected=len(expected),answers_sha=sha)
    c = end["counts"]
    assert c["previous"]+c.get("records",0)==len(rows)
    assert c.get("records",0)+c.get("rebuilt",0)==c.get("generations",0)
    assert c.get("suffix_sdpa",0)==56*c.get("generations",0)
    return ids,rows,path,dict(sha256=sha,rows=len(rows),meta=fp,timing=digest(timing),
                              latest=digest(shard/"logs/latest.json"),log=digest(log),last_counts=c)


def tables(scores,geo,pairs,items):
    result = dict(main=[],batch=[],cases=[],product=[],flips=[])
    by = {}
    for name,preds in scores.items():
        main,cases,products = score.metrics(name,preds,pairs,items,geo[name])
        assert main["n"]==main["N_location_n"]==main["V_type_n"]==main["N_type_n"]==360
        assert main["V_location_n"]==328
        main.update(decode="dense_crossed",budget="576+24")
        for batch in ("expand_1","expand_2"):
            subset = {pid:p for pid,p in pairs.items() if p["batch"]==batch}
            sub,rows,_ = score.metrics(name,preds,subset,items,geo[name])
            assert sub["n"]==180
            result["batch"].append(dict(sub,batch=batch))
            for k in ("hit10","fp10","hit5","fp5"):
                main["batch_"+k] = main.get("batch_"+k,0)+sub[k]
            for pid,r in rows.items():
                case = cases[pid]
                case["batch"] = batch
                case.update({"batch_"+k:r[k] for k in ("hit10","fp10","hit5","fp5","t10","t5")})
                prior.annotate_case(case)
        for k in ("both_type","both_location","both_joint","N_all","V_all","both_all"):
            vals = [c[k] for c in cases.values() if k in c]
            main[k],main[k+"_n"] = sum(vals),len(vals)
        by[name] = cases
        result["main"].append(main)
        result["product"].extend(products)
        result["cases"].extend(cases.values())
    for ref,r in by.items():
        for name,c in by.items():
            if name!=ref and name.endswith(".r2")==ref.endswith(".r2"):
                result["flips"].extend(dict(arm=name,reference=ref,**x) for x in score.compare(r,c))
    return result


def run(root,stage,out):
    root,out = root.resolve(strict=True),out.resolve()
    assert not out.exists() and out.is_relative_to(root/"summary") and Path(stage).name==stage
    queue,snapshot = root/f"config/{stage}.queue.json",root/f"provenance/{stage}/source.json"
    cfg,saved = load(queue),load(snapshot)["files"]
    assert cfg["run"]==str(root) and cfg["stage"]==stage and digest(snapshot)==cfg["source_hash"]
    for module in (prior,score):
        assert saved["e002/"+Path(module.__file__).name]==digest(module.__file__)
    assert saved["e002/inc_text_kv_check.py"]==digest(__file__)
    jobs = [(j,j["cmd"][j["cmd"].index("--support")+1]) for j in cfg["jobs"]
            if j["cmd"][0]=="e002.inc_text_kv"]
    supports = {s for _,s in jobs}
    assert supports and supports<=VARIANT.keys()
    pairs,items,questions = prior.cohort(root)
    by_pair = defaultdict(list)
    for q in questions.values():
        by_pair[q["pair_id"]].append(q)
    refs,old = endpoints(root,supports,questions)
    scores,geo = defaultdict(dict),defaultdict(dict)
    files,seen,index,replay,changes = {},set(),[],[],[]
    for job,sup in jobs:
        ids,rows,path,proof = verify_shard(root,stage,job,saved,sup,by_pair)
        assert not seen.intersection((sup,p) for p in ids)
        seen.update((sup,p) for p in ids)
        files[str(path)] = proof
        for line,r in enumerate(rows,1):
            a,qid = r["arm"],r["question_id"]
            name = prior.label(a,sup)
            assert r["test"]=="inc-text-kv" and qid not in scores[name]
            pred = prior.validate(r,questions[qid],sup)
            ff = refs[sup,qid,"FF"]
            if a=="SS":
                diag = {}
            if a in ENDS:
                diag[a[0]] = r["text_kv"]
            loc = dict(support=sup,question_id=qid,file=str(path),line=line,kind=r["kind"])
            check = trace_check(r,ff,diag,r["pair_id"]==ids[0])
            changes.append(dict(arm=name,**loc,**check))
            if a in ENDS:
                ref = refs[sup,qid,a]
                assert r["input"]==ref["input"]
                if a=="SS":
                    assert all(r["selection"][k]==v for k,v in ref["selection"].items() if k!="kv")
                else:
                    assert r["answer"]==ref["answer"]
                audit = recheck(r,ref)
                assert audit["library_changed"]==audit["tie_changed"]==0
                replay.append(dict(audit,support=sup,kind=r["kind"],file=str(path),line=line,
                                   endpoint_file=ref["file"],endpoint_line=ref["line"],
                                   endpoint_decode="thin" if a=="SS" else "dense",
                                   endpoint_correct=int(score.join(ref,questions[qid])["correct"]),
                                   correct=int(pred["correct"])))
            scores[name][qid] = pred
            cells = r["selection"]["query_cells"]
            assert geo[name].setdefault(r["view_id"],cells)==cells
            index.append(dict(arm=name,**loc,pair_id=r["pair_id"],role=r["role"],truth=pred["letter"],
                              prediction=pred["pred"],correct=int(pred["correct"]),text=r["answer"]["text"],
                              first=pred["first"],library=pred["library"],invalid=int(pred["invalid"]),
                              tie=int(pred["tie"]),margin=r["margin"],steps=pred["steps"]))
    assert seen=={(s,p) for s in supports for p in pairs}
    assert len(replay)==4256*len(supports) and len(index)==8512*len(supports)
    assert all(set(group)==set(questions) for group in scores.values())
    result = tables(scores,geo,pairs,items)
    out.mkdir(parents=True)
    for name,rows in dict(result,changes=changes,replay=replay,questions=index).items():
        emit(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(worker=digest(worker.__file__),checker=digest(__file__),
        scorer=digest(score.__file__),stage=stage,queue=digest(queue),snapshot=digest(snapshot),
        readers_audit=PRIOR,parents=old,shards=files,manifest=MANIFEST,n=360,arms=list(scores),
        generated=len(index),replays=len(replay),ss_decode_changes=sum(x["ids_changed"] for x in replay),
        max_witness_relative=max(x["max_relative"] for x in changes if x["max_relative"] is not None),
        note="K then V. All four arms use dense decode and continue the exposed pair. "
             "SS replays 000 prefill only. FF replays 010 including decode. "
             "Each mixed answer uses same-question SS and FF donors. Gate columns pooled, batch_* refitted.",
        sha={f.name:digest(f) for f in out.glob("*.csv")}))
    for m in result["main"]:
        print(*(m[k] for k in ("arm","mean_D","mean_C","within_auc","batch_hit10","batch_fp10",
                                "V_type","V_location","type_rank1","location_rank1")))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
