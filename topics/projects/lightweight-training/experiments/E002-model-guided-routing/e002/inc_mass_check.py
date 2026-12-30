"""D6.5. Verify the crossed trajectories, D6.3 replays and numerical controls."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import inc_mass as work, inc_readers_check as rd, inc_score as score
from .cohort import read_lines
from .config import digest
from .inc_account import table
from .runlog import write_json


ARMS = (*work.REPLAY,*work.de.ARMS)
COLS = (*work.de.METRICS,*work.EXTRA)
SOURCE = "144f9151a19be122ceef20622a3c7053a9d5281c0d92307237edc2ab3035e495"
load = score.load


def validate(arm,trace,steps):
    assert trace["widths"]==[591]*28 and trace["suffix"]==65 and trace["steps"]==steps
    assert trace["last_widths"]==[655+steps]*28 and trace["thin_columns"]==rd.THIN_SHA
    assert len(bytes.fromhex(trace["Q_sha256"]))==32
    raw = np.asarray(trace["layers"],float)
    assert raw.shape==(28,len(COLS)) and np.isfinite(raw).all()
    z = dict(zip(COLS,raw.T))
    assert np.min(raw)>=0 and z["mask_err"].max()==0
    assert z["mass_err"].max()<2e-5 and z["norm_err"].max()<1e-5
    assert z["uF_err"].max()<1e-4 and z["direct_err"].max()<1e-4
    assert (z["pF"]+1e-6>=z["pS"]).all()
    for k in ("p","pF","pS","sat_low","sat_high","changed_S","changed_F","alpha",
              "alpha_low","alpha_high","tiny"):
        assert z[k].max()<=1
    if arm!="odds9":
        assert np.array_equal(z["p"],z["pS" if arm[0]=="S" else "pF"])
    else:
        assert (z["p"]+1e-6>=z["pS"]).all()
    for end in "SF":
        assert (z["changed_"+end].max()==0)==(arm==end*2)
    if arm in ("roll","norm"):
        assert z["delta_uF"].max()>0
    if arm in ("SS","FF"):
        assert z["native_scale"].min()>0
    return raw


def anchors(root,src):
    pairs,items,questions = rd.cohort(src)
    base = root/"summary/readers/audit.json"
    assert digest(base)==SOURCE
    files = {}
    data = rd.endpoints(root,src,pairs,questions,files)
    _,_,provenance = rd.verify_new(root,"readers01",src,questions,data,files)
    assert all(v==load(base)[k] for k,v in provenance.items())
    assert files==load(base)["shards"]
    return pairs,items,questions,{k:{a:g[a] for a in work.REPLAY} for k,g in data.items()}


def compute(data,questions,pairs,items):
    reports,product,case,flips = [],[],{},[]
    for arm in ARMS:
        rows = {q:g[arm] for q,g in data.items()}
        pred = {q:score.join(row,questions[q]) for q,row in rows.items()}
        geo = {x["view_id"]:x["selection"]["query_cells"] for x in rows.values()}
        main,cases,products = score.metrics(arm,pred,pairs,items,geo)
        assert main["n"]==main["N_binary_n"]==main["V_binary_n"]==len(cases)==180
        main.update(mode="SDPA" if arm in work.REPLAY else "FP32 at Q",
                    decode="thin" if arm=="000" else "dense")
        for q,z in pred.items():
            prefix = "N_" if z["role"]=="normal" else "V_"
            cases[z["pair"]].update({prefix+k:v for k,v in dict(question_id=q,first=z["first"],
                strict=z["strict"],period=z["period"],library=z["library"],invalid=int(z["invalid"]),
                text=rows[q]["answer"]["text"]).items()})
        reports.append(main)
        product.extend(products)
        case[arm] = cases
    for ref in ("SS","FF","odds9","000","010"):
        for a in ARMS:
            if ref!=a:
                flips.extend(dict(arm=a,reference=ref,**row) for row in score.compare(case[ref],case[a]))
    return dict(main=reports,cases=[x for g in case.values() for x in g.values()],product=product,flips=flips)


def bridge(arm,current,prior):
    a,b = current["answer"],prior["answer"]
    return dict(arm=arm,question_id=current["question_id"],pair_id=current["pair_id"],role=current["role"],
                endpoint=prior["arm"],margin=current["margin"],native_margin=prior["margin"],
                delta=current["margin"]-prior["margin"],first_changed=int(a["first_token"]!=b["first_token"]),
                text_changed=int(a["text"]!=b["text"]),tie=int(a["bf16_tie"]),native_tie=int(b["bf16_tie"]),
                library_changed=int(a["library_token"]!=b["library_token"]))


def run(root,stage,out):
    root,out = root.resolve(),out.resolve()
    assert not out.exists() and out.parent==root/"summary" and Path(stage).name==stage
    src = root.parent/rd.PARENT
    pairs,items,questions,data = anchors(root,src)
    cfg = root/f"config/{stage}.queue.json"
    queue = load(cfg)
    snap = root/f"provenance/{stage}/source.json"
    assert digest(snap)==queue["source_hash"] and queue["run"]==str(root) and queue["stage"]==stage
    archive = load(snap)["files"]
    assert archive["e002/inc_mass_check.py"]==digest(__file__)
    files,seen,replays,numerics = {},set(),[],[]
    layers = defaultdict(list)
    index = []
    jobs = [job for job in queue["jobs"] if job["cmd"][0]=="e002.inc_mass"]
    assert len(jobs)==8
    for job in jobs:
        shard = root/"work"/stage/job["name"]
        split,path,meta = shard/"pairs.json",shard/"answers/mass.jsonl",shard/"provenance/mass.json"
        ids = load(split)
        assert len(ids)==len(set(ids))==job["n"] and seen.isdisjoint(ids)
        seen.update(ids)
        assert job["run"]==str(shard.resolve()) and digest(split)==job["pairs_sha256"]
        assert job["data_sha256"]==rd.MANIFEST
        last = shard/"logs/latest.json"
        end = load(last)
        cmd = ["e002.inc_mass","--source",str(src),"--pairs",str(split)]
        assert job["cmd"]==end["argv"][-len(cmd):]==cmd
        assert end["passed"] and not end["code"] and end["stage"]==stage and end["name"]==shard.name
        assert load(meta)==work.metadata(src,split)
        assert all(archive[k]==v for k,v in load(meta)["files"].items())
        timing = shard/"logs/timing.jsonl"
        final = read_lines(timing)[-1]
        fp = digest(meta)
        assert final["status"]=="passed" and final["event"]=="end" and final["fingerprint"]==fp
        assert final["notes"]==dict(expected=len(ids)*14+4,answers_sha=digest(path))
        rows = read_lines(path)
        expected = [(pid,role,arm) for pid in ids for role in ("normal","visible")
                    for arm in (*work.de.ARMS,*work.REPLAY) if arm not in work.REPLAY or pid==ids[0]]
        assert [(x["pair_id"],x["role"],x["arm"]) for x in rows]==expected
        assert final["counts"]["previous"]+final["counts"].get("generations",0)==len(rows)
        files[str(path)] = dict(meta=fp,sha256=digest(path),rows=len(rows),timing=digest(timing),
                                last=digest(last),log=digest(end["log"]))
        for no,x in enumerate(rows,1):
            a,q = x["arm"],x["question_id"]
            assert x["fingerprint"]==fp and x["test"]=="inc-mass"
            rd.validate(x,questions[q])
            prior = data[q]["010"]
            h = x["mass"]
            assert x["input"]==prior["input"] and x["selection"]==prior["selection"]
            for k in ("full_hash","prefix_sha256","A_sha256","thin_columns"):
                assert h[k]==prior["readers"][k]
            index.append(dict(file=str(path),line=no,question_id=q,pair_id=x["pair_id"],arm=a))
            if a in work.REPLAY:
                rd.check_trace(a,h,x["answer"]["steps"])
                replays.append(rd.recheck(x,data[q][a]))
                if a=="010":
                    assert h["Q_sha256"]==prior["readers"]["Q_sha256"]
                continue
            z = validate(a,h,x["answer"]["steps"])
            layers[a].append(z)
            assert a not in data[q]
            data[q][a] = x
            if a in ("SS","FF"):
                numerics.append(bridge(a,x,data[q]["000" if a=="SS" else "010"]))
    assert seen==set(pairs) and len(replays)==32 and len(numerics)==720 and len(index)==2552
    assert all(set(v)==set(ARMS) for v in data.values())
    checks = []
    for a in work.de.ARMS:
        values = np.stack(layers[a])
        assert values.shape==(360,28,len(COLS))
        for i,k in enumerate(COLS):
            x = values[:,:,i]
            checks.append(dict(arm=a,metric=k,avg=x.mean(),minimum=x.min(),maximum=x.max(),
                               active_rows=(x>0).sum(),rows=x.size))
    tables = compute(data,questions,pairs,items)
    out.mkdir()
    for k,rows in dict(tables,replay=replays,bridge=numerics,checks=checks,questions=index).items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(module=digest(__file__),worker=digest(work.__file__),
        scorer=digest(score.__file__),manifest=rd.MANIFEST,readers=SOURCE,stage=stage,
        queue=digest(cfg),source=digest(snap),shards=files,n=180,arms=list(ARMS),
        replays=len(replays),generated=len(index),borrowed=720,
        sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(replays),"exact replays",len(numerics),"comparisons",len(index),"generated")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True)
    for arg in ("root","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    run(**vars(parser.parse_args()))
