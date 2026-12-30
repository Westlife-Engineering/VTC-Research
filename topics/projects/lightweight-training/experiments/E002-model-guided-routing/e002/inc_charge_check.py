"""L10. Read the complete W crossing, validate both slot sources and score the observed responses."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shlex
import sys

from . import inc_charge as worker,inc_charge_design as design,inc_ownership_check as l9
from .cohort import Sample
from .config import digest
from .inc_account import table,verify_source
from .inc_cascade_check import load
from .inc_fuse import cohort,require,read,sha
from .runlog import write_json

SPECS={"qwen":[("all28","00"),("global","00"),("full","00"),("all28","11"),("global","11"),("full","11")],
       "ad":[("ad","00"),("ad","11"),("paired","00"),("paired","01"),("paired","10"),("paired","11")]}


def join_cross(selections):
    """Recover the byte identity of every path, including retained second-image content."""
    o={c:selections["paired",c] for c in ("00","01","10","11")}
    e,d=o["00"],o["11"]
    require(e["raw_hashes"][0]!=d["raw_hashes"][0] and e["raw_hashes"][1]==d["raw_hashes"][1]
            and all(x!=y for x,y in zip(e["tower_comparison"],d["tower_comparison"],strict=True)),
            "both real images must affect the comparison")
    for arm in ("00","11"):
        z=selections["ad",arm]
        require(all(z[k]==o[arm][k] for k in ("ref_features","query_features","raw_hashes","tower_comparison",
                   "ref_pixels","query_pixels","ref_anchors","query_cells")),"deletion control drift")
    for arm,z in o.items():
        raw=o[arm[0]*2]
        other=o[arm[1]*2]
        require(all(z[k]==raw[k] for k in ("ref_features","query_features","ref_pixels","query_pixels",
                    "raw_hashes","ref_anchors","query_cells","tower_comparison","support_view_id"))
                and all(z[k]==e[k] for k in ("template_sha256","pos_sha256","endpoint","query_view_id"))
                and z["comparison_pixels"]==other["ref_pixels"]
                and z["comparison_view_id"]==other["support_view_id"]
                and z["comparison_hashes"]==other["tower_comparison"]
                and z["row_hashes"][1::2]==[l9.AD_INDEX]*2
                and z["row_hashes"][2]==other["row_hashes"][2]
                and l9.SHA.fullmatch(z["row_hashes"][0]),"raw/compare sources")
    require(len({z["row_hashes"][0] for z in o.values()})==4 and
            len({z["embeds_sha256"] for z in o.values()})==4,"nonunique crossing")


def verify(z,q,donor,model,route,cell,fp,cells,g,lm,pixels,bank,repeat):
    key=q["question_id"]
    did=donor["pair_id"]
    raw=donor["visible" if cell[0]=="1" else "normal"]["view_id"]
    cmp=donor["visible" if cell[1]=="1" else "normal"]["view_id"] if route=="paired" else None
    s="E" if cell[0]=="0" else "D"
    sel=z["selection"]
    require(z["key"]==[route,cell,key,did] and z["status"]=="passed" and z["test"]=="inc-charge" and
            z["fingerprint"]==fp and z["model"]==model and z["arm"]==route and z["variant"]==cell and
            z["diagnostic"] is True and z["donor_id"]==sel["donor_id"]==did and
            z["question_id"]==z["asked_id"]==key and z["support"]==s==sel["support"] and
            sel["support_view_id"]==raw and sel["query_view_id"]==q["view_id"] and
            sel["comparison_view_id"]==cmp and sel["comparison_pixels"]==(pixels[cmp]["sha0"] if cmp else None),
            "question, role or provenance")
    require("reused_from" not in z and 0<=z["seconds"]<math.inf,"fresh generation")
    require(z["repeat"]==(worker.l9.output(z) if repeat else None),"first generation replay")
    info,template,pos,end=(l9.paired_layout(lm,q["body"]) if route=="paired" else
                         l9.gain.coordinates(lm,model,q["body"],tuple(cells)))
    require(z["input"]==info and sel["endpoint"]==end and sel["template_sha256"]==template and
            sel["pos_sha256"]==pos and sel["query_cells"]==cells and l9.SHA.fullmatch(sel["embeds_sha256"])
            and sel["ref_anchors"]==(l9.gain.POOL if route in ("all28","global") else l9.gain.ALL)
            and sel["g16"]==g and (sel["geometry"] is not None)==(route=="all28") and
            sel["comparison"]=={"ad":"off","paired":"qry"}.get(route,"absent"),"coordinates, template or budget")
    if cell in ("00","11"):
        l9.physical(sel,model,route,raw,q["view_id"],pixels,bank)
    else:
        key=(model,template,pos,sel["embeds_sha256"])
        rows=(model,template,pos,*sel["row_hashes"])
        require(key not in bank and rows not in bank,"duplicated swapped input")
        bank[key]=bank[rows]=True
        stamp=("crossed",raw,cmp)
        require(bank.setdefault(stamp,sel["row_hashes"][0])==sel["row_hashes"][0],"first slot hash drift")
    return l9.readings(z,q,lm)


def shard(root,stage,job,files,proof,sample,trials):
    folder=Path(job["run"])
    require(folder.resolve()==folder==root/"work"/stage/job["name"],"private job")
    part=load(folder/"pairs.json",proof)
    cfg=folder/"provenance/charge.json"
    meta=load(cfg,proof)
    fp,model=proof[str(cfg)],meta["model"]
    cmd=["e002.inc_charge","--source",str(root/"dataset"),"--pairs",str(folder/"pairs.json"),"--model",model]
    require(cmd==job["cmd"] and job["data_sha256"]==design.MANIFEST and proof[cmd[4]]==job["pairs_sha256"]
            and len(part)==len(set(part))==job["n"]>0 and
            meta==worker.metadata(sample,folder/"pairs.json",model,files) and
            meta["specs"]==[list(x) for x in SPECS[model]],"command and provenance")
    latest=load(folder/"logs/latest.json",proof)
    log=Path(latest["log"])
    require(latest["passed"] and latest["code"]==0 and latest["name"]==folder.name and latest["stage"]==stage
            and latest["argv"][-len(cmd):]==cmd and log.resolve().parent==folder/"logs" and log.is_file()
            and load(log.with_suffix(".json"),proof)==latest,"worker exit")
    end=json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    path=folder/"answers/charge.jsonl"
    lines=read(path,proof).splitlines()
    n=sum(len(trials[i]) for i in part)
    counts=end["counts"]
    require(end["event"]=="end" and end["status"]=="passed" and end["name"]=="inc-charge" and
            end["fingerprint"]==fp and end["pid"]==latest["pid"] and counts["pairs"]==len(part)
            and counts["records"]==counts["generations"]==len(lines)==12*n and counts["replays"]==12
            and counts["images"]==2*(len(part)+n) and counts["vision"]==(0 if model=="ad" else counts["images"])
            and counts.get("paired_tower",0)==(4*n if model=="ad" else 0)
            and end["notes"]==dict(n=12*n,answers=proof[str(path)]),"ledger")
    return path,part,model,fp,counts,lines


def run(root,stage,out):
    root,out=root.resolve(strict=True),out.resolve()
    require(__debug__ and stage=="charge01" and out==root/"summary/charge" and not out.exists(),"fresh W")
    proof={}
    source=root/"dataset"
    pairs,groups,h=cohort(source/"data",proof)
    require(h==design.MANIFEST and len(groups)==2160 and len(pairs)==1080,"W")
    sample=Sample(source)
    spec=load(root/f"config/{stage}.queue.json",proof)
    require(spec["stage"]==stage and spec["run"]==str(root),"queue provenance")
    snap=verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")]=snap["tar_sha256"]
    trials,pixels,blocks=design.index(root)
    audit=root/"summary/charge-design/audit.json"
    measured=load(audit,proof)
    for k,v in measured["sha"].items():
        p=audit.parent/k
        require(digest(p)==v,"input file")
        proof[str(p)]=v
    expected={(m,pid) for m in SPECS for pid in trials}
    require(len(expected)==530 and len(blocks)==274 and sum(map(len,trials.values()))==813,"design")
    bank,shards,seen,rows,counts={},{},set(),[],Counter()
    models={m:l9.tokenizer(m) for m in SPECS}
    for job in spec["jobs"]:
        path,part,model,fp,ledger,lines=shard(root,stage,job,snap["files"],proof,sample,trials)
        lm=models[model]
        shards[str(path)]=dict(sha256=proof[str(path)],metadata=fp,model=model,counts=ledger)
        counter=Counter()
        stream=enumerate(lines,1)
        for pid in part:
            p=pairs[pid]
            require((model,pid) in expected and (model,pid) not in seen,"receiver")
            seen.add((model,pid))
            for did in trials[pid]:
                donor=pairs[did]
                require(did!=pid and all(donor[k]==p[k] for k in ("camera","product")),"block")
                replay=(pid==part[0] and did==trials[pid][0])
                for role in ("normal","visible"):
                    view=p[role]["view_id"]
                    q=sample.by_question[view+"::binary"]
                    selections={}
                    choices,g=dict(ad=l9.gain.ALL,paired=l9.gain.ALL),None
                    for route,cell in SPECS[model]:
                        line,b=next(stream)
                        z=json.loads(b)
                        sel=z["selection"]
                        if route=="all28":
                            choices,g=l9.gain.geometry(sel["geometry"])
                        value=verify(z,q,donor,model,route,cell,fp,choices[route],g,lm,pixels,bank,replay)
                        selections[route,cell]=sel
                        counter.update(generated_tokens=value["steps"],replays=int(replay),
                                       replay_tokens=int(replay)*value["steps"],generations=1)
                        rows.append(dict(pair_id=pid,donor_id=did,product=p["product"],camera=p["camera"],
                            code=p["code"],donor_code=donor["code"],bin=p["bin"],donor_bin=donor["bin"],
                            role=role,view_id=view,question_id=q["question_id"],ref_view_id=sel["support_view_id"],
                            comparison_view_id=sel["comparison_view_id"],route=route,cell=cell,model=model,
                            g16=g,rows_ref=z["input"]["rows_ref"],rows_query=z["input"]["rows_query"],
                            ref_hash=sel["row_hashes"][0],query_hash=sel["row_hashes"][2],line=line,
                            shard=job["name"],row_sha256=sha(b),**value))
                    if model=="ad":
                        join_cross(selections)
        require(next(stream,None) is None and all(ledger[k]==v for k,v in counter.items()),"ledger coverage")
        counts.update(counter)
    require(seen==expected and len(rows)==19512==counts["generations"] and counts["replays"]==12*len(shards),
            "complete W")
    out.mkdir()
    table(out/"cases.csv",rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=h,source=str(source),n=len(trials),
        stage=stage,inputs=proof,shards=shards,sha={"cases.csv":digest(out/"cases.csv")},counts=dict(counts),
        module=digest(__file__),parser=digest(l9.__file__),geometry=digest(l9.gain.__file__),
        scope="Diagnostic W only. First slot switches from E to D. No accuracy assigned to changed slots. "
              "The first bit selects raw reference rows. The second selects both comparison spans. "
              "Natural endpoints are reassembled, crossed rows are checked in the worker."))
    print(out,len(rows),dict(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",default="charge01")
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
