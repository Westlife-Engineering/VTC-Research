"""CPU audit for the A10 transplants. Only pure endpoints have task labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from . import inc_carrier as work, inc_surround as a9
from .cohort import Sample, view_key
from .config import digest, run_dir, YES, NO
from .features import TAPS
from .inc_account import table
from .inc_source_swap_check import layout, tokenizer, verify_decode
from .inc_surround_check import consensus, positions, check_lineage, load
from .runlog import tensor_digest, write_json

DENSE=tuple(a+b for a in "VNT" for b in "VNT")
SHORT=("v","n")
GRID=list(range(576))
SUPPORTS=("R1","R2")


def controls(pairs):
    groups=defaultdict(list)
    for k,p in pairs.items():
        groups[p["product"],p["camera"]].append(k)
    assignment={}
    for group in groups.values():
        g=sorted(group)
        assert len(g)>=3
        for first,second,third in zip(g[-1:]+g[:-1],g,g[1:]+g[:1],strict=True):
            assert len({first,second,third})==3
            assignment[second]=(third,first)
    assert set(assignment)==set(pairs)=={k[0] for k in assignment.values()}=={k[1] for k in assignment.values()}
    return assignment


def load_input(sample,q,sup,sid,old):
    view=q["view_id"]
    path=sample.run.parent/"cache"/("features" if sup=="R1" else "features-r2")/"qwen"/(view_key(view)+".pt")
    src=digest(path)
    x=torch.load(path,map_location="cpu",weights_only=True)
    assert x["view_id"]==view and x["support"]==sup and x["support_view_id"]==sid
    assert x["image"]==sample.items[view]["image_sha256"] and tuple(x["taps"])==TAPS
    assert x["manifest"]==sample.manifest_sha256 and x["z"].dtype==torch.bfloat16 and x["z"].shape==(576,3584)
    assert torch.isfinite(x["z"]).all()
    idx=consensus(x["dev"])
    for label in a9.PARENTS:
        sel=old[label,q["question_id"]][0]["selection"]
        assert sel["source_hash"]==src and sel["source"]==str(path)
        assert sel["support_view_id"]==sid and sel["support"]==sup
        if label.endswith(".full"):
            assert sel["row_hashes"][0]==x["ref_z"]
        if label.startswith("core12"):
            assert sel["query_cells"]==idx
    return x["z"],idx,dict(view_id=view,sha256=src)


def angle(a,b):
    u,v=a.double(),b.double()
    den=u.norm(dim=-1)*v.norm(dim=-1)
    assert den.min()>0
    return torch.acos(((u*v).sum(-1)/den).clamp(-1,1))


def prepare(sample,sup,pair,other,blind,parents):
    q,z,idx,trace={},{},{},{}
    sid=pair["support"][sup]
    assert sid==other["support"][sup]==blind["support"][sup]
    members=dict(V=pair["visible"],N=pair["normal"],T=other["normal"],B=blind["visible"])
    assert len({m["group_id"] for m in members.values()})==4
    for origin,view in members.items():
        q[origin],=[item for item in sample.questions_of(view["view_id"]) if item["kind"]=="binary"]
        item=q[origin]
        assert (item["product"],item["camera"])==(pair["product"],pair["camera"])
        z[origin],idx[origin],trace[origin]=load_input(sample,item,sup,sid,parents)
    assert len({(x["body"],x["prompt"],x["max_new_tokens"]) for x in q.values()})==1
    for label in a9.PARENTS:
        assert len({tuple(parents[label,d["question_id"]][0]["selection"]["row_hashes"][:2])
                    for d in q.values()})==1
    changes={}
    for a,b in ("VN","VT","NT"):
        changed=(z[a]!=z[b]).any(-1)
        assert int(changed.sum())==576, (pair["pair_id"],sup,a,b,int(changed.sum()))
        changes[a+b]=angle(z[a],z[b])
    return q,z,idx,trace,changes


def hashes(z,indices):
    result={}
    for side in "VNT":
        result["all",side*2]=tensor_digest(z[side])
    for mask in ("V","N","B"):
        take=indices[mask]
        for m in SHORT:
            result[mask,m]=tensor_digest(z[m.upper()][take])
        # Independent selector over all original physical rows.
        where=torch.zeros(576,1,dtype=torch.bool)
        where[take]=True
        assert int(where.sum())==12
        for a,b in itertools.permutations("VNT",2):
            result[mask,a+b]=tensor_digest(torch.where(where,z[a],z[b]))
    assert len(result)==27
    return result


def check_pair(sample,parents,sup,pair,other,blind,stream,fp,counts,replay,lm):
    q,z,idx,trace,changes=prepare(sample,sup,pair,other,blind,parents)
    values=hashes(z,idx)
    full,template,dense_pos,endpoint=layout(lm,"qwen",q["V"]["body"])
    texts=full["text_tokens"]
    sid=pair["support"][sup]
    pid=pair["pair_id"]
    answers,seen={},{}
    variant="r2" if sup=="R2" else "base"
    for rm,mask,mode in work.DESIGN:
        key=(pid,rm,mask,mode)
        row=json.loads(next(stream))
        assert tuple(row["key"])==key and row["target_id"]==pid and row["status"]=="passed"
        assert row["arm"]==".".join(key[1:]) and row["test"]=="inc-carrier" and row["fingerprint"]==fp
        question=q[mode[0].upper()]
        qid=question["question_id"]
        assert row["asked_id"]==row["question_id"]==qid and row["support"]==sup and row["variant"]==variant
        assert row["mixed"]==(len(mode)==2 and mode[0]!=mode[1])
        pure=mode in ("VV","NN","TT")
        assert (mask=="all")==pure
        short=mode in SHORT
        indices=idx[mask] if short else GRID
        anchors=GRID if rm=="full" else list(range(0,576,6))
        if rm=="pool":
            anchors=[j for j in anchors if (j//24)%6==0]
        pos=positions(anchors,indices,texts)
        expected=dict(full,rows_ref=len(anchors),rows_query=len(indices),length=int(pos.size(2)),
                      query_index="all" if not short else [593+i for i in indices])
        assert row["input"]==expected
        first=parents["pp."+rm,qid][0]["selection"]["row_hashes"][0]
        shape=[first,tensor_digest(torch.tensor(anchors)),values[mask,mode],tensor_digest(torch.tensor(indices))]
        meta=dict(inputs=trace,support=sup,support_view_id=sid,mask=mask,mode=mode,
                  reference=rm,row_hashes=shape,template_sha256=template,core=None if pure else idx[mask],
                  pos_sha256=tensor_digest(pos),endpoint=endpoint)
        assert row["selection"]==meta and endpoint==int(pos.max())
        if rm=="full" and not short:
            assert meta["pos_sha256"]==dense_pos
        old=None
        if pure or short and mask==mode.upper():
            old=parents[("pp." if pure else "core12.")+rm,qid]
            assert old[0]["selection"]["row_hashes"]==shape
            assert old[0]["selection"]["pos_sha256"]==meta["pos_sha256"]
        category=check_lineage(row,old,replay)
        dedup=(qid,tuple(shape),meta["pos_sha256"])
        if row["duplicate"] is not None:
            assert category=="new" and row["seconds"]==0
            old_key,base=seen[dedup]
            assert tuple(row["duplicate"])==old_key
            assert all(row[k]==base[k] for k in ("answer","scores","margin","support","input","body_sha256"))
            category="duplicates"
        seen.setdefault(dedup,(key,row))
        counts[category]+=1
        grade=verify_decode(row,question,lm)
        assert grade["m"]==row["margin"]
        answers[rm,mask,mode]=dict(m=grade["m"],pred=grade["pred"] or "invalid",
            valid=int(not grade["invalid"]),strict=grade["strict"] or "invalid",period=grade["period"] or "invalid",
            library={YES:"Yes",NO:"No"}.get(grade["library"],"invalid"),tie=int(grade["tie"]),
            changed=int(grade["changed_tie"]),category=category)
    raw=sample.items[q["V"]["view_id"]]
    cov=np.asarray(raw["coverage"],float).ravel()
    assert cov.size==576 and 0<cov.sum() and np.isfinite(cov).all() and np.min(cov)>=0
    design,events=[],[]
    for mask in ("V","N","B"):
        cells=idx[mask]
        is_core=np.isin(GRID,cells)
        common=dict(support=sup,pair_id=pid,product=pair["product"],camera=pair["camera"],
                    batch=pair["batch"],bin=raw["area_bin"],code=raw["defect_code"],
                    donor_id=other["pair_id"],blind_id=blind["pair_id"],mask=mask,
                    core=json.dumps(cells),coverage=float(cov[cells].sum()/cov.sum()))
        unit=dict(common,unselected=int(np.sum(cov[~is_core]>0)),actual_core=12,actual_rest=564,
                  overlap_V=len(set(cells)&set(idx["V"])),overlap_N=len(set(cells)&set(idx["N"])))
        for name,x in changes.items():
            unit[name+"_core"]=float(x[is_core].mean())
            unit[name+"_rest"]=float(x[~is_core].mean())
        design.append(unit)
        for rm in ("pool","full"):
            for mode in (*DENSE,*SHORT):
                m="all" if len(mode)==2 and mode[0]==mode[1] else mask
                events.append(dict(common,reference=rm,mode=mode,**answers[rm,m,mode]))
    assert len(events)==66
    return events,design


def shard(root,stage,sample,job,files):
    run=Path(job["run"]).resolve(strict=True)
    split,info=run/"pairs.json",run/"provenance/carrier.json"
    spec,last=load(info),load(run/"logs/latest.json")
    ids=load(split)
    sup=spec["support"]
    cmd=["e002.inc_carrier","--source",str(sample.run),"--pairs",str(split),
         "--cache",str(root/"cache"),"--support",sup]
    assert sup in SUPPORTS and run==root/"work"/stage/job["name"]
    assert job["name"]==last["name"] and last["passed"] and last["code"]==0
    assert last["stage"]==stage and cmd==job["cmd"]==last["argv"][-len(cmd):]
    assert Path(last["log"]).resolve(strict=True).parent==run/"logs"
    assert len(ids)==len(set(ids))==job["n"]>0 and digest(split)==job["pairs_sha256"]
    assert job["data_sha256"]==spec["manifest"]==sample.manifest_sha256
    assert spec==work.metadata(sample.run,split,root/"cache",sup)
    assert all(files[k]==v for k,v in spec["files"].items())
    file=run/"answers/carrier.jsonl"
    fp=digest(info)
    end=json.loads((run/"logs/timing.jsonl").read_text().splitlines()[-1])
    records=54*len(ids)
    assert end["name"]=="inc-carrier" and end["event"]=="end" and end["status"]=="passed"
    assert end["fingerprint"]==fp and end["notes"]["answers_sha"]==digest(file)
    assert end["notes"]["replay_pair"]==ids[0] and end["notes"]["expected"]==records
    assert end["counts"]["previous"]+end["counts"].get("records",0)==records
    return ids,file,fp,end["notes"]["answers_sha"]


def audit(root,wave,out):
    torch.set_num_threads(1)
    assert not out.exists()
    src=root/"dataset"
    sample=Sample(src)
    pairs={p["pair_id"]:p for p in sample.pairs}
    assert len(pairs)==len(sample.pairs)==720
    index=controls(pairs)
    cohort=root/"config/all.json"
    assert sorted(load(cohort))==sorted(pairs)
    config=root/f"config/{wave}.queue.json"
    snapshot=root/f"provenance/{wave}/source.json"
    queue=load(config)
    assert queue["stage"]==wave and queue["run"]==str(root) and queue["source_hash"]==digest(snapshot)
    files=load(snapshot)["files"]
    lm=tokenizer("qwen")
    rows,geo,shards,counts=[],[],{},Counter()
    for s in SUPPORTS:
        controls_read=a9.parents(root,s,set(pairs),sample.manifest_sha256)
        seen=set()
        for job in queue["jobs"]:
            if job["cmd"][-1]!=s:
                continue
            ids,file,fp,sha=shard(root,wave,sample,job,files)
            assert set(ids)<=pairs.keys() and not seen.intersection(ids)
            seen.update(ids)
            with file.open() as stream:
                for j,pid in enumerate(ids):
                    donor,blind=index[pid]
                    events,change=check_pair(sample,controls_read,s,pairs[pid],pairs[donor],
                                             pairs[blind],stream,fp,counts,j==0,lm)
                    rows.extend(events)
                    geo.extend(change)
                assert next(stream,None) is None
            shards[str(file)]=dict(sha256=sha,pairs=len(ids),rows=len(ids)*54,fingerprint=fp)
            print("accepted",job["name"],len(ids),flush=True)
        assert seen==pairs.keys()
        del controls_read
    assert len(shards)==len(queue["jobs"])
    assert len(rows)==95040 and len(geo)==4320 and counts["new"]+counts["duplicates"]==63360
    assert counts["replays"]==len(shards)*10 and counts["reused"]+counts["replays"]==14400
    assert sum(counts.values())==77760
    grouped=defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in ("support","reference","mask","mode"))].append(row)
    summary=[]
    for key,block in sorted(grouped.items()):
        assert len(block)==720
        state=dict(zip(("support","reference","mask","mode"),key))
        state.update(n=len(block),mean_m=float(np.mean([z["m"] for z in block])),
                     ties=sum(z["tie"] for z in block),library_changes=sum(z["changed"] for z in block))
        for col in ("pred","period","strict","library"):
            for name in ("Yes","invalid"):
                state[col+"_"+name]=sum(z[col]==name for z in block)
        summary.append(state)
    out.mkdir(parents=True,exist_ok=False)
    checks={}
    for name,data in (("cases",rows),("geometry",geo),("main",summary)):
        file=out/(name+".csv")
        table(file,data)
        checks[file.name]=digest(file)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),source=str(src),
        manifest=sample.manifest_sha256,cohort=digest(cohort),waves=[wave],shards=shards,counts=dict(counts),
        queue=digest(config),snapshot=digest(snapshot),parent=a9.AUDIT,identity=a9.CORNERS,
        n=len(pairs),rows=len(rows),scope="A10 mixed inputs have no truth. Only margins and answer changes. "
        "VV, NN and TT controls broadcast to three masks after verification. Angular distances in radians.",
        modules={k:digest(Path(__file__).with_name(k+".py")) for k in (
              "inc_carrier_check","inc_surround_check","inc_source_swap_check","inc_score","scoring")},
        sha=checks,passed=True))
    print(out,counts,len(rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave",required=True)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    root=run_dir()
    audit(root,args.wave,args.out or root/"summary/carrier")
