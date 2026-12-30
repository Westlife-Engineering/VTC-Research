"""J10. Verify cross-support generations against both real-input controls."""
import argparse
import json
from pathlib import Path
import shlex
import sys

from . import inc_cascade_check as c
from . import inc_switch as worker
from .config import digest
from .inc_account import table
from .inc_score import join
from .runlog import write_json


def verify(z,selector,reader,question,companion):
    """R supplies the reference, S supplies the query. Overlap always compares S1 with S2."""
    both={selector["support"]:selector,companion["support"]:companion}
    assert set(both)==set(worker.SUP) and reader==both[reader["support"]]
    source={s:set(both[s]["selection"]["query_cells"]) for s in worker.SUP}
    assert all(len(cells)==12 for cells in source.values())
    common=len(source["R1"]&source["R2"])
    assert z["overlap"]==common
    assert z["cache"]=={s:t["selection"]["source_hash"] for s,t in both.items()}
    assert z["S"]==selector["support"] and z["R"]==reader["support"]==z["support"]
    assert z["variant"]==reader["variant"] and z["arm"]==worker.ARM
    for name,origin in (("S",selector),("R",reader)):
        s=origin["selection"]
        assert z[name+"_view"]==s["support_view_id"]
        assert z["cache"][z[name]]==s["source_hash"]
    a=z["selection"]
    assert a["row_hashes"]==reader["selection"]["row_hashes"][:2]+selector["selection"]["row_hashes"][2:]
    assert all(a[k]==selector["selection"][k] for k in ("template_sha256","pos_sha256","query_cells","query_mode"))
    assert a["ref_anchors"]==reader["selection"]["ref_anchors"]==selector["selection"]["ref_anchors"]
    assert z["input"]==selector["input"] and z["input"]["length"]==84
    if z["S"]==z["R"]:
        assert all(z[k]==selector[k] for k in ("answer","scores","margin","input"))
    else:
        assert z["S_view"]!=z["R_view"] and common<12
    return join(z,question)


def original(root,pairs,src,manifest,hashes):
    path=src/"data"
    files={name:k for k,name in (line.split() for line in c.read(path/"MANIFEST.sha256",hashes).decode().splitlines())}
    q=path/"questions.jsonl"
    raw=c.read(q,hashes)
    assert c.sha(raw)==files[q.name]
    tokens={}
    for item in map(json.loads,raw.splitlines()):
        key=item["view_id"],item["kind"]
        assert key not in tokens
        tokens[key]=item
    base=c.native(root,"core01",manifest,hashes,tokens,"short")
    assert len([k for k in base if k[2]=="binary"])==4*len(pairs)
    return tokens,base


def run(root,stage,out):
    hashes={}
    src=root/"dataset"
    pairs,_,manifest=c.cohort(src/"data",hashes)
    qs,base=original(root,pairs,src,manifest,hashes)
    seen,new,anchors=set(),{},0
    docs={}
    for support,folder in zip(worker.SUP,("direct","direct2"),strict=True):
        f=root/"summary"/folder/"audit.json"
        d=c.load(f,hashes)
        assert d["support"]==support and d["manifest"]==manifest
        docs[support]=hashes[str(f)]
    for folder,part,r,files,cmd in c.jobs(root,stage,manifest,hashes,"e002.inc_switch"):
        meta=folder/"provenance/switch.json"
        doc=c.load(meta,hashes)
        assert doc["input"]==digest(folder/"pairs.json") and doc["source"]==str(src)
        assert doc["support"]==r and doc["manifest"]==manifest and doc["cache"]==docs
        assert doc["module"]==files["e002/inc_switch.py"]==digest(worker.__file__)
        last=json.loads(c.read(folder/"logs/timing.jsonl",hashes).splitlines()[-1])
        raw=c.read(folder/"answers/switch.jsonl",hashes)
        assert last["notes"]["answers_sha"]==c.sha(raw) and last["status"]=="passed"
        for pid in part:
            assert pid in pairs and (r,pid) not in seen
            seen.add((r,pid))
        replays=set()
        for row in map(json.loads,raw.splitlines()):
            pid,s,v=row["pair_id"],row["S"],row["view_id"]
            assert row["fingerprint"]==hashes[str(meta)] and row["status"]=="passed"
            assert row["R"]==r and row["key"]==[s,r,v] and pid in part
            assert row["question_id"]==v+"::binary" and pairs[pid][row["role"]]["view_id"]==v
            other,=[u for u in worker.SUP if u!=s]
            verify(row,base[s,v,"binary"],base[r,v,"binary"],qs[v,"binary"],base[other,v,"binary"])
            if r==s:
                assert pid==part[0] and row["role"] not in replays
                replays.add(row["role"])
            else:
                assert (s,r,v) not in new
                new[s,r,v]=row
        assert replays=={"normal","visible"}
        anchors+=len(replays)
    assert len(seen)==2*len(pairs)
    rows=[]
    identical=0
    for pid,pair in sorted(pairs.items()):
        for role,side in c.SIDES.items():
            v=pair[role]["view_id"]
            key=qs[v,"binary"]
            cores={s:set(base[s,v,"binary"]["selection"]["query_cells"]) for s in worker.SUP}
            assert all(len(x)==12 for x in cores.values())
            common=len(cores["R1"]&cores["R2"])
            assert base["R1",v,"binary"]["selection"]["row_hashes"][0]!=base["R2",v,"binary"]["selection"]["row_hashes"][0]
            for s in worker.SUP:
                for r in worker.SUP:
                    old=base[r,v,"binary"]
                    if s==r or common==12:
                        item=old
                        identical+=int(s!=r)
                        if common==12:
                            assert base[s,v,"binary"]["selection"]["row_hashes"][2:]==old["selection"]["row_hashes"][2:]
                    else:
                        item=new.pop((s,r,v))
                    info=join(item,key)
                    rows.append(dict(pair_id=pid,role=side.upper(),S=s,R=r,m=info["m"],overlap=common,
                        product=pair["product"],camera=pair["camera"],view=v,first=info["first"],tie=int(info["tie"]),
                        strict=info["strict"],period=info["period"],library=info["library"],valid=int(not info["invalid"]),
                        pred=info["pred"],original=int(s==r or common==12)))
    assert not new and len(rows)==8*len(pairs)
    out.mkdir(parents=True,exist_ok=False)
    table(out/"cases.csv",rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),module=digest(__file__),inputs=hashes,
          manifest=manifest,rows=len(rows),anchors=anchors,reused_equal=identical,new=4*len(pairs)-identical,
          sha={"cases.csv":digest(out/"cases.csv")}))
    print(len(rows),"rows",anchors,"replays",identical,"off-diagonal reuses")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stage",default="switch01")
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
