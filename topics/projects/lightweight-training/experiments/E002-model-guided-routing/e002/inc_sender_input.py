"""V1. Third-image allocation and unchanged endpoints available from S9, S10 and C2."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import shlex
import sys

import torch

from . import inc_cascade_check as c, inc_restore_check as prior, inc_subspace as b8
from .cohort import Sample
from .config import digest
from .inc_account import table
from .inc_decode_path import anchor,design
from .inc_fuse import read,require,sha
from .runlog import tensor_digest,write_json

RECEIVERS = "VNO"
MODELS = ("ad","qwen")
SUPPORTS = ("R1","R2")
FIELDS = ("support","support_view_id","row_hashes","template_sha256","pos_sha256","endpoint","embeds_sha256")


def cycle(pairs):
    groups = defaultdict(list)
    for i,p in pairs.items():
        require(i==p["pair_id"],"wrong pair key")
        groups[p["product"],p["camera"]].append(i)
    other = {}
    for ids in groups.values():
        require(len(ids)==4,"expected four pairs per product/camera")
        g = sorted(ids)
        for i,j in zip(g,g[1:]+g[:1],strict=True):
            require(pairs[i]["support"]==pairs[j]["support"] and i!=j,"one-shot support or cycle")
            other[i] = j
    require(set(other.values())==set(pairs),"not a permutation")
    return other


def receivers(p,q):
    require(p["pair_id"]!=q["pair_id"] and all(p[k]==q[k] for k in ("support","product","camera")),
            "receiver mismatch")
    objects = (p["visible"],p["normal"],q["normal"])
    views = [o["view_id"] for o in objects]
    require(len(set(views+list(p["support"].values())))==5 and len({o["group_id"] for o in objects})==3,
            "reused donor")
    return dict(zip(RECEIVERS,views,strict=True))


def baselines(root,proof,entries,old,raw):
    parents = {}

    def include(source,row):
        m,s,v = (row[k] for k in ("model","support","view_id"))
        ref = entries[m,s,v]
        sel = {k:row["selection"][k] for k in FIELDS}
        require(row["status"]=="passed" and sel["support_view_id"]==ref["ref"]
                and sel["row_hashes"][0]==ref["ref_z_sha"] and sel["support"]==s,"reference alignment")
        data = dict(source=source,key=row["key"],selection=sel,content={k:row[k] for k in b8.KEEP})
        key = m,s,v,sel["row_hashes"][3]
        match = parents.setdefault(key,data)
        require(match["selection"]==sel and match["content"]==data["content"],"conflicting natural endpoints")

    for k in sorted(old):
        include("isolate",raw[k,"u","a"])
    # S10 emits only newly encountered U shapes. Reused copies remain in S9 or earlier in this loop.
    for stage,folder,filename in (("restore01","restore","restore"),("decodepath01","decode-path","decode-path")):
        info = c.load(root/f"summary/{folder}/audit.json",proof)
        require(info["manifest"]==c.X_MANIFEST and info["n"]==351 and info["stage"]==stage,"earlier run")
        shards = sorted((root/"work"/stage).glob(f"*/answers/{filename}.jsonl"))
        require(len(shards)==32,"missing prior shards")
        for path in shards:
            require(path.resolve()==path and digest(path)==info["inputs"][str(path)],"prior file hash")
            proof[str(path)] = info["inputs"][str(path)]
            with path.open("rb") as stream:
                for line in stream:
                    z = json.loads(line)
                    if stage=="restore01":
                        if z["arm"]=="u" and z["variant"]=="a" and z["peer"]:
                            include(folder,z)
                    elif z["arm"] in ("aa","cc") and z["variant"]=="r" and z["origin"]=="new":
                        ak = z["model"],anchor(z["pair_id"]),z["view_id"]
                        # A reordering can be physically identical to unmodified U. Do not assume it is.
                        delta = old[ak]["trace"]["delta"]["r"+z["region"]]["z"]
                        if not delta["changed_cells"]:
                            include(folder,z)
    return parents


def visit(pairs,graph):
    nxt = cycle(pairs)
    for i in sorted(nxt):
        if (i,"R1") not in graph:
            continue
        j = nxt[i]
        s = anchor(i)
        t = graph[i,s][0]
        views = receivers(pairs[i],pairs[j])
        vi = tensor_digest(torch.tensor(t["readable"]))
        common = graph[i,"R1"][0]["placebo"]==graph[i,"R2"][0]["placebo"]
        require(t["pair_id"]==i and not t["peer"] and t["support_id"]==pairs[i]["support"][s],"partition")
        yield i,j,s,common,t,views,vi


def prepare(root):
    proof = {}
    pairs,groups,h = c.cohort(root/"dataset/data",proof)
    sample = Sample(root/"dataset")
    require(h==c.X_MANIFEST==sample.manifest_sha256 and len(groups)==720,"X manifest")
    graph = design.index(root)
    audit = c.load(root/"summary/restore-input/audit.json",proof)
    require(sha(read(root/"summary/restore-input/inputs.jsonl",proof))==audit["sha"]["inputs.jsonl"],"graph")
    entries,old,raw = prior.parents(root,graph,proof)
    prior_rows = baselines(root,proof,entries,old,raw)
    rows = []
    counts = Counter()
    for i,j,a,same,t,views,vi in visit(pairs,graph):
        sg = {sample.support_rows[v]["group_id"] for v in pairs[i]["support"].values()}
        require(len(sg)==2 and not sg & {sample.items[v]["group_id"] for v in views.values()},"support leak")
        for m in MODELS:
            for s in SUPPORTS:
                for r,v in views.items():
                    uid = i if r!="O" else j
                    item = sample.items[v]
                    require(item["pair_id"]==uid and item["role"]==("visible" if r=="V" else "normal")
                        and entries[m,s,v]["ref"]==pairs[i]["support"][s],"question or support")
                    parent = prior_rows.get((m,s,v,vi))
                    if r!="O" and (s==a or same):
                        require(parent and parent["source"]=="isolate","missing S9 endpoint")
                    if parent:
                        require(parent["content"]["pair_id"]==uid and parent["content"]["view_id"]==v
                            and parent["content"]["input"]["rows_query"]==len(t["readable"]),"parent endpoint")
                    rows.append(dict(pair_id=i,peer=j,anchor=a,model=m,support=s,receiver=r,view_id=v,
                                     vi=vi,parent=parent))
                    counts[m,s,r,parent["source"] if parent else "fresh"]+=1
    require(len(rows)==4212 and len({z["peer"] for z in rows})==351,"receiver coverage")
    report = [dict(model=m,support=s,receiver=r,source=f,n=n) for (m,s,r,f),n in sorted(counts.items())]
    return proof,rows,report


def payload(rows):
    return "".join(json.dumps(z,sort_keys=True,allow_nan=False)+"\n" for z in rows).encode()


def index(root,proof=None):
    folder = root/"summary/sender-input"
    registry = {} if proof is None else proof
    meta = c.load(folder/"audit.json",registry)
    value = read(folder/"sources.jsonl",registry)
    require(meta["stage"]=="sender-input" and meta["manifest"]==c.X_MANIFEST and meta["n"]==351
            and sha(value)==meta["sha"]["sources.jsonl"] and meta["module"]==digest(__file__),"sender parents")
    data = {(z["pair_id"],z["model"],z["support"],z["receiver"]):z for z in map(json.loads,value.splitlines())}
    require(len(data)==4212,"coverage")
    if proof is not None:
        inputs,rows,summary = prepare(root)
        require(meta["inputs"]==inputs and payload(rows)==value and summary==meta["endpoints"],"source replay")
        proof.update(inputs)
    return data


def save(root,out):
    require(__debug__ and out==root/"summary/sender-input" and not out.exists(),"private summary")
    proof,rows,report = prepare(root)
    out.mkdir()
    (out/"sources.jsonl").write_bytes(payload(rows))
    table(out/"endpoints.csv",report)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),inputs=proof,
        stage="sender-input",manifest=c.X_MANIFEST,n=351,module=digest(__file__),
        modules={str(q.__file__):digest(q.__file__) for q in (prior,b8,c,design)},
        sha={k:digest(out/k) for k in ("sources.jsonl","endpoints.csv")},endpoints=report))
    print(out,len(rows),Counter(z["parent"]["source"] if z["parent"] else "fresh" for z in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
