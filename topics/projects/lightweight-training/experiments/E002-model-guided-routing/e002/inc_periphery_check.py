"""C4. Match the edited outside rows byte for byte to S10 before scoring either menu."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import json
from pathlib import Path
import shlex
import sys

import torch

from . import inc_periphery as w, inc_cascade_check as c, inc_terminal_check as tm
from .config import digest
from .inc_account import table,verify_source
from .inc_fuse import require,read,sha
from .runlog import tensor_digest,write_json

ALL = list(range(576))
SIDES = ("visible","normal")
NUM = {"type":243,"location":219}
N = sum(NUM.values())*2*2*2*2*2*5


def sources(root,proof):
    sample = w.Sample(root/"dataset")
    pairs,groups,h = c.cohort(root/"dataset/data",proof)
    require(h==w.X_MANIFEST==sample.manifest_sha256 and len(groups)==720 and len(pairs)==360,"X")
    tasks = w.inputs(sample)
    parent = w.history(root)
    graph = w.base.design.index(parent)
    raw = parent/"summary/restore-input/inputs.jsonl"
    require(sha(read(raw,proof))==c.load(raw.parent/"audit.json",proof)["sha"][raw.name],"S10 graph")
    audit = c.load(parent/"summary/restore/audit.json",proof)
    require(audit["stage"]=="restore01" and audit["manifest"]==h and
            audit["inputs"][str(raw)]==proof[str(raw)],"S10 parent")
    old = {}
    for name,checksum in audit["inputs"].items():
        path = Path(name)
        if path.name!="items.jsonl" or path.parents[2]!=parent/"work/restore01":
            continue
        require(path==path.resolve() and digest(path)==checksum,"S10 raw")
        proof[str(path)] = checksum
        with path.open("rb") as data:
            for line in data:
                z = json.loads(line)
                if len(z["trials"])==1:
                    continue
                k = z["model"],z["support"],z["view_id"]
                require(k not in old and z["status"]=="passed" and z["key"]==[k[2]],"S10 image")
                z["trials"] = [(x["peer"],{a:y["answers"]["u"]["selection"]["row_hashes"]
                                          for a,y in x["arms"].items()}) for x in z["trials"]]
                old[k] = z
    require(len(old)==2128,"S10 answers")
    for pool in (sample.items,sample.support_rows):
        for obj in pool.values():
            f = sample.data/obj["image"]
            proof[str(f)] = digest(f)
            require(proof[str(f)]==obj["image_sha256"],"image")
    return sample,pairs,tasks,graph,old


@lru_cache(maxsize=8192)
def packet(lm,ad,body,cells):
    full,text,stem,options = tm.template(lm,ad,body)
    require(options>0 and stem>0,"choice spans")
    pos = tm.positions(ALL,cells,text,ad)
    sel = dict(template_sha256=full,pos_sha256=tensor_digest(pos),endpoint=int(pos.max()))
    inp = dict(rows_ref=576,rows_query=len(cells),length=576+len(cells)+text,text_tokens=text,stem_tokens=stem,
               option_tokens=options,query_index=[i+(693 if ad else 593) for i in cells])
    return inp,sel


def semantic(z,q):
    def token(tok):
        return chr(tok+33) if 32<=tok<32+len(q["menu"]) else ""
    menu = q["menu"]
    scores = {menu[l]:x for l,x in z["scores"].items()}
    require(q["truth_letter"]==z["letter"] and set(scores)==set(w.questions.OPTIONS[q["kind"]]),"choices")
    return dict(pred=menu.get(z["pred"],""),first=menu.get(token(z["first"]),""),
                library=menu.get(token(z["library"]),""),correct=int(z["correct"]),invalid=int(z["invalid"]),
                tie=int(z["tie"]),changed_tie=int(z["changed_tie"]),gate=z["gate"],
                **{"score_"+k:x for k,x in scores.items()})


def verify(z,prior,tasks,trials,fp):
    m,s,i = prior["model"],prior["support"],prior["pair_id"]
    require(z["fingerprint"]==fp and z["menu_source"]==tasks[1][i] and
            all(z[k]==x for k,x in prior.items() if k not in ("fingerprint","trials")),"S10 physical identity")
    require([p["peer"] for p in trials]==[p for p,_ in prior["trials"]] and
            all((d["pair_id"],d["support"],d["support_id"])==(i,s,z["ref"]) for d in trials),"S10 trials")
    places = [d["placebo"] for d in trials]
    w.base.vision.check_trace(z["trace"],m=="ad",trials[0]["truth"],places)
    return w.base.vision.counts(m=="ad",places)


def ordered(prior,tasks,trials,lm):
    masks,anchors,bank = tasks
    m,s,i,v = (prior[k] for k in ("model","support","pair_id","view_id"))
    for doc,(peer,rows) in zip(trials[1:],prior["trials"][1:],strict=True):
        cells = tuple(doc["readable"])
        require(doc["peer"]==peer and peer and anchors[i]==anchors[peer],"peer")
        for kind in w.allowed(masks,i,peer):
            for menu in w.MENUS:
                q = bank[v,kind][menu]
                inp,checks = packet(lm,m=="ad",q["body"],cells)
                for a in w.ARMS:
                    key = peer,menu,a,q["question_id"]
                    hashes = rows[a]
                    require(hashes[0]==prior["ref_z"] and hashes[1]==tensor_digest(torch.arange(576))
                            and hashes[3]==tensor_digest(torch.tensor(cells)),"S10 outside geometry")
                    yield key,q,inp,dict(checks,support=s,support_view_id=prior["ref"],row_hashes=hashes)


def read_out(z,prior,tasks,trials,lm,stream,fp,counts):
    masks,anchors,_ = tasks
    m,s,i,v,role = (prior[k] for k in ("model","support","pair_id","view_id","role"))
    previous,reverse,decoded = {},{},{}
    for plan,(key,q,inp,expect) in zip(z["plans"],ordered(prior,tasks,trials,lm),strict=True):
        peer,menu,a,qid = key
        sel = plan["selection"]
        emb = sel["embeds_sha256"]
        require(tm.HASH.fullmatch(emb) and sel==dict(expect,embeds_sha256=emb),"packed choices")
        sig = (qid,menu,*sel["row_hashes"])
        packed = (qid,menu,sel["template_sha256"],sel["pos_sha256"],emb)
        same = previous.get(sig)
        require(reverse.setdefault(packed,sig)==sig and
                plan==dict(key=list(key),alias=list(same) if same else None,selection=sel),"alias")
        previous.setdefault(sig,key)
        if same:
            got,orig = decoded[same]
            require(orig==sel,"identical visual input but embeddings differ")
            counts.update(alias=1)
        else:
            row = json.loads(next(stream))
            require(row["key"]==list(key) and row["origin"]=="new" and "reused_from" not in row and
                row["test"]==w.TEST and row["fingerprint"]==fp and row["variant"]==a and row["peer"]==peer and
                row["model"]==m and row["support"]==s and row["selection"]==sel and row["input"]==inp and
                row["menu_source"]==anchors[i] and row["menu_id"]==menu and row["question_id"]==qid and
                row["asked_id"]==q.get("asked_id",qid) and row["small_batch"]==q["small_batch"] and
                row["status"]=="passed" and 0<=row["seconds"]<float("inf"),"generation identity")
            got = semantic(tm.base.decode(row,q,lm,expect["endpoint"]),q)
            counts.update(new=1,generations=1,tokens=row["answer"]["steps"])
        decoded[key] = got,sel
        counts.update(tests=1)
        yield dict(model=m,support=s,kind=q["kind"],pair_id=i,peer=peer,role=role,view_id=v,menu=menu,
            menu_source=anchors[i],arm=a,n_u=inp["rows_query"],truth=q["truth_semantic"],
            target=masks[i,q["kind"]],other=masks[peer,q["kind"]],template=sel["template_sha256"],
            position=sel["pos_sha256"],alias=int(same is not None),**got)


def shard(root,folder,s,files,cmd,proof):
    cfg = folder/"provenance/periphery.json"
    doc = c.load(cfg,proof)
    m,fp = doc["model"],proof[str(cfg)]
    require(m in w.MODELS and len(cmd)==9 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==
        {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s,"--model":m}
        and doc==w.header(root/"dataset",folder/"pairs.json",s,m,files),"configuration")
    stats = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    latest = c.load(folder/"logs/latest.json",proof)
    require(stats["event"]=="end" and stats["name"]==w.TEST and stats["status"]=="passed" and
            latest["pid"]==stats["pid"] and latest["code"]==0 and stats["fingerprint"]==fp,"worker")
    raw,cert = folder/"answers/periphery.jsonl",folder/"provenance/items.jsonl"
    for f in (raw,cert):
        proof[str(f)] = digest(f)
    require(stats["notes"]==dict(n=stats["counts"]["generations"],answers=proof[str(raw)],
                                certificates=proof[str(cert)]),"shard")
    return m,fp,stats["counts"],cert,raw


def audit(root,stage):
    proof = {}
    sample,pairs,tasks,graph,old = sources(root,proof)
    spec = c.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    module = "e002.inc_periphery"
    require(len(spec["jobs"])==32 and all(j["cmd"][0]==module for j in spec["jobs"]),"mixed stage")
    lms = {m:tm.tokenizer(m) for m in w.MODELS}
    total,parsers = Counter(),defaultdict(Counter)
    seen,aligned,rows,workers = set(),{},[],[]
    for folder,part,s,files,cmd in c.jobs(root,stage,w.X_MANIFEST,proof,module):
        m,fp,counts,cert,raw = shard(root,folder,s,files,cmd,proof)
        ns = len({pairs[i]["support"][s] for i in part})
        used = Counter(pairs=len(part),supports=ns,ref_tower=ns*int(m=="qwen"))
        with cert.open("rb") as docs,raw.open("rb") as data:
            for i in part:
                p,trials = pairs[i],graph[i,s]
                for role,obj in sample.sides(p):
                    v = obj["view_id"]
                    key = m,s,v
                    require(key not in seen,"duplicate query")
                    seen.add(key)
                    prior = old[key]
                    z = json.loads(next(docs))
                    require(z["pair_id"]==i and z["role"]==role and z["view_id"]==v and
                            z["image"]==obj["image_sha256"],"image identity")
                    used.update(verify(z,prior,tasks,trials,fp))
                    used.update(queries=1)
                    for out in read_out(z,prior,tasks,trials,lms[m],data,fp,used):
                        j = out["peer"]
                        group = m,tuple(sorted((i,j))),out["menu"],out["kind"]
                        layout = out["template"],out["position"],out["n_u"],out["menu_source"]
                        require(aligned.setdefault(group,layout)==layout,"menu or U moved across endpoints")
                        rows.append(out)
                        book = parsers[m,s,out["kind"],out["menu"],out["arm"],role]
                        book.update(n=1,tie=out["tie"],changed_tie=out["changed_tie"],alias=out["alias"])
                        for field in ("pred","first","library"):
                            book.update({field+"_correct":int(out[field]==out["truth"]),
                                         field+"_invalid":int(not out[field]),
                                         field+"_none":int(out[field]==w.questions.NONE)})
            require(not docs.read(1) and not data.read(1) and dict(used)==counts,"ledger or trailing data")
        total.update(used)
        workers.append(dict(model=m,support=s,shard=folder.name,**used))
    require(seen==set(old) and len(aligned)==4*sum(NUM.values()) and
            total["tests"]==len(rows)==N and len(parsers)==160,"coverage")
    labels = ("model","support","kind","menu","arm","role")
    summary = []
    for key,data in parsers.items():
        require(data["n"]==2*NUM[key[2]],"choice denominators")
        summary.append(dict(zip(labels,key,strict=True),**data))
    return proof,total,dict(cases=rows,workers=workers,parsers=summary)


def save(root,stage,out):
    require(__debug__ and stage=="periphery01" and out==root/"summary/periphery" and not out.exists(),"fresh C4")
    proof,total,tabs = audit(root,stage)
    out.mkdir()
    for k,rows in tabs.items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=w.X_MANIFEST,
        n=266,stage=stage,edges=NUM,inputs=proof,counts=dict(total),module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in
                 (w,w.base,w.base.vision,w.questions,tm,tm.base,c)},
        sha={f.name:digest(f) for f in out.glob("*.csv")},
        scope="All type edges and edges with both location tasks. Only S10 U rows and 576 normal rows. "
              "Parsers count edge ends, not independent items. Scores use the full native menu including NONE. "
              "Main contrasts use edges with different labels. First and library are first-token diagnostics."))
    print(out,dict(total),{k:len(z) for k,z in tabs.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--stage",default="periphery01")
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
