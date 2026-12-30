"""C6. Verify the partition cycle, C1 donor hashes, receiver rows and complete answers."""
import argparse
import ast
import tarfile
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from . import inc_cast as w,inc_recipient_check as c
from . import inc_cascade_check as cohort
from .config import digest
from .inc_account import table,verify_source
from .inc_fuse import read,require,sha
from .runlog import tensor_digest,write_json

DOSE = ("angle_mean","l2_mean","rel_l2_mean","tangent_cos_mean","changed_fraction","norm_error_max",
        "angle_error_max","gram_rms","projected","other_cos","blind_cos","switch_rms")


def parents(root,proof):
    audit = cohort.load(root/"summary/recipient/audit.json",proof)
    require(audit["manifest"]==w.b.X_MANIFEST and audit["stage"]=="recipient01" and audit["n"]==351 and
            audit["counts"]["tests"]==44928 and audit["root"]==str(root),"accepted C1")
    rows,refs = {},{}
    for path,h in audit["inputs"].items():
        p = Path(path)
        if p.parents[2]!=root/"work/recipient01" or p.name not in ("items.jsonl","recipient.jsonl"):
            continue
        require(digest(p)==h,"C1 raw input")
        proof[str(p)] = h
        with p.open("rb") as f:
            for z in map(json.loads,f):
                key = z["model"],z["support"],z["view_id"]
                if p.name=="items.jsonl":
                    require(key not in refs and z["status"]=="passed","repeated C1 item")
                    refs[key] = z
                elif z["variant"]=="b":
                    k = key,z["arm"]
                    require(k not in rows and z["status"]=="passed" and z["origin"]=="new","C1 answer")
                    rows[k] = z
    require(len(rows)==5616 and len(refs)==2808,"C1 crossing")
    return refs,rows


def check_dose(record,n,means,old=None):
    require(record["checksum"]==w.op._checksum({k:v for k,v in record.items() if k!="checksum"}) and
            set(record["dose"])==set(w.ARMS) and record["columns"]==3584 and record["x"]!=record["r"] and
            all(c.HASH.fullmatch(record[k]) for k in ("x","r")) and record["means"]==means,"receiver plan")
    if old:
        source,original = old
        require(record["x"]==original["x_sha"] and record["r"]==original["y_sha"] and
                original["mean_sha"]==means[source] and
                all(record["dose"][source][k]==v for k,v in original["dose"]["b"].items()),"C1 self-dose")
    for k,d in record["dose"].items():
        require(c.HASH.fullmatch(d["sha"]) and d["changed_rows"]==n and d["changed_fraction"]==1 and
                all(math.isfinite(d[f]) for f in DOSE) and d["tangent_defined_fraction"]==1 and
                0<=d["norm_error_max"]<w.op.LIMIT and 0<=d["angle_error_max"]<w.op.LIMIT and
                0<d["angle_min"]<=d["angle_mean"]+1e-6 and d["angle_mean"]<=d["angle_max"]+1e-6 and
                d["angle_max"]<=math.pi+1.e-6 and min(d["l2_mean"],d["rel_l2_mean"],d["projected"])>0 and
                d["projected"]<1.00001 and min(d["gram_rms"],d["switch_rms"])>=0 and
                max(abs(d[f]) for f in ("tangent_cos_mean","other_cos","blind_cos"))<=1.00001,
                "BF16 receiver")
        require(d["blind_cos"]==record["dose"][k.swapcase()]["blind_cos"],"matched blind arm")
    require(len({z["sha"] for z in record["dose"].values()})==4,"receiver aliases")
    for x,y in ("VN","vn"):
        require(all(record["dose"][x][k]==record["dose"][y][k] for k in ("other_cos","switch_rms")),
                "paired doses")


def receiver(z,m,s,trial,r,entry,item,q,certs,rows,views,lm,fp,count,stream,first):
    i,v = trial["pair_id"],views[r]
    key = m,s,v
    ad = m=="ad"
    require(z["ref"]==entry["ref"]==trial["support_id"] and z["m7"]==entry["row_sha"] and
            z["ref_z"]==entry["ref_z_sha"] and z["view_id"]==v==q["view_id"] and
            z["role"]==q["role"]==item["role"] and z["pair_id"]==q["pair_id"] and
            z["image"]==item["image_sha256"] and all(z[k]==entry[k] for k in ("query_pixels","ref_pixels")) and
            set(z["regions"])==set(w.b.REGIONS),"receiver identity")
    w.b.vision.check_trace(z["trace"],ad,trial["truth"],[trial["placebo"]])
    frame = z["trace"]["trials"][0]
    require(frame["hashes"]["a"]["z"]==entry["query_sha"] and frame["ref_z"]==(entry["ref_z_sha"] if ad else None),
            "M7 image")
    if r!="O":
        require(z["trace"]==certs[key]["trace"] and z["pair_id"]==i,"C1 physical replay")
    count.update(z["trace"]["counts"])
    cells = trial["readable"]
    inp,template,pos,end = c.iso.packet(lm,ad,q,c.gain.ALL,cells)
    ri,vi = (tensor_digest(torch.tensor(a)) for a in (c.gain.ALL,cells))
    for g in w.b.REGIONS:
        part = z["regions"][g]
        witness = part["witness"]
        targets = {d:certs[m,s,views[d]]["regions"][g]["witness"] for d in "VN"}
        check_dose(witness,len(cells),{d:t["mean_sha"] for d,t in targets.items()},None if r=="O" else (r,targets[r]))
        require(set(part["links"])==set(w.ARMS),"arm coverage")
        for a in w.ARMS:
            dose = witness["dose"][a]
            link = part["links"][a]
            sel = link["selection"]
            reuse = r==a and not first
            require(link==dict(alias=None,origin="reuse" if reuse else "new",selection=sel) and c.HASH.fullmatch(sel["embeds_sha256"]) and
                    sel==dict(support=s,support_view_id=entry["ref"],template_sha256=template,pos_sha256=pos,
                              endpoint=end,embeds_sha256=sel["embeds_sha256"],row_hashes=[entry["ref_z_sha"],ri,dose["sha"],vi]),
                    "absolute positions or inputs")
            if reuse:
                row = rows[key,g]
                require(row["selection"]==sel and row["input"]==inp and row["question_id"]==q["question_id"],
                        "C1 reuse requires a complete input identity")
                count.update(reuse=1,tests=1)
                yield g,a,c.gain.decode(row,q,lm),dose
                continue
            row = json.loads(next(stream))
            require(row["key"]==[i,r,g,a,q["question_id"]] and row["partition"]==i and row["receiver"]==r and
                    row["test"]=="inc-cast" and row["model"]==m and row["arm"]==g and row["variant"]==a and
                    row["origin"]=="new" and row["status"]=="passed" and row["support"]==s and row["selection"]==sel and
                    row["input"]==inp and row["asked_id"]==q["question_id"] and 0<=row["seconds"]<math.inf and
                    row["fingerprint"]==fp and all(row[k]==q[k] for k in ("question_id","pair_id","view_id","role",
                    "kind","small_batch","product","camera","defect_code","truth_letter","truth_semantic")),"generation")
            if r==a:
                count.update(self_replays=1)
                prior = rows[key,g]
                require(all(row[k]==prior[k] for k in (*c.b8.KEEP,"selection")),"C1 b replay")
            answer = c.gain.decode(row,q,lm)
            count.update(new=1,tests=1,generations=1,tokens=answer["steps"])
            yield g,a,answer,dose



def shared_tree(source):
    """Only the C2 driver and image loop changed. C6 calls neither function."""
    tree = ast.parse(source)
    hidden = {"one_image","run"}
    require({n.name for n in tree.body if isinstance(n,ast.FunctionDef)}>=hidden,"C2 driver")
    tree.body = [n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name not in hidden]
    guard = ast.dump(ast.parse('__name__=="__main__"',mode="eval").body)
    for stmt in tree.body:
        if isinstance(stmt,ast.If) and not stmt.orelse and ast.dump(stmt.test)==guard:
            continue
        require(not any(isinstance(n,ast.Name) and n.id in hidden for n in ast.walk(stmt)),"reachable driver")
    return ast.dump(tree)


def check_driver(root,first,proof):
    """Bind both observed hashes to dispatch archives before reading any prediction."""
    module = "e002/inc_decode_path.py"
    before = "dbcb6361f2e3ca51b86e7c933d2bcdfe5d1760ca711926b408be87ab4166ea67"
    after = "5f3dcd42464f76f0f4549701af6a2d61049f3eb7683b12f52e12c4942781de1d"
    require(first["files"][module]==before,"C6 original source")
    alt = cohort.load(root/"config/steer01.queue.json",proof)
    other = verify_source(root,"steer01",alt)
    require(other["files"][module]==after and all(other["files"][k]==first["files"][k]
                for k in w.FILES if k!=module),"second source contents")
    trees = []
    for name,snap in (("cast01b",first),("steer01",other)):
        path = root/"provenance"/name/"source.tar.gz"
        proof[str(path)] = snap["tar_sha256"]
        with tarfile.open(path,"r:gz") as f:
            buf = f.extractfile(module).read()
            require(sha(buf)==snap["files"][module],"pinned C2 version")
            trees.append(shared_tree(buf))
            sender = ast.parse(f.extractfile("e002/inc_sender_input.py").read())
            imports = [a.name for n in ast.walk(sender) if isinstance(n,ast.ImportFrom)
                       and n.module=="inc_decode_path" for a in n.names]
            require(imports==["anchor","design"],"C6 reads C2 data definitions only")
    require(trees[0]==trees[1],"shared definitions changed")
    return dict(module=module,before=before,after=after,common_tree=sha(trees[0].encode()),
                snapshots=["cast01b","steer01"],old_shards=8,new_shards=24)


def audit(root):
    stage = "cast01b"
    proof = {}
    sample = w.Sample(root/"dataset")
    pairs,groups,h = cohort.cohort(root/"dataset/data",proof)
    require(h==w.b.X_MANIFEST==sample.manifest_sha256 and len(groups)==720,"X manifest")
    graph = w.b.design.index(root)
    design = cohort.load(root/"summary/restore-input/audit.json",proof)
    require(sha(read(root/"summary/restore-input/inputs.jsonl",proof))==design["sha"]["inputs.jsonl"],"graph")
    spec = cohort.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    require(all(j["cmd"][0]=="e002.inc_cast" for j in spec["jobs"]),"mixed stage")
    driver = check_driver(root,snap,proof)
    entries,_ = w.b.b8.index(root)
    parent = cohort.load(root/"summary/subspace-design/audit.json",proof)
    require(sha(read(root/"summary/subspace-design/inputs.jsonl",proof))==parent["sha"]["inputs.jsonl"],"M7")
    certs,rows = parents(root,proof)
    lms = {m:c.gain.tokenizer(m) for m in w.MODELS}
    nxt = w.data.cycle(pairs)
    seen = set()
    total = Counter()
    cases = []
    for folder,part,s,files,cmd in cohort.jobs(root,stage,h,proof,"e002.inc_cast"):
        if not folder.name.startswith("castadR1-"):
            files = dict(files,**{driver["module"]:driver["after"]})
        m,fp,counts,cert,raw = c.shard(root,folder,part,s,files,cmd,proof,w.Pathway)
        count = Counter(pairs=len(part),supports=len(part),ref_tower=len(part)*int(m!="ad"))
        with cert.open("rb") as frames,raw.open("rb") as stream:
            for i in part:
                pair,trial = pairs[i],graph[i,s][0]
                peer = pairs[nxt[i]]
                views = w.data.receivers(pair,peer)
                doc = json.loads(next(frames))
                require((m,s,i) not in seen and not trial["peer"] and trial["pair_id"]==i and trial["support"]==s and
                        all(trial[k]==pair[k] for k in ("product","camera","code","bin","batch")) and
                        doc["status"]=="passed" and doc["model"]==m and doc["support"]==s and doc["key"]==[i] and
                        doc["pair_id"]==i and doc["peer"]==nxt[i] and doc["fingerprint"]==fp and
                        set(doc["receivers"])==set(w.RECEIVERS),"partition or repetition")
                seen.add((m,s,i))
                for r,v in views.items():
                    obj = doc["receivers"][r]
                    q = sample.by_question[v+"::binary"]
                    count.update(queries=1)
                    for g,a,z,d in receiver(obj,m,s,trial,r,entries[m,s,v],sample.items[v],q,certs,rows,views,
                                              lms[m],fp,count,stream,i==part[0]):
                        cases.append(dict(pair_id=i,peer=nxt[i],product=pair["product"],camera=pair["camera"],
                            batch=pair["batch"],bin=pair["bin"],code=pair["code"],model=m,support=s,view_id=v,
                            n_u=len(trial["readable"]),receiver=r,region=g,arm=a,
                            **{k:z[k] for k in ("m","yes","invalid","tie","changed_tie","strict","period","library")},
                            **{k:d[k] for k in DOSE}))
            require(not frames.read(1) and not stream.read(1) and dict(count)==counts,"ledger")
        total.update(count)
    require(len(seen)==1404 and len(cases)==total["tests"]==33696 and total["self_replays"]==128 and
            total["reuse"]==5488 and total["new"]==28208,"complete C6 crossing")
    names = [j["name"] for j in spec["jobs"]]
    require(len(names)==32 and sum(n.startswith("castadR1-") for n in names)==8,"C6 worker groups")
    return cases,proof,total,driver


def summarize(cases):
    group = defaultdict(list)
    for z in cases:
        group[tuple(z[k] for k in ("model","support","receiver","region","arm"))].append(z)
    for (m,s,r,g,a),rows in sorted(group.items()):
        require(len(rows)==351,"C6 denominator")
        rec = dict(model=m,support=s,receiver=r,region=g,arm=a,n=len(rows))
        for k in ("yes","invalid","tie","changed_tie"):
            rec[k] = sum(z[k] for z in rows)
        for k in ("strict","period","library"):
            for value in ("Yes","No",None):
                rec[k+"_"+(value or "invalid")] = sum(z[k]==value for z in rows)
        for k in DOSE:
            x = np.array([z[k] for z in rows])
            rec.update({k:x.mean(),k+"_min":x.min(),k+"_max":x.max()})
        yield rec


def save(root,out):
    require(__debug__ and out==root/"summary/cast" and not out.exists(),"new X result")
    cases,proof,total,driver = audit(root)
    geo = list(summarize(cases))
    out.mkdir()
    table(out/"cases.csv",cases)
    table(out/"geometry.csv",geo)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),stage="cast01b",
        manifest=w.b.X_MANIFEST,n=351,counts=dict(total),inputs=proof,verified=5616,replayed=128,source_reconciliation=driver,
        modules={str(m.__file__):digest(m.__file__) for m in (w,w.op,w.b,w.normal,w.data,c,cohort,c.gain,c.iso,c.b8)},
        module=digest(__file__),sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="Both donor means matched against C1. Third receiver drawn cyclically within product-camera. "
              "Same x, angle and norm per receiver. Measured row-cosine matrix RMS differences after BF16. "
              "No comparison tokens, no cross-model vectors. O always an independent normal from the same cell."))
    print(out,len(cases),len(geo),dict(total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    save(**vars(p.parse_args()))
