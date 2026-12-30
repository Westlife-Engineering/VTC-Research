"""C1. Verify the activation interventions and all S9 parents, positions and answers."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np
import torch

from . import inc_cascade_check as c, inc_gain_check as gain, inc_isolate_check as iso
from . import inc_restore_check as prior, inc_recipient as w, inc_subspace as b8
from .cohort import Sample
from .config import digest
from .inc_account import table,verify_source
from .inc_fuse import read,require,sha
from .runlog import tensor_digest,write_json

HASH = re.compile("[0-9a-f]{64}")


def verify_item(z, entry, trial, old, item, role, fp):
    require(set(z["regions"])==set(w.REGIONS), "region coverage")
    # One physical S9 replay, shared by the recipient experiments.
    frame = dict(z,trials=[dict(peer=trial["peer"])])
    return prior.verify_item(frame,entry,[trial],old,item,role,fp)


def targets(region):
    return {"x": region, "r": "r"+region}


def check_rows(q,m,s,entry,trial,z,lm,old,first,stream,fp,count,study=None):
    actions = w.ARMS if study is None else study.arms
    name = "recipient" if study is None else study.name
    k = m,s,q["view_id"]
    cells = trial["readable"]
    inp,template,pos,end = iso.packet(lm,m=="ad",q,gain.ALL,cells)
    rh = entry["ref_z_sha"]
    ri,vi = (tensor_digest(torch.tensor(v)) for v in (gain.ALL,cells))
    assigned,reverse,by = {},{},{}
    for region in w.REGIONS:
        part = z["regions"][region]
        parents = {tag:old[k,"u",source] for tag,source in targets(region).items()}
        x,y = (parents[tag]["selection"]["row_hashes"][2] for tag in ("x","r"))
        require(set(part["links"])==set(actions) and x!=y and
                part["witness"]["columns"]==3584,"input and dose")
        if study is None:
            audit = w.op.validate(part["witness"],cells,x,y)
            require(set(audit)==set(actions[1:]),"direction doses")
        else:
            audit = study.validate(part["witness"],cells,x,y,q,m,s,region)
            require(set(audit)==set(actions) and audit["x"]["sha"]==x,"recipient doses")
        require(audit["r"]["sha"]==y,"reconstructed original")
        for a in actions:
            key = region,a,q["question_id"]
            link = part["links"][a]
            dose = audit.get(a)
            vh = x if a=="x" else dose["sha"]
            sel = link["selection"]
            emb = sel["embeds_sha256"]
            rows = [rh,ri,vh,vi]
            require(HASH.fullmatch(emb) and sel==dict(support=s,support_view_id=entry["ref"],row_hashes=rows,
                    template_sha256=template,pos_sha256=pos,endpoint=end,embeds_sha256=emb),"packed input")
            signature = (template,pos,emb)
            same = assigned.get(vh)
            assigned.setdefault(vh,key)
            require(reverse.setdefault(signature,vh)==vh and (not same or by[same][1]==sel),"ambiguous alias")
            parent = parents.get(a)
            if parent:
                old_sel = parent["selection"]
                require(parent["input"]==inp and old_sel["query_cells"]==cells and old_sel["ref_anchors"]==gain.ALL
                        and all(old_sel[field]==v for field,v in sel.items()),"parent identity")
            source = "alias" if same else (("replay" if first else "reuse") if parent else "new")
            require(link==dict(selection=sel,origin=source,alias=list(same) if same else None),"parent policy")
            count[source]+=1
            if source in ("new","replay"):
                row = json.loads(next(stream))
                require(row["key"]==list(key) and row["variant"]==a and row["model"]==m and row["arm"]==region
                    and row["status"]=="passed" and row["test"]=="inc-"+name and row["origin"]==source
                    and row["fingerprint"]==fp and row["support"]==s and row["selection"]==sel and row["input"]==inp
                    and 0<=row["seconds"]<np.inf and row["asked_id"]==q["question_id"] and
                    all(row[k]==q[k] for k in ("question_id","pair_id","view_id","role","kind","small_batch",
                                               "product","camera","defect_code","truth_letter","truth_semantic")),
                    "generation identity")
                count.update(generations=1,tokens=row["answer"]["steps"])
            else:
                row = by[same][0] if same else parent
            if parent:
                require(all(row[field]==parent[field] for field in b8.KEEP),"endpoint changed")
            by[key] = row,sel
            yield region,a,gain.decode(row,q,lm),dose,source


def shard(root,folder,part,s,files,cmd,proof,study=None):
    name = "recipient" if study is None else study.name
    configure = w.header if study is None else study.header
    path = folder/f"provenance/{name}.json"
    cfg = c.load(path,proof)
    fp = proof[str(path)]
    m = cfg["model"]
    require(m in w.MODELS and len(cmd)==9 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==
        {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s,"--model":m}
        and cfg==configure(root/"dataset",folder/"pairs.json",s,m,files),"configuration")
    stats = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    latest = c.load(folder/"logs/latest.json",proof)
    require(stats["event"]=="end" and stats["name"]=="inc-"+name and stats["status"]=="passed" and
            latest["pid"]==stats["pid"] and latest["code"]==0 and stats["fingerprint"]==fp,"worker")
    raw = folder/f"answers/{name}.jsonl"
    cert = folder/"provenance/items.jsonl"
    for f in (raw,cert):
        proof[str(f)] = digest(f)
    require(stats["notes"]==dict(n=stats["counts"]["generations"],answers=proof[str(raw)],
            certificates=proof[str(cert)]),"log integrity")
    return m,fp,stats["counts"],cert,raw


def audit(root,stage,study=None,*,parent=None):
    name = "recipient" if study is None else study.name
    actions = w.ARMS if study is None else study.arms
    module = "e002.inc_"+name
    require(stage==name+"01","intervention stage")
    proof = {} if study is None else dict(study.proof)
    sample = Sample(root/"dataset")
    pairs,groups,h = c.cohort(root/"dataset/data",proof)
    require(h==c.X_MANIFEST==sample.manifest_sha256 and len(groups)==720,"X manifest")
    parent = root if parent is None else parent
    graph = w.design.index(parent)
    design = c.load(parent/"summary/restore-input/audit.json",proof)
    require(sha(read(parent/"summary/restore-input/inputs.jsonl",proof))==design["sha"]["inputs.jsonl"],"graph")
    spec = c.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    require(all(j["cmd"][0]==module for j in spec["jobs"]),"mixed stage")
    entries,old,raw = prior.parents(parent,graph,proof)
    lms = {m:gain.tokenizer(m) for m in w.MODELS}
    total = Counter()
    seen = set()
    outputs,doses = [],[]
    parsers = defaultdict(Counter)
    for folder,part,s,files,cmd in c.jobs(root,stage,h,proof,module):
        model,fp,counts,cert,data = shard(root,folder,part,s,files,cmd,proof,study)
        ns = len({pairs[i]["support"][s] for i in part})
        count = Counter(pairs=len(part),supports=ns,ref_tower=ns*int(model!="ad"))
        with cert.open("rb") as proofs, data.open("rb") as stream:
            for i in part:
                require((i,s) in graph and (model,s,i) not in seen,"unknown or duplicate")
                seen.add((model,s,i))
                pair,trial = pairs[i],graph[i,s][0]
                require(not trial["peer"] and all(trial[k]==pair[k] for k in ("product","camera","code","bin","batch")),
                        "S9 alignment")
                parsed = {}
                for role,obj in sample.sides(pair):
                    v = obj["view_id"]
                    q = sample.by_question[v+"::binary"]
                    k = model,s,v
                    z = json.loads(next(proofs))
                    inspect = getattr(study,"physical",verify_item)
                    count.update(inspect(z,entries[k],trial,old[k],sample.items[v],role,fp))
                    count.update(queries=1,tests=len(w.REGIONS)*len(actions))
                    side = c.SIDES[role].upper()
                    for region,a,row,dose,src in check_rows(q,model,s,entries[k],trial,z,lms[model],raw,
                                                          i==part[0],stream,fp,count,study):
                        key = region,a,side
                        require(key not in parsed,"duplicate answer")
                        parsed[key] = row,src,dose
                        if dose is not None:
                            doses.append(dict(pair_id=i,view_id=v,product=pair["product"],model=model,support=s,
                                        role=side,region=region,arm=a,rows=len(trial["readable"]),**dose))
                        book = parsers[model,s,region,a,side]
                        book.update(n=1,tie=row["tie"],changed_tie=row["changed_tie"])
                        for kind in ("pred","strict","period","library"):
                            book[kind+"_"+(row[kind] or "invalid")]+=1
                for region in w.REGIONS:
                    for a in actions:
                        record = {k:trial[k] for k in ("pair_id","product","camera","batch","code","bin","n_t")}
                        record.update(model=model,support=s,region=region,arm=a,shard=folder.name,n_u=len(trial["readable"]))
                        for tag in ("V","N"):
                            row,src,dose = parsed[region,a,tag]
                            if study is not None:
                                record.update({tag+"_"+k:dose[k] for k in study.fields})
                            record[tag.lower()] = row["m"]
                            record[tag+"_origin"] = src
                            record.update({tag+"_"+k:row[k] for k in ("yes","invalid","tie","changed_tie")})
                        outputs.append(record)
            require(not proofs.read(1) and not stream.read(1) and dict(count)==counts,"ledger or trailing records")
        total.update(count)
    n = len(actions)*len(w.REGIONS)
    require(len(seen)==1404 and len(outputs)==1404*n and total["tests"]==2*len(outputs)
            and len(doses)==2808*(n-len(w.REGIONS)*int(study is None)),"coverage")
    summaries = []
    for (m,s,r,a,t),row in sorted(parsers.items()):
        item = dict(model=m,support=s,region=r,arm=a,role=t)
        for p in ("pred","strict","period","library"):
            item.update({p+"_"+value:row[p+"_"+value] for value in ("Yes","No","invalid")})
            require(sum(item[p+"_"+v] for v in ("Yes","No","invalid"))==row["n"],"decoder")
        summaries.append(dict(item,n=row["n"],tie=row["tie"],changed_tie=row["changed_tie"]))
    return proof,total,outputs,summaries,doses


def summarize(doses):
    groups = defaultdict(list)
    for z in doses:
        groups[z["model"],z["support"],z["region"],z["arm"],z["role"]].append(z)
    for (m,s,g,a,r),records in sorted(groups.items()):
        require(len(records)==351,"unpaired geometry")
        row = dict(model=m,support=s,region=g,arm=a,role=r,n=len(records))
        for k in ("angle_mean","l2_mean","rel_l2_mean","tangent_cos_mean","changed_fraction",
                  "norm_error_max","angle_error_max"):
            x = np.array([z[k] for z in records],float)
            require(np.isfinite(x).all(),"orientation dose")
            row.update({k:v for k,v in ((k,x.mean()),(k+"_min",x.min()),(k+"_max",x.max()))})
        yield row


def save(root,stage,out):
    require(__debug__ and stage=="recipient01" and out==root/"summary/recipient" and not out.exists(),"fresh")
    proof,total,outputs,summaries,doses = audit(root,stage)
    reduced = list(summarize(doses))
    out.mkdir()
    for k,rows in (("cases",outputs),("parsers",summaries),("geometry",reduced),("doses",doses)):
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=c.X_MANIFEST,
        stage=stage,n=351,counts=dict(total),inputs=proof,module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in (w,w.design,w.op,w.vision,prior,iso,b8,gain,c)},
        sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="S9 coordinates. X discovery, two natural endpoints per region verified against S9. "
              "AD with no comparison rows, Qwen without adaptation, within-model orientations only. "
              "The U changes include multi-block feedback, normalization and BF16 rounding."))
    print(out,len(outputs),len(summaries),dict(total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--stage",default="recipient01")
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
