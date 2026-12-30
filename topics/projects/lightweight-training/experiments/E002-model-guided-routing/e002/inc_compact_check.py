"""M8. Verify real projection widths, drift and reuse against short routes and M7."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np
import torch

from . import inc_cascade_check as c, inc_compact as w, inc_regrid_check as base, inc_score
from .cohort import Sample, view_key
from .config import digest
from .inc_account import table,verify_source
from .inc_attend_check import tokenizer
from .inc_crop_check import bases
from .inc_fuse import read,require,sha
from .inc_attend_check import positions
from .inc_regrid_stats import name
from .inc_subspace import KEEP
from .runlog import tensor_digest,write_json

MODES = w.MODES
HASH = re.compile("[0-9a-f]{64}")


def packet(lm,q,cells):
    template,text,stem,options = base.template(lm,q["body"])
    index = torch.tensor(cells)
    _,pos = positions(16,index,text)
    inp = dict(rows_query=12,rows_ref=16,length=text+28,text_tokens=text,stem_tokens=stem,
               option_tokens=options,query_index=(593+index).tolist())
    return inp,template,tensor_digest(pos),int(pos.max())


def previous(root, h, proof):
    if h!=c.X_MANIFEST:
        return {}
    meta = c.load(root/"summary/mlp/audit.json",proof)
    require(meta["manifest"]==h and meta["stage"]=="mlp01","M7 parent")
    out = {}
    for key,value in meta["inputs"].items():
        f = Path(key)
        if f.name!="mlp.jsonl" or not f.parents[1].name.startswith("mlpqwen"):
            continue
        require(f.parents[2]==root/"work/mlp01" and digest(f)==value, "M7 archive")
        proof[key] = value
        with f.open("rb") as stream:
            for line in stream:
                z = json.loads(line)
                if z["arm"] not in ("a","b"):
                    continue
                k = z["support"],z["view_id"],z["arm"]
                require(k not in out and z["model"]=="qwen" and z["kind"]=="binary"
                        and z["status"]=="passed" and z["key"]==[k[2],k[1]+"::binary"],"M7 row")
                out[k] = z
    require(len(out)==2880, "M7 coverage")
    return out


def shard(root, folder, part, s, h, files, cmd, proof):
    path = folder/"provenance/compact.json"
    doc = c.load(path,proof)
    fp = proof[str(path)]
    require(len(cmd)==7 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==
        {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s} and
        doc==w.provenance(root/"dataset",h,s,folder/"pairs.json",files), "configuration")
    stats = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    latest = c.load(folder/"logs/latest.json",proof)
    require(stats["event"]=="end" and stats["name"]=="inc-compact" and stats["status"]=="passed"
            and latest["pid"]==stats["pid"] and latest["code"]==0 and stats["fingerprint"]==fp,"worker")
    raw = read(folder/"answers/compact.jsonl",proof)
    items = read(folder/"provenance/items.jsonl",proof)
    require(len(items.splitlines())==2*len(part) and stats["notes"]==
            {"answers":sha(raw),"certificates":sha(items),"n":len(raw.splitlines())},"shard")
    return fp,stats["counts"],map(json.loads,items.splitlines()),iter(raw.splitlines())


def controls(root,h,item,ref,old,z,proof):
    s,v = z["support"],z["view_id"]
    p = root/"cache"/("features" if s=="R1" else "features-r2")/"qwen"/(view_key(v)+".pt")
    proof[str(p)] = digest(p)
    sel = old["selection"]
    require(proof[str(p)]==sel["source_hash"] and sel["source"]==str(p)
            and sel["support_view_id"]==z["support_view"]==ref,"parent")
    f = torch.load(p,weights_only=True,map_location="cpu")
    require(f["manifest"]==h and f["support"]==s and f["image"]==item["image_sha256"]==z["image"]
            and f["view_id"]==v and f["pixels_sha256"]==z["pixels"] and f["support_view_id"]==ref
            and f["ref_z"]==z["ref"]["taps"]["z"] and
            tensor_digest(f["z"])==z["modes"]["a"]["taps"]["z"], "original features")
    signal = base.route("a",z["route"],f)
    require(sel["row_hashes"]==z["route"]["rows"]==z["modes"]["a"]["rows"] and
            sel["query_cells"]==signal["cells"] and z["route"]["questions"]=={},"routing")
    return signal


def check_tower(docs):
    require(set(docs)==set(MODES), "modes")
    row = {}
    for m,d in docs.items():
        a = d["trace"]
        verify = w.vision.validate(a,m)
        require(verify==d["audit"] and all((x["width"],x["hidden"])==(1280,3420) for x in a),
                "layer measurements")
        orig = docs["a"]
        require(set(d["taps"])=={"h16","h24","h31","h32","z"} and
                len(d["rows"])==4 and all(HASH.fullmatch(x) for x in (*d["taps"].values(),*d["rows"])) and
                d["rows"][:2]==orig["rows"][:2] and d["rows"][3]==orig["rows"][3] and
                all(d["taps"][k]==orig["taps"][k] for k in ("h16","h24")) and
                a[0]["sha256"]["input"]==orig["trace"][0]["sha256"]["input"], "prefix and coordinates")
        row[m] = dict(verify,mlp_rows=25*2304+verify["rows"],attention_rows=32*2304,
                      selected_changed=int(d["rows"]!=orig["rows"]),
                      h31_changed=int(d["taps"]["h31"]!=orig["taps"]["h31"]))
    b,c1 = docs["b"],docs["c"]
    for x,y in zip(b["trace"],c1["trace"],strict=True):
        if x["sha256"]["input"]==y["sha256"]["input"]:
            require(x["sha256"]["mean"]==y["sha256"]["mean"] and
                    x["sha256"]["output"]==y["sha256"]["reference"], "same-input b and c")
    for k,n in (("h31",2304),("h32",2304),("z",576),("chosen",12)):
        sub = c1["drift"][k]
        same = c1["rows"]==b["rows"] if k=="chosen" else c1["taps"][k]==b["taps"][k]
        require(0<=sub["changed_rows"]<=n and (not same or not sub["changed_rows"]) and
                all(np.isfinite(t) and t>=0 for t in sub.values()) and
                (sub["max_abs"]==0)==(sub["changed_rows"]==0)==(sub["relative_l2"]==0), "b vs c drift")
        row["c"][k+"_identical"] = int(same)
        row["c"].update({k+"_"+name:v for name,v in sub.items()})
    return row


def check_m7(old,z,mode):
    d = z["modes"][mode]
    sel = old["selection"]
    require(sel["ref_pixels"]==z["ref"]["pixels"] and sel["query_pixels"]==z["pixels"]
        and sel["ref_features"]==z["ref"]["taps"] and sel["query_features"]==d["taps"]
        and sel["row_hashes"]==d["rows"], "M7 tower control")
    for x,y in zip(old["trace"],d["trace"],strict=True):
        require(x["layer"]==y["layer"] and all(x["sha256"][k]==v for k,v in y["m7"].items()),
                "M7 sampled projections")


def check_short(old,sel,key,inp,s):
    fields = ("support","support_view_id","query_cells","ref_anchors","row_hashes",
              "template_sha256","pos_sha256")
    variant = "base" if s=="R1" else "r2"
    require(old["support"]==s and old["variant"]==variant and old["test"]=="inc-native"
            and old["key"]==[c.ARM,variant,key] and old["question_id"]==old["asked_id"]==key
            and old["input"]==inp and all(old["selection"].get(k)==sel[k] for k in fields),
            "original key or selection")


def read_out(q,s,rid,first,h,modes,lm,old,m7,stream,fp,count):
    key,v = q["question_id"],q["view_id"]
    binary = q["kind"]=="binary"
    cells = old["selection"]["query_cells"]
    inp,template,pos,endpoint = packet(lm,q,cells)
    by,answers = {},{}
    for m in MODES:
        d = modes[m]
        link = d["questions"][key]
        sel = link["selection"]
        want = dict(query_cells=cells,ref_anchors=base.ANCHORS,row_hashes=d["rows"],support=s,
                    support_view_id=rid,template_sha256=template,pos_sha256=pos,endpoint=endpoint)
        emb = sel["embeds_sha256"]
        require(HASH.fullmatch(emb) and sel==dict(want,embeds_sha256=emb), "packed input")
        alias = next((a for a in by if modes[a]["rows"]==d["rows"]),None)
        require(all((modes[a]["rows"]==d["rows"])==
            (modes[a]["questions"][key]["selection"]["embeds_sha256"]==emb) for a in by), "embedding alias")
        expect = (m=="a" or (m=="b" and h==c.X_MANIFEST and binary))
        origin = ("replay" if first else "reuse") if expect else ("alias" if alias else "new")
        require(link==dict(selection=sel,origin=origin,alias=alias), "replay assignment")
        parent = old if m=="a" else by.get(alias)
        if m=="a":
            check_short(old,sel,key,inp,s)
        if h==c.X_MANIFEST and binary and m in ("a","b"):
            prior = m7[s,v,m]
            require(all(prior["selection"][k]==x for k,x in sel.items()) and prior["input"]==inp,
                    "M7 endpoint")
            if m=="b":
                parent = prior
            else:
                require(all(prior[k]==parent[k] for k in KEEP),"control answer")
        count[origin]+=1
        if origin in ("replay","new"):
            row = json.loads(next(stream))
            require(row["key"]==[c.ARM,m,key] and row["arm"]==c.ARM and row["mode"]==m
                    and row["origin"]==origin and row["fingerprint"]==fp and row["status"]=="passed"
                    and row["test"]=="inc-compact" and row["variant"]==old["variant"]
                    and row["support"]==s and row["input"]==inp and row["selection"]==sel
                    and all(row[k]==old[k] for k in KEEP if k not in ("margin","scores","answer"))
                    and 0<=row["seconds"]<np.inf and "reused_from" not in row, "answer provenance")
            if parent is not None:
                require(all(row[k]==parent[k] for k in KEEP),"replay mismatch")
            count.update(generations=1,tokens=row["answer"]["steps"])
        else:
            require(parent is not None,"missing parent")
            row = parent
        by[m] = row
        answers[m] = base.decode(row,q,lm,endpoint)
    return answers


def process(root,stage):
    proof = {}
    pairs,groups,h = c.cohort(root/"dataset/data",proof)
    sample = Sample(root/"dataset")
    require(len(pairs)==w.SIZES[h] and len(groups)==2*len(pairs) and sample.manifest_sha256==h,"pool")
    qs = sample.by_question
    spec = c.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    require(all(j["cmd"][0]=="e002.inc_compact" for j in spec["jobs"]), "mixed stage")
    old,m7 = bases(root,qs,h,proof),previous(root,h,proof)
    preds = defaultdict(dict)
    costs,count,signals,refs,cross = [],Counter(),{},{},{}
    lm = tokenizer()
    for folder,part,s,files,cmd in c.jobs(root,stage,h,proof,"e002.inc_compact"):
        fp,counts,rows,stream = shard(root,folder,part,s,h,files,cmd,proof)
        used = Counter(pairs=len(part),supports=len({pairs[i]["support"][s] for i in part}))
        order = [(i,role,pairs[i][role]["view_id"]) for i in part for role in c.SIDES]
        for z,(i,role,v) in zip(rows,order,strict=True):
            rid = pairs[i]["support"][s]
            require(z["key"]==[v] and z["view_id"]==v and z["support"]==s and z["role"]==role
                    and z["status"]=="passed" and z["fingerprint"]==fp and z["pair_id"]==i
                    and (s,v) not in signals and refs.setdefault(rid,z["ref"])==z["ref"],"case identity")
            doc = z["modes"]
            signals[s,v] = controls(root,h,sample.items[v],rid,old[s,c.ARM,v+"::binary"],z,proof)
            local = check_tower(doc)
            questions = sample.questions_of(v)
            require(all(set(d["questions"])=={q["question_id"] for q in questions} for d in doc.values()),
                    "question coverage")
            for m in MODES:
                if h==c.X_MANIFEST and m in ("a","b"):
                    check_m7(m7[s,v,m],z,m)
                # Query through merger has no dependence on which normal was loaded.
                sig = doc[m]["taps"],doc[m]["trace"]
                require(cross.setdefault((m,v),sig)==sig,"support affected visual tower")
                costs.append(dict(support=s,mode=m,pair_id=i,role=role,view_id=v,
                                  product=pairs[i]["product"],**local[m]))
            used.update(queries=1,query_tower=len(MODES))
            for q in questions:
                key = q["question_id"]
                answers = read_out(q,s,rid,i==part[0],h,doc,lm,old[s,c.ARM,key],m7,stream,fp,used)
                for m,answer in answers.items():
                    col = preds[name(s,m)]
                    require(key not in col,"duplicate")
                    col[key] = answer
        require(next(stream,None) is None and dict(used)==counts,"ledger or extra rows")
        count.update(used)
    require(len(signals)==4*len(pairs) and len(preds)==2*len(MODES) and
            all(set(qs)==z.keys() for z in preds.values()),"coverage")
    return proof,count,costs,preds,pairs,sample,signals


def save(root,stage,out):
    require(__debug__ and stage=="compact01" and out==root/"summary/compact" and not out.exists(),"fresh result")
    proof,counts,costs,preds,pairs,sample,signals = process(root,stage)
    manifest = sample.manifest_sha256
    result = defaultdict(list)
    result["cost"] = costs
    for s in c.SUPPORTS:
        cs = {v:signals[s,v]["cells"] for v in sample.items}
        for m in MODES:
            arm = name(s,m)
            main,each,products = inc_score.metrics(arm,preds[arm],pairs,sample.items,cs)
            require(main["budget"]=="16+12","row count")
            result["main"].append(main)
            result["products"].extend(products)
            if m=="a":
                ref = each
            else:
                result["flips"].extend(dict(reference=name(s,"a"),arm=arm,**z)
                                       for z in inc_score.compare(ref,each))
            for i,row in each.items():
                head = dict(support=s,mode=m,batch=pairs[i]["batch"])
                for role,t in c.SIDES.items():
                    v = pairs[i][role]["view_id"]
                    head["location_"+t] = sample.by_question.get(v+"::location",{}).get("truth_semantic")
                    for k,x in signals[s,v].items():
                        head[k+"_"+t] = json.dumps(x) if isinstance(x,list) else x
                result["cases"].append(dict(row,**head))
            for role in c.SIDES:
                group = [z for z in costs if (z["support"],z["mode"],z["role"])==(s,m,role)]
                for k,x in group[0].items():
                    if isinstance(x,(int,float)):
                        vec = np.array([z[k] for z in group])
                        result["drift"].append(dict(support=s,mode=m,role=role,metric=k,n=len(group),
                            mean=vec.mean(),minimum=vec.min(),maximum=vec.max(),nonzero=int((vec!=0).sum())))
    out.mkdir()
    for k,rows in result.items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=manifest,
        stage=stage,inputs=proof,counts=dict(counts),module=digest(__file__),n=len(pairs),
        modules={str(m.__file__):digest(m.__file__) for m in (w,w.vision,base,inc_score,c)},
        sha={f.name:digest(f) for f in out.glob("*.csv")},
        scope="Dense attention unchanged. MLP rows exclude in-pass checks. No latency inference. "
              "Within-step error compares to a broadcast computed on the current short input. "
              "H31/H32 and merger drift compare two entire trajectories. Use separate compact-stats gates."))
    print(out,dict(counts),{k:len(z) for k,z in result.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--stage",default="compact01")
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
