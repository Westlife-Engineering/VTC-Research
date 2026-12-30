"""K1 CPU acceptance. Rebuild the menu and packed layout, join J8 and verify summaries.

cases.csv indexes each model's own .pt dictionary from zero in pair_id,
normal-then-visible order. On both sides code and bin refer to the matched V.
Activations are GPU attestations. This checker never loads a model.
"""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re

import torch

from . import inc_semtrace as worker, inc_label_grid_check as j8check
from .cohort import Sample, view_key
from .config import VISION_END, digest
from .inc_camera_inputs import token
from .inc_counterpart_check import tokenizer
from .inc_label_inputs import MENUS, inputs, read, require
from .inc_parent import emit
from .inc_relay import selected
from .runlog import tensor_digest, write_json

MODELS = ("ad","qwen")
VISION = ("H08","H16","H24","H32","Z")
TEXT = ("L07","L14","L21","L28")
DIMS = {f"{k}.{v}":3584 if k=="Z" else 1280 for k in VISION for v in worker.VISION_VIEWS}
DIMS.update({f"{k}.{m}.{v}":3584 for k in TEXT for m in MENUS for v in worker.TEXT_VIEWS})


def shard(sample, folder, proof):
    root, wave = sample.run.parent, folder.parent.name
    require(folder.parents[1]==root/"work", "foreign shard")
    split = folder/"pairs.json"
    batch = selected(sample,split)
    meta = folder/"provenance/semtrace.json"
    m,fp = read(meta),digest(meta)
    model = m["model"]
    cfg = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    queue,files = read(cfg),read(snap)["files"]
    job, = [j for j in queue["jobs"] if j["run"]==str(folder)]
    cmd = ["e002.inc_semtrace","--source",str(sample.run),"--pairs",str(split),"--model",model]
    latest = read(folder/"logs/latest.json")
    end = json.loads((folder/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = folder/"answers/semtrace.jsonl"
    sha = digest(path)
    count = end["counts"]
    n = 2*len(batch)
    require(queue["stage"]==wave and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and job["cmd"]==cmd==latest["argv"][-len(cmd):] and job["name"]==folder.name==latest["name"]
            and latest["passed"] and latest["code"]==0 and latest["stage"]==wave and latest["seen"]
            and job["n"]==len(batch)==count["pairs"] and job["pairs_sha256"]==m["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256 and model in MODELS
            and m==worker.metadata(sample,split,model,proof) and all(files[k]==v for k,v in m["files"].items())
            and end["event"]=="end" and end["status"]=="passed" and end["fingerprint"]==fp
            and end["notes"]==dict(expected=n,answers_sha=sha,j8=worker.AUDIT)
            and count.get("views",0)+count["previous"]==n and count.get("prefills",0)==2*count.get("views",0)
            and count.get("paired_tower" if model=="ad" else "query_vision",0)==count.get("views",0),
            "shard provenance or completion")
    evidence = dict(source=digest(snap),queue=digest(cfg),meta=fp,pairs_sha=digest(split),model=model,
                    views=n,sha256=sha,uuid=latest["uuid"],log=latest["log"])
    return model,batch,path,evidence


@lru_cache(maxsize=500)
def locations(lm, model, body):
    width = 676 if model=="ad" else 576
    ids = lm.ids_for(lm.template(body),[width,width])
    spans = lm.text_spans(ids,body)
    stem = int(spans.stem[-1])
    end = 17+2*width
    removed = 2*width-64-24
    require(lm.layout(ids)==[(15,15+width),(17+width,end)] and int(ids[0,end])==VISION_END
            and stem<int(spans.options[0]) and lm.tok.decode([int(ids[0,stem])])=="?\n", "wrong stem boundary")
    return dict(query=list(range(81,105)),sep=105,stem=stem-removed,pred=ids.numel()-removed-1,
                token_ids=[int(ids[0,i]) for i in (end,stem,-1)])


def endpoints(model, lm, pid, rid, donor, questions, data, old):
    """Independent of K1 records. Check the J7 selection and packed J8 baseline."""
    qid = questions["base"]["question_id"]
    a = data["choices"]["a"]
    cells = a["cells"]
    require(a["donor"]==rid and data["qid"]==questions["base"]["view_id"]+"::binary"
            and cells==sorted(sorted(range(576),key=lambda i:(-a["dev"][i],i))[:24]), "J7 support or cells")
    dd = old["DD","base",qid][0]["selection"]
    selector = token(data)
    out = {}
    for m,q in questions.items():
        expected,link = old["SS",m,qid]
        sel,inp = j8check.layout(lm,model,q,"SS",cells)
        sel.update(menu_pair_id=donor,support="R1",support_view_id=rid,selector_sha=selector,
                   query_pixels=data["query_pixels"],ref_pixels=dd["ref_pixels"],
                   comparison="off" if model=="ad" else "absent")
        s = expected["selection"]
        require(all(s[k]==v for k,v in sel.items()) and expected["pair_id"]==pid
                and s["row_hashes"][1::2]==[tensor_digest(torch.tensor(sel[k])) for k in ("ref_anchors","query_cells")]
                and expected["input"]==inp and (model=="ad" or s["row_hashes"][2]==a["selected_z"]),
                "J8 SS path or input")
        out[m] = dict(locations=locations(lm,model,q["body"]),parent=link,replay=expected)
    return out


def verify(row, fp, model, p, item, lm, donor, questions, data, old):
    view, pid = item["view_id"], p["pair_id"]
    qid = view+"::type"
    require(row["key"]==[view] and row["test"]=="inc-semtrace" and row["status"]=="passed"
            and row["fingerprint"]==fp and row["model"]==model and row["pair_id"]==pid
            and row["dd"]==old["DD","base",qid][1] and sorted(row["menus"])==list(MENUS),
            "record order or provenance")
    raw = row["raw"]
    require(set(raw)==set(VISION) and all(len(v)==2 and all(re.fullmatch("[a-f0-9]{64}",s) for s in v)
                                          for v in raw.values()), "visual tap hashes")
    worker.check_source(raw,model,old,qid,data)
    target = endpoints(model,lm,pid,p["support"]["R1"],donor,questions,data,old)
    for menu,expected in target.items():
        actual = row["menus"][menu]
        require(all(actual[k]==v for k,v in expected.items()) and set(actual["raw"])=={f"{k}.{menu}" for k in TEXT}
                and all(re.fullmatch("[a-f0-9]{64}",s) for s in actual["raw"].values()), "changed J8 replay or readout")


def validate_vectors(values, hashes):
    require(values.keys()==DIMS.keys()==hashes.keys(), "missing or extra summary")
    for key,width in DIMS.items():
        x = values[key]
        require(x.shape==(width,) and x.dtype==torch.float32 and torch.isfinite(x).all()
                and tensor_digest(x)==hashes[key], f"invalid vector {key}")
        length = x.norm().item()
        if key.endswith((".sep",".stem",".pred")):
            require(abs(length-1)<2e-6,"expected unit token")
        else:
            require(length<=(2 if key.endswith(".delta") else 1)+2e-6,"not a mean of unit rows")
    for layer in VISION:
        sel,ref,delta,rest,full = [values[f"{layer}.{v}"] for v in ("sel","ref","delta","rest","all")]
        require(torch.equal(sel-ref,delta) and torch.allclose((sel+23*rest)/24,full,rtol=1e-5,atol=1e-6),
                "wrong signed contrast or wrong partition")


def read_vectors(folder, view, record):
    require(record["file"]==view_key(view)+".pt", "vector/view mismatch")
    path = folder/record["file"]
    require(path.resolve()==path and digest(path)==record["sha256"], "changed vector file")
    values = torch.load(path,map_location="cpu",weights_only=True)
    validate_vectors(values,record["hashes"])
    return values


def case(model, index, p, side, item, v, donor, path, line, row):
    view = item["view_id"]
    base = row["menus"]["base"]
    sel = base["replay"]["selection"]
    return dict(model=model,index=index,pair_id=p["pair_id"],product=p["product"],camera=p["camera"],
                batch=p["batch"],code=v["defect_code"],bin=v["area_bin"],role=side[0].upper(),
                view_id=view,question_id=view+"::type",group_id=item["group_id"],truth=base["replay"]["truth_semantic"],
                menu_pair_id=donor,support_view_id=p["support"]["R1"],cells=" ".join(map(str,sel["query_cells"])),
                path=str(path),line=line,file=row["vectors"]["file"],sha256=row["vectors"]["sha256"],
                j8_path=base["parent"]["path"],j8_base=base["parent"]["line"],
                j8_shift=row["menus"]["shift"]["parent"]["line"])


def collect(sample, model, jobs, context, dest):
    donors, qs, coords, proof = context
    lm = tokenizer(model)
    old = worker.parents(sample,model,qs,proof)
    order = [item["view_id"] for p in sorted(sample.pairs,key=lambda p:p["pair_id"])
             for _,item in sample.sides(p)]
    missing = {view:i for i,view in enumerate(order)}
    require(len(missing)==len(order)==720, "unexpected X population")
    stack = {key:torch.empty((len(order),width),dtype=torch.float32) for key,width in DIMS.items()}
    rows, refs = [None]*len(order), {}
    for batch,path,evidence in jobs:
        with path.open() as stream:
            line = 0
            for p in batch:
                rid = p["support"]["R1"]
                donor = donors[p["pair_id"]]
                v = sample.items[p["visible"]["view_id"]]
                for side,item in sample.sides(p):
                    line += 1
                    row = json.loads(next(stream))
                    view = item["view_id"]
                    require(view in missing, "repeated view")
                    i = missing.pop(view)
                    verify(row,evidence["meta"],model,p,item,lm,donor,qs[view+"::type"],coords[view+"::binary"],old)
                    ref = [row["raw"][k][0] for k in VISION]
                    require(refs.setdefault(rid,ref)==ref, "support activations changed within a model")
                    values = read_vectors(path.parent,view,row["vectors"])
                    for key,x in values.items():
                        stack[key][i].copy_(x)
                    rows[i] = case(model,i,p,side,item,v,donor,path,line,row)
            require(not stream.read().strip(), "unexpected extra answers")
    require(not missing and len(refs)==90, "missing views or supports")
    diff = {}
    for layer in TEXT:
        for kind in worker.TEXT_VIEWS:
            base,shift = (stack[f"{layer}.{m}.{kind}"] for m in MENUS)
            diff[f"{layer}.{kind}"] = int((base.view(torch.int32)!=shift.view(torch.int32)).any(dim=1).sum())
    file = dest/(model+".pt")
    torch.save(stack,file)
    saved = torch.load(file,weights_only=True,map_location="cpu",mmap=True)
    require(saved.keys()==stack.keys() and all(saved[k].dtype==torch.float32 and torch.equal(saved[k],v)
                                               for k,v in stack.items()), "stack changed on disk")
    return rows,diff


def run(source, runs, out):
    from tempfile import TemporaryDirectory
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    require(not out.exists() and out.parent==sample.run.parent/"summary", "unsafe output")
    context = inputs(sample)
    shards, jobs = {}, defaultdict(list)
    for folder in runs:
        model,batch,path,evidence = shard(sample,folder.resolve(strict=True),context[-1])
        require(str(path) not in shards, "duplicate shard")
        shards[str(path)] = evidence
        jobs[model].append((batch,path,evidence))
    require(set(jobs)==set(MODELS), "expected both models")
    rows, differences = [], {}
    with TemporaryDirectory(prefix="semtrace-",dir=sample.run.parent/"tmp") as tmp:
        dest = Path(tmp)
        for model in MODELS:
            part,differences[model] = collect(sample,model,jobs[model],context,dest)
            rows.extend(part)
        for a,b in zip(rows[:720],rows[720:],strict=True):
            require(all(a[k]==b[k] for k in ("pair_id","role","code","bin","index","menu_pair_id","view_id",
                                              "support_view_id","cells")), "cross-model item or route mismatch")
        emit(dest/"cases.csv",rows)
        sha = {k:digest(dest/k) for k in ("cases.csv","ad.pt","qwen.pt")}
        write_json(dest/"audit.json",dict(schema="e002/semtrace-checked-v1",source=str(sample.run),
            manifest=sample.manifest_sha256,selection=context[-1],j8=worker.AUDIT,shards=shards,sha=sha,
            rows=len(rows),views_per_model=720,prefills=2*len(rows),dims=DIMS,grid24=worker.GRID24,
            menu_bitwise_different=differences,checker=digest(__file__),layout_checker=digest(j8check.__file__),
            note="Each .pt is indexed within its model by cases.csv index. Both N and V carry the V code and bin. "
                 "Raw hidden states were hashed on the worker. CPU verifies replay, layout, hashes and summary identities."))
        dest.rename(out)
    print(out,len(rows),differences)


if __name__=="__main__":
    run(**worker.j8.arguments(check=True))
