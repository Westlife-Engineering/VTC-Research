"""R3 CPU audit of one physical reference in one or two prompt slots."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from . import reference_score as rs
from .control_score import digest, load_panels, model_lock, read, stable
from .field_order import TOKENIZER
from .score import bootstrap, interval, slices, specific
from .score_io import check, FIELDS

EXP = Path(__file__).resolve().parents[1]
SHA = "e8ed082a580500de8ec54d4d476f58184afc2291b8e8cde20787bcfe3244eb13"
FORMAT = "55ec203d206ab9a77948f3360c355a137daa3dff0eeab542c57d8d3648f26e5d"
OLD = {"R69-dev-1-m512": "20261227T221747Z-gpu41-36b5ce81886d454db1986e51c08cdf13",
       "R69-dev-1-e1_map": "20261227T230053Z-gpu41-0eb475f488724711b7e1354e06ae0439",
       "R2-AA8": "20261227T230052Z-gpu41-abc7a9d60a9b47ccb258f041f7a50749"}
DEVS = ("dev1","dev2")
ADAPTERS = ("m512","e1_map")
BASES = ("wide","global")
KINDS = ("fine","coarse","tile","repeat")
SHAPES = {f"format_{b}_{t}_{s}": (b,t,s) for b in BASES for t in KINDS for s in (1,2)}


def registered(root, d):
    rec = read(EXP/"results"/"runs"/(d.name+".json"))
    check(rec["status"] == "passed" and rec["config_hash"] == digest(d/"config.json")
          and rec["evidence"][0]["sha256"] == digest(d/"evidence.json"), "unregistered output")
    check(read(d/"exit.json")["status"] == "passed" and
          read(d/"request.json")["config_sha256"] == rec["config_hash"], "run provenance")
    c, res = read(d/"config.json"), read(d/"result.json")
    label = c["label"]
    check(label not in OLD or OLD[label] == d.name, "wrong historical run")
    repeated = label == "R2-AA8"
    rs.expect(c, label, action="eval", model_revision=rs.MODEL, dataset_revision=rs.DATA, side=448,
              taps=[8,16,24], k=64, fields=list(FIELDS), panels=list(DEVS), start=0, stride=1, stop=None,
              slots=[0,0] if repeated else [0], ref_k=[8,8] if repeated else [16],
              manifests={str(root/"manifests"/(s+".jsonl")): rs.LOCKS[s] for s in DEVS})
    check(c.get("micro_eval",4)==4 and c["adapter"] in ADAPTERS and len(set(c["routes"])) == len(c["routes"])
          and c.get("feature") == ("map" if c["adapter"] == "e1_map" else None), "weight or B4")
    n = len(c["routes"])*384
    rs.expect(res, label, complete=True, processed=384, layouts=n, predictions=n*4,
              panels={s:n*2 for s in DEVS})
    files = ["config.json","request.json","exit.json","result.json","pred.jsonl","layouts.jsonl.gz",
             "panel-dev1.jsonl","panel-dev2.jsonl"]
    ledger = read(d/"evidence.json")
    hashes = {f:digest(d/f) for f in files}
    check(all(hashes[f] == ledger[f]["sha256"] for f in files), "evidence drift")
    check((d/"pred.jsonl").read_bytes() == b"".join((d/f"panel-{p}.jsonl").read_bytes() for p in DEVS),
          "panel order")
    src = Path(c["source_dir"])
    lock = model_lock(c,res)
    if label not in OLD:
        source = read(src/"sha256.json")
        for f in ("lt/learn.py","lt/reference_format.py","lt/routes.py","lt/evidence.py"):
            check(source[f] == digest(src/f), "source drift")
        check(source["lt/reference_format.py"] == FORMAT, "R3 operator")
    return c, dict(label=label, run=d.name, hashes=hashes, source=c["source_hash"], protocol=lock)


def rebuild(z, kind, count):
    """Rebuild all 16 vectors before slicing. Repeated anchor positions are intentional."""
    check(kind in KINDS and count in (1,2), "invalid format")
    grid = np.arange(256).reshape(16,16)
    fine = grid.reshape(4,4,4,4).transpose(0,2,1,3).reshape(16,16)
    coarse = grid.reshape(2,8,4,4).transpose(0,2,1,3).reshape(8,32)
    if kind == "fine":
        sources = fine
    elif kind == "coarse":
        sources = np.repeat(coarse.reshape(2,4,32), 2, axis=0).reshape(16,32)
    else:
        sources = np.tile(coarse, (2,1))
    idx = (sources if kind == "repeat" else fine)[:,0].tolist()
    values = z[torch.tensor(sources)].float().mean(1).to(z.dtype)
    refs = []
    for i, part in enumerate(values.chunk(count)):
        s = slice(i*len(part),(i+1)*len(part))
        refs.append(dict(idx=idx[s], sources=sources[s].tolist(), feature_sha256=rs.signature(part)))
    return refs, rs.signature(values)


@lru_cache(maxsize=1024)
def reference(root, vid, sha, kind, count):
    return rebuild(rs.cached(root, vid, sha), kind, count)


@lru_cache(maxsize=1024)
def query_digest(root, vid, sha, indices):
    return rs.signature(rs.cached(root,vid,sha)[list(indices)])


def layout(root, row, t, ad, shape, old, locks):
    base, kind, count = shape
    sid = row["support_view_ids"][0]
    expected, joined = reference(root, sid, row["support_sha256s"][0], kind, count)
    refs, q = t["slots"][:-1], t["slots"][-1]
    check(len(refs)==count, "actual slot count")
    for i, (slot, wanted) in enumerate(zip(refs, expected, strict=True)):
        if old:
            meta = dict(name="pool", hw=[16,16], k=16//count, grid=[4//count,4])
        else:
            meta = dict(name=t["route"], hw=[16,16], k=16//count, diagnostic=True,
                        physical_support=0, slot=i, slots=count, kind=kind)
        check(slot == dict(**wanted, meta=meta), "slot anchors, donors or actual ordered tensor")
    anchors = [j for slot in refs for j in slot["idx"]]
    stable(locks["ordered"], (sid,kind), (joined,anchors), "full tensor across slot formats")
    stable(locks["content"], (sid,"tile" if kind=="repeat" else kind), joined, "tile/repeat values")
    stable(locks["anchors"], (sid,kind=="repeat"), anchors, "local position drift")
    vid = row["view_id"]
    idx = q["idx"]
    check(len(idx)==64 and idx == sorted(set(idx)) and 0 <= idx[0] <= idx[-1] < 256
          and q["sources"] == [[i] for i in idx] and q["meta"]["name"] == base
          and q["feature_sha256"] == query_digest(root,vid,row["image_sha256"],tuple(idx)), "query feature")
    if ad == "e1_map":
        check(q["meta"]["control"]=="aligned" and q["meta"]["evidence"]=="map"
              and len(q["meta"]["selected_wide"])==64
              and all(len(bytes.fromhex(q[f]))==32 for f in ("adapted_sha256","extra_sha256")), "map branch")
    else:
        check("extra_sha256" not in q and "adapted_sha256" not in q, "unexpected map")
    stable(locks["query"], (ad,base,vid), q, "original or adapted query")
    stable(locks["raw"], (base,vid), (idx,q["feature_sha256"]), "cross-adapter query")


def check_prediction(p, row, field, ad, route, run, t, length, count, repeated, tok, vocab):
    q = row["questions"][field]
    sizes = [16//count]*count
    actual = [len(slot["idx"]) for slot in t["slots"][:-1]]
    check(actual == sizes, "slot lengths")
    if route.startswith("format_"):
        check(p["slot_kr"]==sizes and all(type(n) is int for n in p["slot_kr"]), "physical-slot drift")
    rs.expect(p, route, run_id=run, adapter=ad, route=route, object_id=row["object_id"],
              group_id=row["group_id"], view_id=row["view_id"], layout_id=t["id"], field=field,
              question_id=q["question_id"], option_order=[q["option_ids"][s] for s in q["letters"]],
              support_view_ids=row["support_view_ids"]*(2 if repeated else 1), kr=sizes if repeated else [16],
              kq=64, kextra=0, length=length, target=q["target"],
              prompt_sha256=sha256(q["prompt"].encode()).hexdigest())
    check(type(p["first_id"]) is int and 0 <= p["first_id"] < vocab and
          tok.decode([p["first_id"]],skip_special_tokens=False) == p["pred"]
          and isinstance(p["logits"],list) and len(p["logits"]) == len(q["letters"])
          and all(type(v) in (float,int) and math.isfinite(v) for v in p["logits"]), "first token or scores")
    if p["pred"] in q["letters"]:
        check(p["logits"][q["letters"].index(p["pred"])] == max(p["logits"]), "greedy conflict")


def collect(root, paths):
    config = EXP/"configs/r3.json"
    check(digest(config)==SHA, "R3 plan drift")
    plan = read(config)
    jobs = {j["label"]:{**plan["common"],**j} for j in plan["jobs"]}
    todo, runs, files = {}, [], []
    locks, answers = defaultdict(dict), defaultdict(dict)
    for d in [*(root/"runs"/name for name in OLD.values()), *paths]:
        c, run = registered(root,d)
        tag = c["label"]
        check(tag not in todo, "duplicate run")
        if tag not in OLD:
            check(tag in jobs and all(c[k]==v for k,v in jobs[tag].items() if k!="parents"), "R3 job")
        common = {k:v for k,v in run["protocol"].items() if k not in ("ref_k","slots")}
        stable(locks["model"], c["adapter"], common, "checkpoint or template")
        todo[tag] = (d,c)
        runs.append(run)
    check(todo.keys() == (jobs.keys() | OLD.keys()), "missing job")
    panels = load_panels(root/"manifests",DEVS,1,files)
    rows = [v for panel in DEVS for v in panels[panel]]
    check(len(rows)==len({r["group_id"] for r in rows})==384, "development coverage")
    check(digest(TOKENIZER)==rs.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    vocab = tok.get_vocab_size()
    for tag, (d,c) in todo.items():
        old, repeated, ad = tag in OLD, tag=="R2-AA8", c["adapter"]
        with gzip.open(d/"layouts.jsonl.gz") as f, (d/"pred.jsonl").open("rb") as stream:
            for i, row in enumerate(rows):
                for j, route in enumerate(c["routes"]):
                    t = rs.parse(next(f))
                    rs.expect(t, tag, id=i*len(c["routes"])+j, view_id=row["view_id"], route=route)
                    preds = [rs.parse(next(stream)) for _ in FIELDS]
                    if old and route not in BASES:
                        continue
                    shape = ((route,"repeat",2) if repeated else (route,"fine",1)) if old else SHAPES[route]
                    base, kind, count = shape
                    layout(root,row,t,ad,shape,old,locks)
                    dest = answers[ad,base,"historical" if old else kind,count]
                    check(len(t["positions"])==4, "four position digests")
                    for field,p,sig in zip(FIELDS,preds,t["positions"],strict=True):
                        q = row["questions"][field]
                        seq = rs.sequence(tok,q["prompt"],count)
                        expected,length = rs.position(seq,t["slots"])
                        check(expected == sig, "M-RoPE")
                        check_prediction(p,row,field,ad,route,d.name,t,length,count,repeated,tok,vocab)
                        qid = q["question_id"]
                        stable(locks["rope"],(qid,base,kind=="repeat",count),sig,"shared M-RoPE")
                        check(qid not in dest,"duplicate question")
                        dest[qid] = dict(first=p["first_id"], scores=p["logits"], position=sig, length=length,
                            query_start=seq[0][-1]+15*count, answer=p["pred"])
            check(not f.read() and not stream.read(), "trailing records")
    expected = {(a,b,t,n) for a in ADAPTERS for b,t,n in SHAPES.values()}
    expected.update((a,b,"historical",n) for a in ADAPTERS for b in BASES for n in (1,2)
                    if a=="m512" or n==1)
    check(answers.keys()==expected and all(len(v)==1536 for v in answers.values()), "arm coverage")
    joined = [dict(support=vid, kind=k, ordered_sha256=sha, anchors=" ".join(map(str,idx)))
              for (vid,k),(sha,idx) in locks["ordered"].items()]
    return panels,answers,joined,dict(files=files,runs=runs,tokenizer=rs.TOKENIZER)


def contrasts(ad):
    yield "replay", ("historical",1), ("fine",1)
    if ad=="m512":
        yield "replay", ("historical",2), ("repeat",2)
    for t in KINDS:
        yield "split", (t,1), (t,2)
    for n in (1,2):
        yield "pool", ("fine",n), ("coarse",n)
        yield "order", ("coarse",n), ("tile",n)
        yield "anchors", ("tile",n), ("repeat",n)


def difference(left, right, family):
    check(left.keys()==right.keys() and left, "question alignment")
    keys = list(left)
    rope = sum(left[k]["position"]!=right[k]["position"] for k in keys)
    delta = {right[k]["length"]-left[k]["length"] for k in keys}
    offsets = {right[k]["query_start"]-left[k]["query_start"] for k in keys}
    check(len(delta)==len(offsets)==1 and rope==(len(keys) if family in ("split","anchors") else 0),
          "unexpected position changes")
    length, shift = delta.pop(), offsets.pop()
    check((length>0 and shift>0) if family=="split" else (length==shift==0), "unexpected text offsets")
    diffs = np.asarray([np.subtract(right[k]["scores"],left[k]["scores"]) for k in keys])
    return dict(n=len(keys), first_changes=sum(left[k]["first"]!=right[k]["first"] for k in keys),
                logit_changes=int((diffs!=0).any(1).sum()), max_abs=float(np.abs(diffs).max()),
                mae=float(np.abs(diffs).mean()), positions_changed=rope, length_delta=length,
                query_position_delta=shift)


def flags(row, pred):
    out = {}
    for name in FIELDS:
        q = row["questions"][name]
        p = pred[q["question_id"]]
        out[name] = p["answer"] == q["answer"]
        if name=="vis":
            out["alarm"] = q["option_ids"].get(p["answer"])=="Yes"
        if name=="loc" and row["visibility"]=="visible":
            out["forced_loc"] = specific(q,p["scores"])["specific_top1"]
    return out


def tables(panels, answers, draws, seed):
    result = defaultdict(list)
    pooled = [v for p in panels.values() for v in p]
    for ad in ADAPTERS:
        for base in BASES:
            for family, before, after in contrasts(ad):
                a,b = [answers[(ad,base,*s)] for s in (before,after)]
                info = dict(adapter=ad,base=base,family=family,left="%s_%s"%before,right="%s_%s"%after)
                for field in FIELDS:
                    keys = [r["questions"][field]["question_id"] for r in pooled]
                    diff = difference({q:a[q] for q in keys},{q:b[q] for q in keys},family)
                    result["replay" if family=="replay" else "logits"].append(dict(**info,field=field,**diff))
                    if family=="replay":
                        for q in keys:
                            if a[q] != b[q]:
                                result["mismatch"].append(dict(**info,field=field,question_id=q,
                                    original=a[q]["answer"], replay=b[q]["answer"],
                                    first_changed=a[q]["first"]!=b[q]["first"],
                                    scores_changed=a[q]["scores"]!=b[q]["scores"],
                                    max_abs=max(abs(x-y) for x,y in zip(a[q]["scores"],b[q]["scores"]))))
                if family=="replay":
                    continue
                for panel, part in [*panels.items(), ("pooled",pooled)]:
                    for subset in ("visible","normal","invisible","tiny"):
                        if subset=="tiny" and panel!="pooled":
                            continue
                        rows = [r for r in part if subset in slices(r)]
                        fields = list(flags(rows[0],a))
                        x,y = [np.asarray([list(flags(r,arm).values()) for r in rows],float) for arm in (a,b)]
                        diff = y-x
                        groups = [r["category"] for r in rows]
                        rep = bootstrap(diff,groups,draws,seed)
                        for j, field in enumerate(fields):
                            result["paired"].append(dict(**info,panel=panel,subset=subset,metric=field,n=len(rows),
                                products=len(set(groups)),before=int(x[:,j].sum()),after=int(y[:,j].sum()),
                                up=int((diff[:,j]>0).sum()),down=int((diff[:,j]<0).sum()),delta=diff[:,j].mean(),
                                **interval(None if rep is None else rep[:,j])))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",nargs="+",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(a.out.parent.resolve()==(root/"scores").resolve() and a.out.name.startswith("reference-format-audit-")
          and a.bootstrap>0 and a.seed>=0 and os.environ.get("CUDA_VISIBLE_DEVICES")=="", "audit settings")
    panels,answers,joined,meta = collect(root,a.runs)
    report = tables(panels,answers,a.bootstrap,a.seed)
    report["tensors"] = joined
    exact = not report.get("mismatch")
    a.out.mkdir(exist_ok=True)
    hashes = {}
    for name, rows in report.items():
        path = a.out/(name+".csv")
        with path.open("x",newline="",encoding="utf-8") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        hashes[path.name] = digest(path)
    src = {f:digest(Path(__file__).with_name(f+".py")) for f in ("reference_format_audit","reference_score",
           "control_score","field_order","score","score_io","score_compare")}
    summary = dict(**meta,source=src,command=sys.argv,outputs=hashes,groups=384,config=SHA,bootstrap=a.bootstrap,
                   seed=a.seed,replay_exact=exact)
    with (a.out/"summary.json").open("x") as f:
        json.dump(summary,f,allow_nan=False,indent=2)
    print(hashes)
    check(exact, "historical replay differs: see mismatch.csv")


if __name__=="__main__":
    main()
