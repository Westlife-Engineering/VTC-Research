"""A13 independent CPU acceptance of warm starts and eight matched specialist trajectories."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
import sys
from tempfile import TemporaryDirectory

import torch

from . import fit_probe as fp, fit_read as fr, fit_training as ft, rate_training as rt
from . import supervision_ledger as sl, train_extension as te
from .continuation import protocol
from .exposure_audit import expect, read
from .host import Adapter, freeze_key
from .locks import ROOT, REAL, REVISION, digest
from .records import EXP, REGISTER, RUNS, new
from .routes import _bins
from .score_io import check

VERSION = "specialist-v1"
ARCHES = ("m512","t320")
ROUTES = ("wide","div")
STEPS = (48,96,192)
RATES = dict(base=.0001, slow=.00005)
PANEL = "tune_mixed_1536"
ANCHOR = "a13_anchor192"
ANCHOR_SHA = "6f713740c33eceabe95dbae92370b9e92d4a71cf8954e82657090a617bcd384b"
SPEC = "configs/a13-train.json"
PLAN_SHA = "1b4f661ed30dcedf14aee821b863588fbcfb00b9607d97865f46891e2dc31def"
TRAIN_SHA = "99b293d30b5401e6ad9ad6b4ddbd74bec4c3156e546d047dd645922ee07413b6"
LOCK_DIR = ROOT/"scores/a13-prereg"
TRAIN_DIR = ROOT/"scores/a13-training"
PARENT_SHA = {
    "m512":"dc97837aeb07c7564775af21797de06bc6b7610f89e0976d0a060f81fefc417d",
    "t320":"e78e899279c38990cf35bbf2b535adf2517e35c9d4dbdca8e1a971f9ea13a78a",
}
COMMON = dict(model_revision=REVISION, dataset_revision=REAL, env_hash=ft.ENV, timeout_seconds=1740,
              precision="BF16 host / FP32 adapter", attention="sdpa", start=0, stop=None, stride=1,
              side=448, taps=[16], slots=[0], ref_k=[16])
SOURCE = {"commit","source_hash","source_dir","soft_limit"}
CODE = {
    "lt/learn.py":"518fda65dc1d9a1c582ecda6d65587835ca7bbaefc401f87a4c8e64429088010",
    "lt/host.py":"89a41af7800ed88d7cbb5b14749cf7c77fe789ee1c4259fbce7be88e56e6de8f",
    "lt/routes.py":"05f7808baaa505f78ea4ec4decd38b4466290203917dca4603a479ceb0c59ded",
    "lt/routes_map.py":"06a2c45338a4f7bf539732b92121b0e608e515f033e77b6600850454f37445b0",
    "lt/data.py":"d503b9a0240d22c9b5fcced89e6bc750b06b20c4f0260076d71742a84eecf7a1",
    SPEC:TRAIN_SHA,
}


def manifest(name):
    return ROOT/"manifests"/(name+".jsonl")


def roster():
    path = LOCK_DIR/"a13-train.json"
    check(digest(LOCK_DIR/"SPECIALIST-EVAL.md")==PLAN_SHA and digest(path)==TRAIN_SHA, "A13 preregistration")
    spec = read(path)
    jobs = {j["label"]:dict(spec["common"], **j) for j in spec["jobs"]}
    for a in ARCHES:
        for r in ROUTES:
            for m,lr in RATES.items():
                job = jobs[f"A13-{a}-{r}-{m}"]
                expect(job, arch=a, routes=[r], lr=lr, k=16, panels=[PANEL])
                init = Path(job["init"])
                check(init.parent.parent==RUNS and init.name=="step-00384.pt", "warm parent")
                job.update(COMMON, init_sha256=PARENT_SHA[a], parents=[init.parent.name],
                           manifests={str(manifest(PANEL)):sl.TRAIN_ONLY[PANEL]})
    return jobs


def exact(c, spec):
    check(c.keys()==spec.keys()|SOURCE and fr.sha({k:c[k] for k in spec})==fr.sha(spec),
          "noncanonical A13 recipe")
    check(type(c["soft_limit"]) in (int,float) and 0<c["soft_limit"]<=1580, "run limit")


def precheck(c):
    """Worker gate before materializing training data. Only an incomplete shard can be resumed."""
    jobs = roster()
    check(c["label"] in jobs, "A13 training label")
    recipe = jobs[c["label"]]
    if "resume" in c:
        path = Path(c["resume"])
        check(path.parent.parent==RUNS and re.fullmatch(r"\d{8}T\d{6}Z-gpu41-[0-9a-f]{32}",path.parent.name),
              "resume run")
        old = read(path.parent/"config.json")
        check(protocol(old)==protocol(c), "resume protocol")
        result = read(path.parent/"result.json")
        expect(read(path.parent/"exit.json"),status="incomplete",rc=75)
        check(not result["complete"] and 0<result["step"]<192 and path.name==f"step-{result['step']:05d}.pt",
              "resume state")
        recipe.update(resume=str(path),resume_sha256=digest(path))
        recipe["parents"].append(path.parent.name)
    exact(c, recipe)
    check(digest(c["init"])==c["init_sha256"] and digest(manifest(PANEL))==sl.TRAIN_ONLY[PANEL],
          "A13 warm weights or training manifest")
    src = Path(c["source_dir"])
    check(digest(src/"sha256.json")==c["source_hash"], "source lock")
    index = read(src/"sha256.json")
    check(all(index[k]==digest(src/k)==v for k,v in CODE.items()) and
          index["lt/worker.py"]==digest(src/"lt/worker.py"), "source drift")
    rt.check_training_code(src)


def isolation(warm, tune):
    """Read held query identities only. The locked train catalog supplies support RGB hashes."""
    anchor = manifest(ANCHOR)
    check(digest(anchor)==ANCHOR_SHA and anchor.read_bytes()==
          b"".join(manifest(PANEL).read_bytes().splitlines(keepends=True)[:192]), "anchor prefix")
    paths = [manifest(fp.HOLD[s]) for s in fp.HOLD]
    checks = {}
    refs = {}
    for row in warm+tune:
        k = row["category"], row["camera"]
        value = (row["support_group_ids"][0],row["support_view_ids"][0],row["support_sha256s"][0])
        check(refs.setdefault(k,value)==value, "training support drift")
    rows = warm+tune
    for path in paths:
        check(digest(path)==fp.LOCK[path.stem], "holdout lock")
        with path.open("rb") as f:
            held = [{k:r[k] for k in ("group_id","view_id","image_sha256","rgb_sha256")}
                    for r in map(json.loads,f)]
        check(len(held)==fp.SIZE,"holdout size")
        rows.extend(held)
    categories = {k[0] for k in refs}
    check(len(refs)==120 and len(categories)==24, "support coverage")
    by_view = {v:(g,h) for g,v,h in refs.values()}
    pixels = set()
    for r in te.training_rows(te.DATA/"catalog.jsonl", categories):
        if r["view_id"] in by_view:
            check(by_view[r["view_id"]]==(r["group_id"],r["source_sha256"]) and r["visibility"]=="normal",
                  "training support catalog")
            pixels.add(r["rgb_sha256"])
    check(len(pixels)==len(refs), "missing support pixels")
    for key, values in zip(("group_id","view_id","image_sha256","rgb_sha256"),(*zip(*refs.values()), pixels)):
        ids = {row[key] for row in rows}
        check(len(ids)==len(rows) and ids.isdisjoint(values), "query/support or holdout collision "+key)
        checks[key] = len(ids)
    return dict(distinct=checks, training_supports=len(refs), support_groups=len({v[0] for v in refs.values()}),
                catalog=te.CATALOG, manifests={**fp.LOCK,ANCHOR:ANCHOR_SHA,PANEL:sl.TRAIN_ONLY[PANEL]})


def cache(rows):
    keys = {(r["view_id"],r["image_sha256"]) for r in rows}
    keys.update((r["support_view_ids"][0],r["support_sha256s"][0]) for r in rows)
    for vid,h in keys:
        ident = sha256(json.dumps(freeze_key(448,vid,h,[16]),sort_keys=True).encode()).hexdigest()
        path = ROOT/"cache/vision-448"/(ident+".pt")
        check(path.is_file() and path.stat().st_size>0,"missing training cache "+vid)
    return len(keys)


def preflight():
    check(digest(ROOT/"provenance/model.json")==ft.HOST and digest(ROOT/"provenance/pip.freeze")==ft.ENV,
          "host or environment")
    check(all(digest(EXP/k)==h for k,h in CODE.items()), "local code")
    rt.check_training_code(EXP)
    jobs = roster()
    panels = ft.training()
    tune = sl.training(PANEL)
    check(len(tune)==1536 and all(Counter(r["visibility"] for r in tune[i:i+8])==
          Counter(normal=2,invisible=2,visible=4) for i in range(0,1536,8)), "training balance")
    data = isolation(panels["a2_original_3072"], tune)
    data["cache_files"] = cache(tune)
    reports = {}
    for arch in ARCHES:
        d = Path(jobs[f"A13-{arch}-wide-base"]["init"]).parent
        a1 = RUNS/read(d/"config.json")["parents"][0]
        name = fp.source(arch,"original",384)
        for label,mode,folder in (("A1-"+arch,"warm",a1),(name,"original",d)):
            reports[label],_,_ = ft.inspect_run(folder,label,arch,mode,panels)
        check(reports[name]["stream"]==rt.STREAM and
              reports[name]["saved"][384]["file"]==PARENT_SHA[arch], "parent stream or weights")
    ft.compare(reports)
    return dict(parents=reports,data=data,version=VERSION,training_grid=TRAIN_SHA,preregistration=PLAN_SHA)


def state_check(state, shapes, lr, step):
    """Supplement SL1's moment reconstruction with FP32, nonzero warm start and reset checks."""
    weights = state["weights"]
    check(list(weights)==list(shapes) and all(w.shape==shapes[k] and w.dtype==torch.float32 and
          torch.isfinite(w).all() for k,w in weights.items()), "invalid Adapter")
    check(torch.count_nonzero(weights["up.weight"])>0, "empty inherited residual")
    group, = state["opt"]["param_groups"]
    expect(group, lr=lr, initial_lr=lr, weight_decay=0., betas=(.9,.999), eps=1e-8,
           amsgrad=False, maximize=False, params=list(range(len(shapes))))
    expect(state["scheduler"], base_lrs=[lr], _last_lr=[lr], last_epoch=step, _step_count=step+1)
    moments = state["opt"]["state"]
    check(set(moments)==(set(group["params"]) if step else set()), "AdamW reset or coverage")
    for v in moments.values():
        check(v["exp_avg"].dtype==v["exp_avg_sq"].dtype==torch.float32 and v["exp_avg_sq"].min()>=0,
              "AdamW moments")


class Exposure(sl.Exposure):
    def __init__(self):
        super().__init__()
        self.losses, self.layouts, self.references, self.features = [], [], [], []

    def observe(self, row, item):
        super().observe(row,item)
        ref, query = item["slots"]
        check(all(s["idx"]==sorted(s["idx"]) for s in item["slots"]) and
              ref["sources"]==[list(g) for g in _bins(16,16,4,4)] and
              ref["meta"]==dict(name="pool",k=16,hw=[16,16],grid=[4,4]) and
              query["meta"]==dict(name=item["route"],k=16,hw=[16,16]), "noncanonical visual layout")
        lengths = [fr.offsets(row["questions"][f]["prompt"])[-1]+30 for f in fp.SINGLES]
        check(item["lengths"]==lengths, "B3 menu lengths")
        self.losses.append(item["ce"])
        self.layouts.append(fr.sha([item[k] for k in ("view_id","route","supports","qids","lengths","slots")]))
        self.references.append(fr.sha([ref,item["supports"],item["qids"],lengths]))
        self.features.append(fr.sha(query))


def chain(d):
    parts = []
    while True:
        check(d.parent==RUNS and d.resolve()==d and d not in parts, "specialist chain")
        c = read(d/"config.json")
        precheck(c)
        parts.append(d)
        if "resume" not in c:
            return parts[::-1]
        d = Path(c["resume"]).parent


def audit(d, parent):
    parts = chain(d)
    reg = {p.name:read(REGISTER/(p.name+".json")) for p in parts}
    config = read(d/"config.json")
    arch, lr = config["arch"], config["lr"]
    route, = config["routes"]
    with torch.device("meta"):
        shapes = {k:p.shape for k,p in Adapter(arch).state_dict().items()}
    rates = [lr]*192
    history, runs, saved = [], [], {}
    book = Exposure()
    for part in parts:
        c,result,info,files,log,stream = sl.inspect(part,reg)
        lo,hi = result["initial_step"],result["step"]
        check(protocol(c)==protocol(config) and lo==len(history)<hi<=192 and
              (part==d)==result["complete"]==(hi==192), "chain coverage")
        expect(result, arch=arch, trainable=ft.PARAMS[arch], total_steps=192,
               cache_hits=16*(hi-lo), cache_writes=0, training_routes={route:8*(hi-lo)})
        if lo:
            expect(read(part/"continuation.json"),parent=runs[-1]["run"],step=lo,model=saved[lo]["model"],
                   checkpoint=saved[lo]["file"],checks=dict.fromkeys(
                       ("weights","opt","scheduler","random","numpy","torch","gpu"),True))
            check(c["resume_sha256"]==saved[lo]["file"] and result["stream"]==runs[-1]["stream"],
                  "resume parent")
        routes = sl.process(part,c,stream,lo,hi,rates,history,book,None)
        updates = history[lo:hi]
        check(routes==result["training_routes"] and math.isclose(fmean(u["ce"] for u in updates),result["mean_ce"])
              and sum(u["seconds"] for u in updates)<=info["optimizer_s"] and
              all(u["down"]>0 and 0<u["elapsed"]<=info["wall_s"] for u in updates), "route, gradient or time")
        current = sl.saved(part,files,result,log,history,rates,None)
        required = {v for v in c["save_steps"] if lo<v<=hi}|{hi}
        if lo==0:
            required.add(0)
        check(set(current)==required, "checkpoint coverage")
        for step,entry in current.items():
            path = part/f"step-{step:05d}.pt"
            state_check(torch.load(path,map_location="cpu",weights_only=False), shapes,lr,step)
            saved[step] = dict(entry,run=part.name)
        initial, = [json.loads(line) for line in log if line.startswith('{"arch":')]
        expect(initial, arch=arch,trainable=ft.PARAMS[arch],stream=result["stream"],initial=saved[lo]["model"],
               initial_step=lo,total=192,lr=lr)
        runs.append(dict(info,stream=result["stream"]))
    check(saved[0]["model"]==parent["weights"] and parent["file"]==config["init_sha256"] and
          len({x["model"] for x in saved.values()})==len(saved), "inheritance or unchanged weights")
    summary = book.summary()
    expect(summary,objects=1536,images=1536,questions=4608,qids=4608,events=1536,query_tokens=73728,
           ref_tokens=73728)
    windows = [ft.segment(history,book.losses,a,b) for a,b in zip((0,*config["save_steps"][:-1]),
                                                               config["save_steps"],strict=True)]
    return dict(arch=arch,route=route,lr=lr,label=c["label"],runs=runs,saved=saved,summary=summary,
                prefixes=book.prefixes,windows=windows,first={k:history[0][k] for k in ("ce","grad","up","down")},
                first_losses=fr.sha(book.losses[:8]),layouts=fr.sha(book.layouts),features=fr.sha(book.features),
                references=fr.sha(book.references),anchor=book.layouts[:192],steps=history)


def compare(reports):
    check(len({x["references"] for x in reports.values()})==1,"support, menu or sequence mismatch")
    for route in ROUTES:
        cells = [v for v in reports.values() if v["route"]==route]
        check(len(cells)==4 and len({v["layouts"] for v in cells})==1, "cross-arm layout mismatch")
        for arch in ARCHES:
            left,right = [v for v in cells if v["arch"]==arch]
            check(left["first_losses"]==right["first_losses"] and left["first"]==right["first"] and
                  left["saved"][0]["model"]==right["saved"][0]["model"], "pre-update mismatch")
    check(len({x["features"] for x in reports.values()})==2, "identical specialist features")
    check(len({v["saved"][t]["model"] for v in reports.values() for t in STEPS})==24, "reused candidates")


def collect(ids):
    jobs = roster()
    target = rt.assigned(ids,jobs)
    result = preflight()
    reports = {}
    for label,rid in target.items():
        arch = jobs[label]["arch"]
        prior = result["parents"][fp.source(arch,"original",384)]["saved"][384]
        reports[label] = audit(RUNS/rid,prior)
    compare(reports)
    result.update(reports=reports,runs=target)
    return result


def index(result):
    table = {}
    for arch in ARCHES:
        for route in ROUTES:
            for mode,steps in (("start",(0,)), ("base",STEPS), ("slow",STEPS)):
                owner = fp.source(arch,"original",384) if mode=="start" else f"A13-{arch}-{route}-{mode}"
                report = result["parents" if mode=="start" else "reports"][owner]
                for step in steps:
                    raw = step or 384
                    row = report["saved"][str(raw)]
                    run, = [r for r in report["runs"] if r["run"]==row["run"]]
                    path = RUNS/run["run"]/f"step-{raw:05d}.pt"
                    table[arch,route,mode,step] = dict(init=str(path),run=run["run"],owner=owner,
                        weights=row["weights" if mode=="start" else "model"],sha256=row["file"],
                        config=run["config"],evidence=run["evidence"])
    return table


def load(directory):
    folder = Path(directory)
    check(folder==TRAIN_DIR and folder.resolve()==folder,"A13 training directory")
    s = read(folder/"summary.json")
    expect(s,version=VERSION,preflight=False,preregistration=PLAN_SHA,training_grid=TRAIN_SHA,
           audit=digest(__file__),result=digest(folder/"training.json"))
    return read(folder/"training.json")


def accepted(directory=TRAIN_DIR):
    return index(load(directory))


def anchors(route,directory=TRAIN_DIR):
    check(route in ROUTES,"anchor route")
    return load(directory)["reports"][f"A13-m512-{route}-base"]["anchor"]


def verify(directory=TRAIN_DIR):
    result = load(directory)
    regenerated = collect(list(result["runs"].values()))
    check(fr.sha(result)==fr.sha(json.loads(json.dumps(regenerated))), "training audit changed")
    return index(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--preflight",action="store_true")
    g.add_argument("--runs",nargs=8)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU only")
    if args.preflight:
        result = preflight()
        print("preflight",result["data"],list(result["parents"]))
        if not args.out:
            return
    else:
        check(args.out==TRAIN_DIR,"use locked A13 training output")
        result = collect(args.runs)
    out = args.out
    check(out.parent==ROOT/"scores" and not out.exists() and (not args.preflight or out!=TRAIN_DIR),
          "new output directory")
    with TemporaryDirectory(dir=ROOT/"tmp") as tmp:
        folder = Path(tmp)/"audit"
        folder.mkdir()
        new(folder/"training.json",result)
        if not args.preflight:
            check(len(index(read(folder/"training.json")))==28,"incomplete grid")
        new(folder/"summary.json",dict(version=VERSION,preregistration=PLAN_SHA,training_grid=TRAIN_SHA,
            audit=digest(__file__),result=digest(folder/"training.json"),argv=sys.argv,preflight=args.preflight))
        folder.rename(out)
    print(out,digest(out/"summary.json"))


if __name__=="__main__":
    main()
