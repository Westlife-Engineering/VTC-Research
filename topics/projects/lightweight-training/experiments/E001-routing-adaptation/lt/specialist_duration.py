"""A13h. Matched step 192 minus 96 on frozen A13g predictions, at A13e's FPR."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

from . import specialist_dev_alarm as da, specialist_midpoint as mid
from .exposure_audit import expect
from .locks import ROOT, digest, disk
from .score_io import FIELDS, check, read_jsonl

sr, ta = da.sr, da.ta
MID = ROOT/"scores/a13-midpoint-20261228T131848Z-gpu41-e6c287ce-4ae4-424c-9d2c-e4c5ea3751a9"
END = ROOT/"scores/a13e-dev-alarm-20261228T122911Z-gpu41-4033d6d1-9f7c-4b2a-8a8e-186c98e236a6"
INPUTS = {
    MID/"summary.json": "483e352ad411465a0cf83e09263b857a3ca5fd184abe9c0136eac461f9d932f0",
    END/"summary.json": "cd5212b2446b27c8c40ff72a9be01f261330f4c75350167321889dc7b4be6eb6",
}
PLAN = "ca894e751b9e7ec2197116578d9204375e7be5bdd9c2833ad76bfea9b238e015"
STEPS = (96,192)
NATIVE = {"native_recall":"vis_alarm", "native_singles":"singles",
          "native_normal_fpr":"vis_alarm", "native_invisible_fpr":"vis_alarm"}
METRICS = (*NATIVE, "both_hit", "rank_recall", "rank_alarm_and_both_hit", "rank_invisible_fpr")


def receipts():
    for p,h in INPUTS.items():
        check(p.resolve()==p and digest(p)==h, "parent receipt "+str(p))
    g = da.tp.summary(MID, ("counts.csv","effects.csv","primary.csv","endpoints.csv"))
    e = da.tp.summary(END, ("points.csv","effects.csv","pooled.csv"))
    expect(g, groups=384, bootstrap=da.DRAWS, seed=da.SEED, source=da.tp.modules(g["source"]),
           parent_sha256=mid.RECEIPT, preregistration=mid.PLAN)
    expect(e, stage="A13e", draws=da.DRAWS, seed=da.SEED, source=da.tp.modules(e["source"]),
           protocol=da.PLAN, target_pct=ta.TARGET)
    check(g["files"][:2]==e["files"][:2] and e["inputs"][str(mid.PRIOR/"summary.json")]==mid.RECEIPT,
          "different A13 parents")
    return g,e


def collect(g,e):
    """Use only the manifests and predictions in the accepted A13g receipt."""
    files, obs = [], {}
    panels = sr.nr.load_panels(ROOT/"manifests", ("dev1","dev2"), 1, files)
    rows = panels["dev1"]+panels["dev2"]
    check(files==g["files"][:2] and len({r["group_id"] for r in rows})==len(rows)==384
          and all(r["role"]=="design" and r["support_role"]=="bank" for r in rows)
          and all(Counter(r["visibility"] for r in part)==dict(visible=96,normal=48,invisible=48)
                  for part in panels.values()), "development panels")
    parents = {}
    for ref,record in zip(g["runs"],g["files"][2:],strict=True):
        key = tuple(ref[k] for k in ("arch","train","mode","step"))
        a,t,m,s = key
        expect(ref, labels=["dev1","dev2"], k=16, fields=list(FIELDS), included=list(sr.ROUTES))
        expect(ref["protocol"], arch=a, k=16, ref_k=[16], seed=42)
        check(key not in obs and parents.setdefault(key[:3],ref["parent"])==ref["parent"],
              "duplicate endpoint or different trajectory")
        path = ROOT/"runs"/ref["run_id"]/"pred.jsonl"
        check(path.resolve()==path and path.parent.parent==ROOT/"runs" and
              (s!=192 or record in e["files"]), "deployment identity")
        expect(record, path=str(path), sha256=ref["hashes"]["pred.jsonl"], rows=len(rows)*8)
        pred = {}
        for p in read_jsonl(path,files):
            if p["route"]==t:
                qid = p["question_id"]
                check(qid not in pred, "duplicate question")
                pred[qid] = p
        check(files[-1]==record and len(pred)==len(rows)*4, "prediction digest or coverage")
        for r in rows:
            for f in FIELDS:
                q = r["questions"][f]
                expect(pred[q["question_id"]], run_id=ref["run_id"], group_id=r["group_id"],
                       view_id=r["view_id"], support_view_ids=r["support_view_ids"], field=f,
                       adapter=ref["match_adapter"], kq=16, kr=[16], kextra=0)
        obs[key] = [sr.observe(r,pred) for r in rows]
        print(ref["label"],ref["run_id"],"verified",flush=True)
    check(len(set(parents.values()))==8 and len({r["run_id"] for r in g["runs"]})==16,
          "training or deployment coverage")
    return panels,obs


def analyze(panels,obs,draws=da.DRAWS):
    rows = panels["dev1"]+panels["dev2"]
    check(set(obs)=={(*g,s) for g in mid.GRID for s in STEPS} and
          all(len(v)==len(rows) for v in obs.values()), "unpaired endpoints")
    idx,cut = np.arange(len(rows)),len(panels["dev1"])
    points,effects = [],[]
    for panel,ii in (("pooled",idx),("dev1",idx[:cut]),("dev2",idx[cut:])):
        y = np.array([rows[i]["visibility"] for i in ii])
        products = np.array([rows[i]["category"] for i in ii])
        w = ta.blocks(products,draws)
        sizes = {s:int((y==s).sum()) for s in ta.METRICS}
        for a,t,m in mid.GRID:
            header = dict(panel=panel,k=16,products=len(set(products)),arch=a,train=t,mode=m,route=t)
            pair = []
            for step in STEPS:
                seq = obs[a,t,m,step]
                data,info = ta.outcomes(y,[seq[i] for i in ii],w)
                rates = ta.rates(y,w,data)
                points.append(dict(header, step=step, **sizes, **info,
                                   **{name:v[0] for name,(v,_) in rates.items()}))
                pair.append({name:(v[0],data[name][0].copy()) for name,v in rates.items()})
            for state,names in ta.METRICS.items():
                for name in names:
                    if name not in METRICS:
                        continue
                    (before,x),(after,z) = [r[name] for r in pair]
                    diff = after-before
                    lo,hi,n = ta.recall.interval(diff)
                    change = z-x
                    up,down = change.clip(min=0).sum(), (-change).clip(min=0).sum()
                    check(n==draws and abs((up-down)/sizes[state]-diff[0])<1e-12, "item accounting")
                    effects.append(dict(header,metric=name,subset=state,n=sizes[state],
                                        subset_products=len(set(products[y==state])),before=before[0],
                                        after=after[0],delta=diff[0],lo=lo,hi=hi,draws=n,up=up,down=down))
    return dict(points=points,effects=effects)


def parity(tables,midpoint,endpoint):
    """Reproduce native paired changes from A13g and every matched final point from A13e."""
    def key(r):
        return tuple(r[k] for k in ("panel","arch","train","mode","route"))
    native = {(*key(r),NATIVE[r["metric"]],r["subset"]):r for r in tables["effects"]
              if r["metric"] in NATIVE}
    final = {key(r):r for r in tables["points"] if r["step"]==192}
    checked = dict(native=len(native),final=len(final),native_intervals=0)
    for old in midpoint:
        k = (*key(old),old["metric"],old["subset"])
        if k in native:
            r = native.pop(k)
            # A13g samples only products represented in the subset. A13e samples
            # every panel product to re-fit a common boundary for all three states.
            check(r["subset_products"]==int(old["products"]), "A13g subset coverage")
            fields = ("n","draws","before","after","delta","up","down")
            if r["subset_products"]==r["products"]:
                fields += ("lo","hi")
                checked["native_intervals"] += 1
            for f in fields:
                check(abs(r[f]-float(old[f]))<1e-12, "A13g mismatch "+str(k)+" "+f)
    for old in endpoint:
        if old["step"]=="192" and key(old) in final:
            r = final.pop(key(old))
            for f,v in r.items():
                if not isinstance(v,str):
                    check(abs(v-float(old[f]))<1e-12, "A13e mismatch "+str(key(old))+" "+f)
    check(not native and not final and len(tables["points"])==48 and checked["native"]==96 and checked["final"]==24, "parent coverage")
    return checked


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    d = cli.parse_args().out
    start = time.monotonic()
    check(__debug__ and socket.gethostname()=="gpu41" and os.getenv("CUDA_VISIBLE_DEVICES")==""
          and os.sched_getaffinity(0)<={48,49}, "CPU allocation")
    disk(4<<20)
    check(d.parent==ROOT/"scores" and d.resolve()==d and not d.exists() and not d.is_symlink(),
          "fresh score path")
    marker = b"<!-- end protocol -->\n"
    plan = (sr.EXP/"records/SPECIALIST-DURATION.md").read_bytes()
    check(marker in plan and sha256(plan.split(marker)[0]+marker).hexdigest()==PLAN and
          (ta.TARGET,da.DRAWS,da.SEED,ta.td.fc.SEED)==(20,2000,20261228,20261228), "protocol drift")
    g,e = receipts()
    modules = da.tp.modules((*g["source"],*e["source"],"specialist_duration"))
    tables = analyze(*collect(g,e))
    check(all(r["products"]==24 for r in tables["points"]), "product coverage")
    with (MID/"effects.csv").open() as f, (END/"points.csv").open() as h:
        matched = parity(tables,csv.DictReader(f),csv.DictReader(h))
    check(modules==da.tp.modules(modules) and (g,e)==receipts(), "source drift")
    sr.vs.save(d,tables,dict(stage="A13h",kind="score-only",protocol=PLAN,source=modules,
        inputs={str(p):h for p,h in INPUTS.items()},files=g["files"],checked=matched,
        parents=[r["run_id"] for r in g["runs"]],steps=STEPS,seed=da.SEED,draws=da.DRAWS,
        target_pct=ta.TARGET,training_seed=42,host=socket.gethostname(),cpus=sorted(os.sched_getaffinity(0)),
        command=sys.orig_argv,python=sys.version,numpy=np.__version__,gpu_hours=0,elapsed=time.monotonic()-start))
    print(d,digest(d/"summary.json"),matched)


if __name__=="__main__":
    main()
