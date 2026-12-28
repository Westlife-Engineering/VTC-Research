"""A8c. Transfer independent normal-only thresholds to the accepted A11 endpoints."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import control_score as cs, global_calibration as gc, recipe_deployment as rd
from .fit_recall import ratio
from .dispatch import EXP, new, read
from .locks import ROOT, digest
from .score_io import check, STEMS_V1

PLAN = "b72562aaa17e080263d2c46aa0efbb24cc2ee426dfa7c3c9de9dfa2d7c22658d"
CONFIG = EXP/"configs/a8c-cal.json"
CONFIG_SHA = "e2c0740a02f8555610d2af4510ff8202cc0e86200267c55363d634a595fb2c39"
CELLS = rd.cells(rd.recipes("fork"))


def registered_weights():
    """Build the config from registered training metadata without loading models or scores."""
    keys = sorted(set(rd.recipes("fork").values()))
    ids = rd.fd.registrations({rd.owner(*key):None for key in keys})
    parents = {}
    for key in keys:
        name = rd.owner(*key)
        run = ids[name]
        d = ROOT/"runs"/run
        rec = read(EXP/"results/runs"/(run+".json"))
        evidence = d/"evidence.json"
        check(rec["run_id"]==run and rec["label"]==name and rec["action"]=="train" and
              rec["artifact_uri"]==str(d) and rec["evidence"][0]["sha256"]==digest(evidence),
              "training registration")
        ckpt = d/"step-00384.pt"
        parents[key] = dict(init=str(ckpt),init_sha256=read(evidence)[ckpt.name]["sha256"])
    return parents


def configuration(parents):
    common = dict(action="eval", deterministic=True, require_cache=True, micro_eval=1,
                  panels=["cal"], fields=["vis"], routes=list(rd.nt.ROUTES))
    jobs = []
    for a,m,t,k in CELLS:
        parent = parents[a,m,t]
        jobs.append(dict(label=f"A8c-cal-{k}-{m}-{a}-{t}", adapter=f"a8c_{m}_{a}_{t}_{k}",
                         arch=a,k=k,init=parent["init"],init_sha256=parent["init_sha256"],
                         calibration_preregistration=PLAN))
    return dict(batch="A8c.cal",common=common,jobs=jobs)


def load_panels(files):
    panels = cs.load_panels(ROOT/"manifests",("cal",*rd.nr.PANELS),1,files)
    cal = panels["cal"]
    check(len(cal)==480 and all(r["visibility"]=="normal" and r["role"]=="calibration" for r in cal),
          "normal calibration only")
    for name in rd.nr.PANELS:
        dev = panels[name]
        cats = {r["category"] for r in dev}
        check(len(cats)==24 and Counter(r["category"] for r in cal)=={c:20 for c in cats} and
              Counter(r["visibility"] for r in dev)==dict(normal=48,visible=96,invisible=48) and
              all(r["role"]=="design" for r in dev), "development balance")
    rows = cal+panels["dev1"]+panels["dev2"]
    for key,ref in (("group_id","support_group_ids"),("view_id","support_view_ids"),
                    ("image_sha256","support_sha256s")):
        ids = {r[key] for r in rows}
        check(len(ids)==len(rows) and ids.isdisjoint(r[ref][0] for r in rows), "overlap "+key)
    check(len({r["rgb_sha256"] for r in rows})==len(rows) and all(r["support_role"]=="bank" and
          r["questions"]["vis"]["prompt"].splitlines()[0]==STEMS_V1["design"]["vis"] for r in rows),
          "image, support or visibility stem")
    return panels


def accepted(path,sha):
    """Check the explicit A11 acceptance hash before any evaluation prediction is opened."""
    check(path and path.name=="summary.json" and path.parent.parent==ROOT/"scores" and
          path.resolve()==path and digest(path)==sha, "A11 receipt path or SHA")
    a11 = cs.read(path)
    check(a11["preregistration"]==rd.PLAN and a11["a6c_sha256"]==rd.RECEIPT and
          (a11["groups"],a11["bootstrap"],a11["seed"])==(384,gc.DRAWS,gc.SEED) and
          set(a11["outputs"])=={"effects.csv","counts.csv","primary.csv","endpoints.csv"} and
          all(digest(path.parent/f)==h for f,h in a11["outputs"].items()), "A11 acceptance")
    with (path.parent/"endpoints.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["policy"] in ("base","tail_cosine")]
    endpoints = {(r["arch"],r["policy"],int(r["step"]),int(r["k"])):r for r in rows}
    check(set(endpoints)==set(CELLS) and len(rows)==len({r["run"] for r in rows})==len(CELLS),
          "A11 deployment endpoints")
    return a11,endpoints


def development(a11,endpoints,plan,panels,files,trace,tok):
    old,_,parents,replay,jobs,specs,_ = plan
    check(a11["constant_replay"]==replay and a11["definitions"]==old["definitions"] and
          a11["files"][:2]==old["files"][:2]==files[1:3], "A11 training or panels")
    prior = {r["label"]:r for r in a11["runs"]}
    out, runs = {},[]
    for cell in CELLS:
        a,m,t,k = cell
        rec = endpoints[cell]
        label = rd.label(*cell)
        src = parents[a,m,t]
        check(rec["label"]==label and rec["mode"]==m and rec["run"]==prior[label]["run_id"] and
              rec["parent"]==Path(src["init"]).parent.name and rec["checkpoint_sha256"]==src["init_sha256"]
              and rec["weights"]==src["model"], "A11 checkpoint")
        if cell not in jobs:
            d = ROOT/"runs"/rec["run"]
            c,_,proof = rd.vs.registered(d,ROOT,EXP)
            file = f"a11-{k}-fork"
            check(read(EXP/"configs"/(file+".json"))==specs[file] and
                  rd.nt.planned(EXP,c,file)==a11["configuration"][file], "A11 job plan")
            jobs[cell] = d,c,proof
        job = rd.validate_job(cell,jobs[cell],parents,old)
        check(job[0].name==rec["run"], "A11 run changed")
        raw,run = rd.vs.ingest(job,ROOT,panels,files,tok,trace,None)
        check(all(prior[label][f]==v for f,v in run.items()) and run["batches"]==[4], "A11 run receipt")
        runs.append(prior[label])
        for route,preds in raw.items():
            items = []
            for row in panels["dev1"]+panels["dev2"]:
                q = row["questions"]["vis"]
                answer,score = cs.semantic(q,preds[q["question_id"]])
                item = rd.fd.observe(row,preds)
                check(score==item["vis_score"] and (answer=="Yes")==item["vis_alarm"], "menu alignment")
                items.append(dict(item,vis_invalid=answer=="invalid"))
            out[(*cell,route)] = items
        print(label,rec["run"],"verified",flush=True)
    check({k:rd.nr.trace_hash(trace[k]) for k in a11["trace"]}==a11["trace"]==old["trace"],
          "A11 support, query or position drift")
    return out,runs


def calibration_job(d,cell,source,panels,files,trace,tok,old):
    a,m,t,k = cell
    c,res,proof = rd.vs.registered(d,ROOT,EXP)
    card = read(EXP/"results/runs"/(d.name+".json"))
    allowed = (rd.fp.COMMON-{"fit_choice","fit_choice_sha256"}) | {
        "init","init_sha256","arch","adapter","routes","micro_eval","require_cache","calibration_preregistration"}
    check(set(c)<=allowed and rd.nt.planned(EXP,c,"a8c-cal")==CONFIG_SHA and
          c["manifests"]=={str(ROOT/"manifests/cal.jsonl"):cs.LOCK["cal"]} and
          c["taps"]==[16] and (c["start"],c["stop"],c["stride"])==(0,None,1) and
          (c["arch"],c["k"],c["init"],c["init_sha256"])==(a,k,source["init"],source["init_sha256"]) and
          card["parent_run_ids"]==c["parents"] and card["acceptance"]["weights"]==res["weights"]==source["model"]
          and rd.nr.definitions(c,True)==old["definitions"] and c["env_hash"]==old["runs"][0]["protocol"]["env_hash"]
          and (res["processed"],res["cache_hits"],res["cache_writes"])==(480,960,0), "calibration job")
    run = cs.run_predictions(d,panels,1,set(),{},{},files)
    check(run["batches"]==[1], "one calibration question per request")
    for key,value in trace["host"].items():
        check(run["protocol"][key]==value, "host or text template")
    obs = {r:[] for r in rd.nt.ROUTES}
    with gzip.open(d/"layouts.jsonl.gz") as layouts,(d/"pred.jsonl").open("rb") as stream:
        for row in panels["cal"]:
            q,vid = row["questions"]["vis"],row["view_id"]
            for route in rd.nt.ROUTES:
                layout,p = rd.vs.rs.parse(next(layouts)),rd.vs.rs.parse(next(stream))
                ref,query = layout["slots"]
                rd.vs.validate_slot(ref,"pool",16,vid,trace,None)
                rd.vs.validate_slot(query,route,k,vid,trace,None)
                cs.stable(trace["support"],row["support_view_ids"][0],ref,"reference")
                cs.stable(trace["cal_query"],(k,route,vid),query,"calibration query")
                position = rd.vs.fo.positions(rd.vs.fo.tokens(tok,q["prompt"],1),layout["slots"],16)
                check(p["question_id"]==q["question_id"] and p["route"]==route and
                      p["layout_id"]==layout["id"] and p["adapter"]==c["adapter"] and
                      type(p["first_id"]) is int and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"]
                      and layout["positions"]==[position[0]] and position[1]==p["length"], "calibration order")
                cs.stable(trace["cal_position"],(k,route,vid),position,"calibration position")
                answer,score = cs.semantic(q,p)
                obs[route].append(dict(vis_alarm=answer=="Yes",vis_invalid=answer=="invalid",
                                       vis_score=score,correct=answer=="No"))
        check(not layouts.read() and not stream.read(), "trailing calibration records")
    check(res["correct"]=={r:{"vis":sum(v["correct"] for v in items)} for r,items in obs.items()},
          "calibration raw answer count")
    return obs,dict(**run,**proof,label=c["label"],arch=a,mode=m,step=t,k=k,parent=c["parents"][0],
                    cache_hits=res["cache_hits"],cache_writes=res["cache_writes"])


def collect(a11,endpoints):
    plan = rd.prepare(part="fork")
    old,_,parents,_,_,_,_ = plan
    spec = configuration(parents)
    check(read(CONFIG)==spec and digest(CONFIG)==CONFIG_SHA, "calibration job plan")
    files,trace = [],defaultdict(dict)
    panels = load_panels(files)
    ids = rd.fd.registrations({j["label"]:None for j in spec["jobs"]})
    tok = rd.fit_read.tokenizer()
    dev,runs = development(a11,endpoints,plan,panels,files,trace,tok)
    cal = {}
    for cell,j in zip(CELLS,spec["jobs"],strict=True):
        d = ROOT/"runs"/ids[j["label"]]
        obs,run = calibration_job(d,cell,parents[cell[:3]],panels,files,trace,tok,old)
        cal.update({(*cell,r):items for r,items in obs.items()})
        runs.append(run)
        print(j["label"],d.name,"verified",flush=True)
    costs = {v["run_id"]:read(ROOT/"runs"/v["run_id"]/"exit.json")["gpu_hours"] for v in runs}
    return panels,dev,cal,dict(files=files,runs=runs,training=list(parents.values()),run_gpu_hours=costs,
          tokenizer=rd.vs.rs.TOKENIZER,trace={k:rd.nr.trace_hash(trace[k]) for k in
          ("support","query","position","cal_query","cal_position")})


def policies(dev,cal,cw,info,thresholds):
    """Draw zero uses all 480 normal cases. Each subsequent draw refits from cal only."""
    raw = np.array([r["vis_alarm"] for r in cal+dev])
    scores = np.array([r["vis_score"] for r in cal+dev],float)
    check(len(cal)==480 and len(dev)==384 and np.isfinite(scores).all() and
          np.isin(raw,(0,1)).all(), "visibility scores")
    yield "raw",raw.astype(bool)[None,:]
    yield "margin0",(scores>0)[None,:]
    alarm = gc.gate(scores,scores[:len(cal)],cw,10,info,thresholds)
    check(np.all((alarm[:,:len(cal)]*cw).sum(axis=1)<=48), "calibration budget")
    yield "cal10",alarm


def summarize(panels,dev,cal,draws):
    rows = panels["dev1"]+panels["dev2"]
    state = np.array([r["visibility"] for r in rows])
    member = np.array([name for name in rd.nr.PANELS for _ in panels[name]])
    dw,cw = gc.sample_weights(rows,panels["cal"],draws)
    weights = np.hstack((cw,dw))
    cats = np.array([r["category"] for r in panels["cal"]+rows])
    subset = {("cal","normal","vis_alarm"):np.arange(480)}
    for panel in ("pooled",*rd.nr.PANELS):
        for label in gc.SUBSETS:
            ids = 480+np.flatnonzero((state==label) & ((member==panel) | (panel=="pooled")))
            subset[panel,label,"vis_alarm"] = ids
            if label=="visible":
                subset[panel,label,"singles"] = ids
    check(set(dev)==set(cal)=={(*cell,r) for cell in CELLS for r in rd.nt.ROUTES}, "arm coverage")
    counts,thresholds,stats = [],[],defaultdict(dict)
    for arm,items in dev.items():
        a,m,t,k,route = arm
        info = dict(arch=a,mode=m,step=t,k=k,route=route)
        invalid = np.array([r["vis_invalid"] for r in cal[arm]+items])
        attrs = np.array([r["type_hit"] and r["loc_hit"] for r in items],bool)
        native = np.array([r["singles"] for r in items],bool)
        for policy,alarm in policies(items,cal[arm],cw,info,thresholds):
            for (panel,label,metric),ids in subset.items():
                hits = alarm[:,ids]
                if metric=="singles":
                    hits = hits & attrs[ids-480]
                    if policy=="raw":
                        check(np.array_equal(hits[0],native[ids-480]), "raw three-answer parity")
                block = weights[:,ids]
                values = ratio((block*hits).sum(axis=1),block.sum(axis=1))
                meta = dict(panel=panel,subset=label,metric=metric,policy=policy,n=len(ids),
                            products=len(set(cats[ids])))
                counts.append(dict(**info,**meta,count=int(hits[0].sum()),value=values[0],
                                   raw_vis_invalid=int(invalid[ids].sum()),**gc.ad.interval(values)))
                stats[a,k,panel,label,metric,policy][m,route] = (values,hits[0],meta)
    return counts,thresholds,stats


def contrasts(stats):
    for (a,k,panel,subset,metric,policy),arms in stats.items():
        deltas = {}
        for route in rd.nt.ROUTES:
            left,x,meta = arms["base",route]
            right,y,_ = arms["tail_cosine",route]
            delta = right-left
            up,down = int((y>x).sum()),int((y<x).sum())
            check(np.isclose((up-down)/len(x),delta[0]),"paired transition count")
            deltas[route] = delta
            main = int(panel=="pooled" and policy=="cal10" and k==16 and route=="wide")
            yield dict(arch=a,k=k,step=384,**meta,effect=route,primary=main,before=left[0],after=right[0],
                       delta=delta[0],up=up,down=down,**gc.ad.interval(delta))
        # Difference in the wide-minus-DIV gap, before and after the schedule change.
        before,after = (arms[m,"wide"][0]-arms[m,"div"][0] for m in ("base","tail_cosine"))
        delta = after-before
        check(np.allclose(delta,deltas["wide"]-deltas["div"],equal_nan=True), "route interaction")
        yield dict(arch=a,k=k,step=384,**meta,effect="gap_change",primary=0,before=before[0],after=after[0],
                   delta=delta[0],up=None,down=None,**gc.ad.interval(delta))


def analyze(panels,dev,cal,draws=gc.DRAWS):
    counts,thresholds,stats = summarize(panels,dev,cal,draws)
    effects = list(contrasts(stats))
    primary = [r for r in effects if r["primary"]]
    check(len(primary)==8 and len(thresholds)==16, "primary or threshold coverage")
    return dict(counts=counts,thresholds=thresholds,effects=effects,primary=primary)


def check_native(path,counts):
    """All three development panels and all raw endpoints must match A11 exactly."""
    fields = ("arch","mode","step","k","route","panel","metric","subset")
    def key(r):
        return tuple(str(r[f]) for f in fields)
    expected = {key(r):r for r in counts if r["panel"]!="cal" and r["policy"]=="raw"}
    with path.open() as f:
        for row in csv.DictReader(f):
            result = expected.pop(key(row),None)
            if result is not None:
                check(all(float(row[k])==result[k] for k in ("count","n","value","products")),
                      "A11 raw count mismatch")
    check(not expected,"missing A11 raw count")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-configs",action="store_true")
    mode.add_argument("--out",type=Path)
    cli.add_argument("--a11",type=Path)
    cli.add_argument("--a11-sha256")
    args = cli.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and digest(EXP/"records/SCHEDULE-CAL.md")==PLAN,
          "CPU or A8c protocol")
    if args.write_configs:
        load_panels([])
        spec = configuration(registered_weights())
        if not CONFIG.exists():
            new(CONFIG,spec)
        check(read(CONFIG)==spec and digest(CONFIG)==CONFIG_SHA, "changed configuration")
        print(CONFIG,digest(CONFIG))
        return
    start,cpu = time.monotonic(),time.process_time()
    d = args.out
    check(d.parent==ROOT/"scores" and d.resolve()==d and not d.exists() and not d.is_symlink(),
          "new score directory")
    a11,endpoints = accepted(args.a11,args.a11_sha256)
    panels,dev,cal,meta = collect(a11,endpoints)
    tables = analyze(panels,dev,cal)
    check_native(args.a11.parent/"counts.csv",tables["counts"])
    source = {n:digest(Path(__file__).with_name(n+".py")) for n in
              (*a11["source"],"global_calibration","alarm_decision","fit_recall","schedule_cal")}
    meta.update(stage="A8c",preregistration=PLAN,configuration=CONFIG_SHA,a11=str(args.a11),
                a11_sha256=args.a11_sha256,a11_outputs=a11["outputs"],source=source,
                command=[sys.executable,"-B","-m","lt.schedule_cal",*sys.argv[1:]],numpy=np.__version__,
                python=sys.version,bootstrap=gc.DRAWS,seed=gc.SEED,products=24,cluster="category",
                calibration="cal normal #49 descending, strict >, refit per draw",
                counts="raw uses native answers. margin0 and cal10 replace visibility only",
                cpu=sorted(os.sched_getaffinity(0)),elapsed=time.monotonic()-start,
                cpu_seconds=time.process_time()-cpu)
    rd.vs.save(d,tables,meta)
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
