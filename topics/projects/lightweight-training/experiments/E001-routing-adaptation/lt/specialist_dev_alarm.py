"""A13e. Re-evaluate frozen A13 dev1/dev2 deployments at 20% normal false alarms."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

from . import specialist_routes as sr, tail_alarm as ta, tail_probe as tp
from .exposure_audit import expect
from .locks import ROOT, digest, disk
from .score_io import check

ROUTES = ROOT/"scores/a13-routes-20261228T122441Z-ae34a7cb-5e53-4fa1-b3c3-347af8a3e647"
SELECT = ROOT/"scores/a13-select-20261228T122218Z-gpu41-7ae9db04-46aa-448b-99ea-69a911221889"
INPUTS = {
    ROUTES/"summary.json": "d2fb76e41d175afa254f527e54320a5ce4101d21de3d7ec0e702bd0bc2a700f9",
    SELECT/"summary.json": "b9a5aee3528d00b41ef85dbff9385698cc130de8e58134013c70a6a59747130f",
    SELECT/"specialist_choices.json": "2d62ff9d38f96095e274f046e8fd20a523d0050803faef37d474c4cf2adfd9fd",
}
PLAN = "ef4ebb2b7e17d190057c62457905302b59a61cf3e6d09fbe0c336775469ae1d1"
DRAWS, SEED = 2000, 20261228
FOCUS = ("native_recall","native_normal_fpr","native_invisible_fpr","native_singles",
         "rank_recall","rank_invisible_fpr","rank_alarm_and_both_hit","both_hit","joint_strict")


def frozen(report, choice):
    """Bind the selection file to physical endpoints without reading any training-domain runs."""
    parents = {}
    for ref,src in zip(report["runs"],report["training"],strict=True):
        a,r,m,t = (ref[k] for k in ("arch","train","mode","step"))
        expect(ref, label=sr.label((a,r,m,t)), parent=src["run"], labels=["dev1","dev2"],
               k=16, included=list(sr.ROUTES), batches=[4])
        expect(ref["protocol"], init_sha256=src["sha256"], weights=src["weights"], seed=42)
        for route in (sr.ROUTES if m=="start" else [r]):
            parents[a,route,m,t] = src
    mapping,sources = sr.bind(parents,choice)
    check(len(sources)==len(report["runs"])==10 and
          all(mapping[a,r,"chosen"]==(a,r,m,192)
              for a,m in (("m512","base"),("t320","slow")) for r in sr.ROUTES), "frozen selection")
    return mapping,sources


def receipts():
    for path,h in INPUTS.items():
        check(path.resolve()==path and digest(path)==h,"parent receipt "+str(path))
    path = SELECT/"specialist_choices.json"
    choice,release = sr.read(path),sr.read(SELECT/"summary.json")
    expect(release, stage="select", seed=SEED, draws=DRAWS, training=choice["training"])
    check(release["outputs"][path.name]==INPUTS[path],"selection digest")
    report = tp.summary(ROUTES,("counts.csv","effects.csv","primary.csv","endpoints.csv"))
    expect(report, groups=384, bootstrap=DRAWS, seed=SEED, tokenizer=sr.vs.rs.TOKENIZER,
           training_receipt=choice["training"], source=tp.modules(report["source"]),
           configuration={"a13-dev-fixed":digest(sr.EXP/"configs/a13-dev-fixed.json")},
           choice=dict(path=str(path),sha256=INPUTS[path],receipt=INPUTS[SELECT/"summary.json"]))
    return report,*frozen(report,choice)


def collect(report,mapping,sources):
    files,trace,obs,ids = [],defaultdict(dict),{},{}
    panels = sr.nr.load_panels(ROOT/"manifests",("dev1","dev2"),1,files)
    rows = panels["dev1"]+panels["dev2"]
    check(len(rows)==len({r["group_id"] for r in rows})==384 and
          all(r["role"]=="design" and r["support_role"]=="bank" for r in rows) and
          all(Counter(r["visibility"] for r in group)==dict(normal=48,visible=96,invisible=48)
              for group in panels.values()) and files==report["files"][:2],"development coverage")
    tok = sr.fit_read.tokenizer()
    for key,ref in zip(sources,report["runs"],strict=True):
        a,r,m,t = key
        d = ROOT/"runs"/ref["run_id"]
        check(d.resolve()==d and d.parent==ROOT/"runs" and sr.label(key)==ref["label"],"run identity")
        c,res,proof = sr.vs.registered(d,ROOT,sr.EXP)
        expect(c, panels=["dev1","dev2"], manifests=sr.MANIFESTS, arch=a, k=16,
               label=ref["label"], init_sha256=sources[key]["sha256"], init=sources[key]["init"])
        expect(res, weights=sources[key]["weights"], processed=384, cache_hits=768, cache_writes=0)
        raw,run = sr.vs.ingest((d,c,proof,c["adapter"],list(sr.ROUTES)),ROOT,panels,files,tok,trace,None)
        check(dict(run,arch=a,train=r,mode=m,step=t,parent=sources[key]["run"])==ref,
              "deployment receipt "+d.name)
        ids[key] = d.name
        for route,pred in raw.items():
            obs[(*key,route)] = [sr.observe(row,pred) for row in rows]
        print(ref["label"],d.name,"verified",flush=True)
    layout = {k:sr.nr.trace_hash(trace[k]) for k in ("query","position","support")}
    expect(report, files=files, trace=layout)
    check(len(set(ids.values()))==10 and len(obs)==20,"missing or duplicate deployments")
    tables = sr.analyze(panels,obs,mapping)
    tables["endpoints"] = [
        dict(arch=a,train=r,policy=p,mode=k[2],step=k[3],k=16,label=sr.label(k),run=ids[k],
             parent=sources[k]["run"],weights=sources[k]["weights"],checkpoint_sha256=sources[k]["sha256"])
        for (a,r,p),k in mapping.items()]
    ta.replay(tables,report)
    print("Replayed all four A13 deployment tables",flush=True)
    return panels,obs


def contrasts(data,mapping):
    for (arch,policy,effect,ref),pair in sr.contrasts(data,mapping):
        if not ref:
            yield arch,policy,effect,pair
    for a in sr.NETS:
        for r in sr.ROUTES:
            yield a,"slow_minus_base","gain_"+r,tuple(data[(*mapping[a,r,p],r)] for p in ("base","slow"))


def effects(stats,mapping,y,header,draws):
    for subset,names in ta.METRICS.items():
        n = int((y==subset).sum())
        for name in names:
            data = {k:values[name] for k,values in stats.items()}
            for a,p,e,(before,after) in contrasts(data,mapping):
                diff = after-before
                lo,hi,valid = ta.recall.interval(diff[:draws+1])
                up = down = mass_up = mass_down = None
                if e not in ("diagonal_change","interaction"):
                    change = diff[draws+1:]
                    pos,neg = change.clip(min=0).sum(),(-change).clip(min=0).sum()
                    check(len(change)==n and np.isclose((pos-neg)/n,diff[0]),"item accounting")
                    if name.startswith("rank_"):
                        mass_up,mass_down = pos,neg
                    else:
                        check(np.isin(change,[-1,0,1]).all(),"nonbinary native change")
                        up,down = int(pos),int(neg)
                yield dict(header,arch=a,policy=p,effect=e,subset=subset,metric=name,n=n,
                           before=before[0],after=after[0],delta=diff[0],lo=lo,hi=hi,draws=valid,
                           up=up,down=down,mass_up=mass_up,mass_down=mass_down)


def analyze(panels,obs,mapping,draws=DRAWS):
    rows = panels["dev1"]+panels["dev2"]
    check(set(obs)=={(*k,r) for k in mapping.values() for r in sr.ROUTES}
          and all(len(seq)==len(rows) for seq in obs.values()),"unpaired deployments")
    idx,cut = np.arange(len(rows)),len(panels["dev1"])
    points,comparisons = [],[]
    for panel,ii in (("pooled",idx),("dev1",idx[:cut]),("dev2",idx[cut:])):
        y = np.array([rows[i]["visibility"] for i in ii])
        products = np.array([rows[i]["category"] for i in ii])
        w = ta.blocks(products,draws)
        header = dict(panel=panel,k=16,products=len(set(products)))
        sizes = {s:int((y==s).sum()) for s in ta.METRICS}
        stats = {}
        for key,seq in obs.items():
            a,r,m,t,route = key
            data,info = ta.outcomes(y,[seq[i] for i in ii],w)
            rates = ta.rates(y,w,data)
            # Each vector contains estimate, paired bootstrap draws, then original item scores.
            stats[key] = {name:np.r_[v,data[name][0]] for name,(v,_) in rates.items()}
            points.append(dict(header,arch=a,train=r,mode=m,step=t,route=route,**sizes,**info,
                               **{name:v[0] for name,(v,_) in rates.items()}))
        comparisons.extend(effects(stats,mapping,y,header,draws))
    pooled = [r for r in comparisons if r["panel"]=="pooled" and r["metric"] in FOCUS and
              (r["policy"] in ("start","chosen","slow_minus_base") or
               (r["policy"] in ("base","slow") and r["effect"] in ("gain_wide","gain_div","diagonal_change")))]
    return dict(points=points,pooled=pooled,effects=comparisons)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    d = cli.parse_args().out
    start,cpu = time.monotonic(),time.process_time()
    check(__debug__ and socket.gethostname()=="gpu41" and os.getenv("CUDA_VISIBLE_DEVICES")==""
          and os.sched_getaffinity(0)<={56,57,58},"CPU allocation")
    disk(32<<20)
    check(d.parent==ROOT/"scores" and d.resolve()==d and not d.exists() and not d.is_symlink(),
          "fresh score path")
    plan = (sr.EXP/"records/SPECIALIST-DEV-ALARM.md").read_bytes()
    marker = b"<!-- end protocol -->\n"
    check(marker in plan and sha256(plan.split(marker)[0]+marker).hexdigest()==PLAN and
          ta.TARGET==20 and (sr.fc.SEED,sr.fc.DRAWS)==(SEED,DRAWS),"analysis protocol")
    report,mapping,sources = receipts()
    modules = tp.modules((*report["source"],"fit_recall","tail_alarm","tail_probe","tail_deployment",
                          "exposure_audit","specialist_dev_alarm"))
    panels,obs = collect(report,mapping,sources)
    tables = analyze(panels,obs,mapping)
    check(len(tables["points"])==60 and all(r["draws"]==DRAWS and r["products"]==24
          for r in tables["effects"]),"product coverage")
    check(modules==tp.modules(modules) and all(digest(p)==h for p,h in INPUTS.items()),"input drift")
    sr.vs.save(d,tables,dict(stage="A13e",kind="score-only",protocol=PLAN,source=modules,
        inputs={str(p):h for p,h in INPUTS.items()},replayed=report["outputs"],files=report["files"],
        parents=[r["run_id"] for r in report["runs"]],seed=SEED,draws=DRAWS,target_pct=ta.TARGET,
        training_seed=42,host=socket.gethostname(),cpus=sorted(os.sched_getaffinity(0)),gpu_hours=0,
        command=sys.orig_argv,python=sys.version,numpy=np.__version__,elapsed=time.monotonic()-start,
        cpu_seconds=time.process_time()-cpu))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
