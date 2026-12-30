"""O7. Rejoin all physical inputs, re-average heads and pair cameras and models.

H is a conditional probability contrast. No V or attention downstream is
observed. Synthetic coordinates never redefine the physical target pools.
"""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_affinity as a
from .inc_fuse import read, require, cohort
from .inc_account import table
from .config import digest
from .inc_stats import weighted, bootstrap
from .runlog import write_json

MODELS = ("ad","qwen")
SUPPORTS = ("R1","R2")
ROLES = ("normal","visible")
SEED, DRAWS = 42,4000


def check_agreement(line, reader):
    main = np.array(line[12:15],dtype=np.float64)
    require(len(line)==len(a.FIELDS) and 1<=int(line[-1])<=12,"case geometry")
    vals = []
    for h in range(a.HEADS):
        z = next(reader)
        require(len(z)==len(line)+1 and z[:12]==line[:12] and z[-2]==line[-1] and int(z[-1])==h,
                "mismatched attention head")
        vals.append(z[12:15])
    heads = np.asarray(vals,dtype=np.float64)
    require(np.isfinite(heads).all() and (heads[:,1:]>=0).all() and (heads[:,1:]<=1+2e-6).all() and
            np.max(np.abs(heads[:,0]-heads[:,1]+heads[:,2]))<2e-6 and
            np.max(np.abs(heads.mean(0)-main))<2e-6, "probability or 28-head reduction error")
    if int(line[-1])==1:
        require(abs(main[0])<2e-6, "one distinct target must yield H=0")
    return main,heads[:,0]


def load(root,proof):
    folder = root/"summary/affinity"
    audit = json.loads(read(folder/"audit.json",proof))
    parent = a.inc_resume.history(root)
    require(audit["root"]==str(root) and audit["parent"]==str(parent) and audit["module"]==digest(a.__file__)
            and audit["schema"]=="e002/O7-v1" and audit["manifest"]==a.design.X_MANIFEST and
            audit["cases"]==34560 and audit["heads"]==967680 and audit["n"]==360,"affinity source")
    for f,h in audit["inputs"].items():
        require(digest(f)==h, "input drift")
    pairs,_,_ = cohort(root/"dataset/data",proof)
    entries,jobs = a.inputs(root,parent,proof)
    bank = {(meta[-1],s,mode):rid for meta,s,ids in jobs for mode,rid in zip(a.MODES,ids,strict=True)}
    require(len(bank)==2880,"support lookup")
    for leaf in ("cases.csv","heads.csv"):
        path = folder/leaf
        proof[str(path)] = digest(path)
        require(proof[str(path)]==audit["sha"][leaf],"O7 table drift")
    observations,regions = {},{}
    by_head = defaultdict(list)
    with (folder/"cases.csv").open() as f,(folder/"heads.csv").open() as g:
        cases,heads = csv.reader(f),csv.reader(g)
        require(next(cases)==list(a.FIELDS) and next(heads)==[*a.FIELDS,"head"], "columns")
        for line in cases:
            i,prod,cam,batch,role,view,m,s,mode,rid,gap,phase = line[:12]
            key = m,s,int(gap),phase,role,mode,i
            p = pairs[i]
            require(key not in observations and role in ROLES and p[role]["view_id"]==view and
                    (prod,cam,batch)==(p["product"],p["camera"],p["batch"]) and rid==bank[view,s,mode] and
                    int(gap) in a.GAPS and phase in a.PHASES and m in MODELS,"duplicate or wrong pairing")
            main,angles = check_agreement(line,heads)
            n = len({(k//144)*4+(k%24)//6 for k in entries[m,s,view]["query_cells"]})
            require(n==int(line[-1])==regions.setdefault((s,role,i),n),"pool membership")
            observations[key] = main
            by_head[key[:-1]].append(angles)
        require(next(heads,None) is None and len(observations)==34560 and len(regions)==1440,"panel size")
    return pairs,observations,regions,by_head


def contrasts(data,s,ids):
    raw = {}
    for m,gap,phase,r,mode in product(MODELS,a.GAPS,a.PHASES,ROLES,a.MODES):
        raw[m,gap,phase,r,mode] = np.stack([data[m,s,gap,phase,r,mode,i] for i in ids])
    # Paired differences, with identical ordering for each physical factor.
    def cross(j,left,right,key):
        for k,v in list(raw.items()):
            if k[j]==left:
                kk = lambda z:k[:j]+(z,)+k[j+1:]
                require(kk(key) not in raw, "repeat effect")
                raw[kk(key)] = v-raw[kk(right)]
    cross(4,"same","shift","A")
    cross(3,"normal","visible","N-V")
    cross(2,"live","roll","live-roll")
    cross(2,"live","center","live-center")
    cross(1,102,26,"102-26")
    cross(0,"ad","qwen","ad-qwen")
    return raw


def decisions(rows):
    key = {(z["model"],z["support"],z["gap"],z["phase"],z["role"]):float(z["lo"])
           for z in rows if z["metric"]=="H" and z["term"]=="A"}
    for m in MODELS:
        def passed(role,phase):
            return int(all(key[m,s,k,phase,role]>0 for s,k in product(SUPPORTS,a.GAPS)))
        checks = {}
        for label,r in (("normal","normal"),("specific","N-V")):
            for phase in ("live","center","live-roll"):
                checks[label+"_"+phase] = passed(r,phase)
        shared = checks["normal_live"]*checks["normal_center"]
        yield dict(model=m,**checks,content=shared,normal_specific=shared*checks["specific_live"]*
                   checks["specific_center"],phase_only=int(not shared and checks["normal_live"]
                                                          and checks["normal_live-roll"]))


def summarize(pairs,data,regions,by_head,draws=DRAWS):
    ids = sorted(pairs)
    prod,g = np.unique([pairs[i]["product"] for i in ids],return_inverse=True)
    weights = bootstrap(len(prod),draws,SEED)
    tabs = defaultdict(list)
    for s in SUPPORTS:
        for r in ROLES:
            sizes = Counter(regions[s,r,i] for i in ids)
            for n,c in sorted(sizes.items()):
                tabs["regions"].append(dict(support=s,role=r,n_pools=n,views=c))
        for (m,gap,phase,r,mode),v in contrasts(data,s,ids).items():
            d = dict(model=m,support=s,gap=gap,phase=phase,role=r,term=mode)
            for j,name in enumerate(("H","matched","baseline")):
                arr = weighted(v[:,j],g,weights)
                lo,hi = np.quantile(arr[1:],[.025,.975])
                tabs["main"].append(dict(d,metric=name,n=len(ids),value=arr[0],lo=lo,hi=hi,
                                         positive=int((v[:,j]>0).sum()),negative=int((v[:,j]<0).sum())))
            if mode=="A" and phase in ("live","center","live-roll") and gap in a.GAPS:
                for j,p in enumerate(prod):
                    mean = v[g==j].mean(0)
                    tabs["products"].append(dict(d,product=p,n=int((g==j).sum()),H=mean[0],
                                                 matched=mean[1],baseline=mean[2]))
                for kind,index in (("max",v[:,0].argmax()),("min",v[:,0].argmin())):
                    i = ids[index]
                    tabs["examples"].append(dict(d,extreme=kind,pair_id=i,product=pairs[i]["product"],
                        camera=pairs[i]["camera"],n_normal=regions[s,"normal",i],n_visible=regions[s,"visible",i],
                        H=v[index,0],matched=v[index,1],baseline=v[index,2]))
    tabs["decision"] = list(decisions(tabs["main"]))
    for (m,s,gap,phase,r,mode),arr in sorted(by_head.items()):
        require(len(arr)==len(ids),"per-head coverage")
        for h,value in enumerate(np.mean(arr,axis=0)):
            tabs["heads"].append(dict(model=m,support=s,gap=gap,phase=phase,role=r,term=mode,head=h,H=value))
    return tabs


def run(root,out):
    require(__debug__ and out==root/"summary/affinity-stats" and not out.exists() and out.resolve()==out,
            "fresh O7 results")
    proof = {}
    pairs,data,regions,heads = load(root,proof)
    tabs = summarize(pairs,data,regions,heads)
    require(all(digest(k)==v for k,v in proof.items()), "O7 inputs changed during audit")
    out.mkdir()
    for k,rows in tabs.items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(root=str(root),stage="affinity",module=digest(__file__),inputs=proof,
        command=shlex.join(sys.orig_argv),manifest=a.design.X_MANIFEST,n=len(pairs),draws=DRAWS,seed=SEED,
        source=digest(a.__file__),statistics=digest(Path(__file__).with_name("inc_stats.py")),
        sha={name+".csv":digest(out/(name+".csv")) for name in tabs},decision=tabs["decision"],
        scope="CPU FP32 diagnostic of conditional first-layer query to reference logits only. "
              "Roles use separate query-specific fixed selections. N-V includes selection differences. "
              "A=same minus shifted camera of the same normal object. Other contrasts are left minus right. "
              "Each draw resamples 18 whole products, with physical alignments shared across arms and models. "
              "Two-sided percentile intervals, no multiplicity adjustment. Unit is conditional probability. "
              "Selected examples are both H extrema. Per-head estimates are descriptive only."))
    print(out,{k:len(v) for k,v in tabs.items()},tabs["decision"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
