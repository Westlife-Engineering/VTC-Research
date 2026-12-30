"""C9. Identify which of two unseen regions supplied evidence, within a single image."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_decode_path_stats as d, inc_influence_check as v6, inc_isolate_input as masks
from .config import digest
from .inc_account import table
from .inc_fuse import require, read, sha
from .runlog import write_json

BASIC = ("g16","h16","g24")
METRICS = ("V","N","H","V_strict","N_strict","V_tie","N_tie","both","reverse")
READERS = ("x","r","L","yes")
LEVELS = ("all","tiny","QS","same_p","changed_p","miss","hit")


def inputs(root,proof):
    def load(path):
        return json.loads(read(path,proof))
    p = root/"summary"
    geom = masks.index(root)
    for k in ("audit.json","inputs.jsonl"):
        read(p/"isolate-input"/k,proof)
    meta = load(p/"decode-path/audit.json")
    raw = read(p/"decode-path/cases.csv",proof)
    require(meta["manifest"]==d.X_MANIFEST and meta["stage"]=="decodepath01" and meta["root"]==str(root)
            and meta["sha"]["cases.csv"]==sha(raw) and meta["recovery"]["replicas"]==2,"C2")
    pairs,data = d.index(csv.DictReader(raw.decode().splitlines()))
    require(sorted(pairs)==masks.eligible_ids(root) and len(pairs)==351,"cohort")
    for i,z in pairs.items():
        t = geom[i,z["anchor"]]
        require(t["eligible"] and t["n_windows"]==z["n_t"] and len(t["readable"])==z["n_u"] and
                (geom[i,"R1"]["placebo"]==geom[i,"R2"]["placebo"])==bool(z["same_p"]),"common partition")
    v = load(p/"influence/audit.json")
    require(v["stage"]=="influence01" and v["root"]==str(root) and v["manifest"]==d.X_MANIFEST and v["n"]==360,
            "V6 input")
    def checked(path):
        buf = read(path,proof)
        require(sha(buf)==v["inputs"][str(path)],"V6 raw")
        return buf
    spec = json.loads(checked(root/"config/influence01.queue.json"))
    signals = {}
    for job in spec["jobs"]:
        folder = Path(job["run"])
        s = job["cmd"][-1]
        require(folder.parent==root/"work/influence01" and s in d.SUPPORTS,"source")
        for z in map(json.loads,checked(folder/"provenance/items.jsonl").splitlines()):
            i,role = z["pair_id"],z["role"]
            require(z["support"]==s and role in ("visible","normal") and z["status"]=="passed" and
                    z["parts"]["match"]["ref"]==geom[i,s]["support_id"] and (i,s,role) not in signals,"signal")
            signals[i,s,role] = v6.local(z["parts"]["match"]["basic"])
    require(len(signals)==1440,"source coverage")
    raw = read(p/"influence/scores.csv",proof)
    require(sha(raw)==v["sha"]["scores.csv"],"V6 table")
    seen = set()
    for z in csv.DictReader(raw.decode().splitlines()):
        i,s,k = z["pair_id"],z["support"],z["signal"]
        if i in pairs and k in BASIC and z["donor"]=="match":
            require((i,s,k) not in seen and z["eligible"]=="1","V6 records")
            seen.add((i,s,k))
            for side,role in (("v","visible"),("n","normal")):
                win = signals[i,s,role][k]
                for a,f in (("T","truth"),("P","placebo")):
                    require(float(win[geom[i,s][f]].mean())==float(z[a+side]),"local operator drift")
    require(len(seen)==351*6,"V6 matches")
    # Use C2's chosen P even in cells where V6 would choose a different P.
    native = {}
    for i,z in pairs.items():
        t = geom[i,z["anchor"]]
        for s in d.SUPPORTS:
            for k in BASIC:
                for suffix,op in (("",np.mean),("_max",np.max)):
                    windows = [signals[i,s,side][k] for side in ("visible","normal")]
                    native[i,s,k+suffix] = [op(w[t["truth"]])-op(w[t["placebo"]]) for w in windows]
    return pairs,data,native


def score(diff):
    require(diff.ndim==2 and diff.shape[1]==2 and np.isfinite(diff).all(),"two roles")
    strict = (diff>0).astype(float)
    ties = (diff==0).astype(float)
    v,n = (strict+.5*ties).T
    return np.column_stack((v,n,v-n,strict,ties,(v==1)&(n==0),(v==0)&(n==1)))


def image_diffs(z):
    """Positive iff the image is more suspicious when T alone can communicate with U."""
    def gap(a,col):
        return np.array([z["p",a][j]-z["t",a][j] for j in (col,col+1)],float)
    x,r = gap("x",0),gap("r",0)
    return dict(x=x,r=r,L=x-r,yes=gap("x",2))


def columns(ids,pairs,data,native,tabs):
    cols = {}
    for m in d.MODELS:
        raw = {}
        for f in d.FLOWS:
            entries = [image_diffs({(g,a):data[i,m,g,a,f] for g in d.REGIONS for a in d.ARMS}) for i in ids]
            for b in READERS:
                diff = np.stack([z[b] for z in entries])
                raw[b,f] = diff
                cols[m,"flow",b,f] = score(diff)
        for s,(c,w) in d.SUPPORTS.items():
            diag = c+c
            for b in READERS:
                L = {f:cols[m,"flow",b,f] for f in d.FLOWS}
                both = d.paths(L,c,w)
                both.update(same=L[diag],other=L[w+w],number=L["ee"]-L["ff"])
                both["I-number"] = both["I"]-both["number"]
                for k,y in both.items():
                    cols[m,s,b,k] = y
            cols[m,s,"x","over_r"] = cols[m,s,"x","same"]-cols[m,s,"r","same"]
            for k in BASIC:
                for suffix in ("","_max"):
                    h = k+suffix
                    z = np.stack([native[i,s,h] for i in ids])
                    cols["native",s,h,"same"] = score(z)
                    cols[m,s,"x","over_"+h] = cols[m,s,"x","same"]-score(z)
            x = cols[m,s,"x","same"]
            alt = cols["native",s,"g16","same"]
            for j,i in enumerate(ids):
                row = dict(pair_id=i,**pairs[i],model=m,support=s)
                for h,(v,n) in [(b,raw[b,diag][j]) for b in READERS]+[("g16",native[i,s,"g16"])]:
                    row[h+"_V"],row[h+"_N"] = v,n
                row.update(V=x[j,0],N=x[j,1],H=x[j,2],base_V=alt[j,0],base_N=alt[j,1])
                tabs["examples"].append(row)
        # Same T and P on both supports, so the intersection refers to the same question.
        x,y = (cols[m,s,"x","same"] for s in d.SUPPORTS)
        for side,label in enumerate(("V","N")):
            states = (2*x[:,side]+6*y[:,side]).astype(int)
            counts = np.bincount(states,minlength=9)
            tabs["repeat"].append(dict(model=m,side=label,n=len(ids),
                **{f"n{j%3}{j//3}":int(t) for j,t in enumerate(counts)}))
    for (m,s,b,k),val in list(cols.items()):
        if m=="ad":
            cols["ad-qwen",s,b,k] = val-cols["qwen",s,b,k]
    return cols


def report(tabs,cols,products,groups,weights,subsets):
    for s in ("flow",*d.SUPPORTS):
        selections = {"all":subsets["all"]} if s=="flow" else dict(subsets)
        if s!="flow":
            selections["miss"] = cols["native",s,"g16","same"][:,0]<1
            selections["hit"] = ~selections["miss"]
            for m in d.MODELS:
                for j,side in enumerate(("V","N")):
                    x = cols["native",s,"g16","same"][:,j]
                    y = cols[m,s,"x","same"][:,j]
                    counts = np.bincount((6*x+2*y).astype(int),minlength=9)
                    tabs["switch"].append(dict(support=s,model=m,side=side,n=len(x),
                        **{f"n{k//3}{k%3}":int(t) for k,t in enumerate(counts)}))
        labels = [(m,r,b,k,f) for m,r,b,k in cols if r==s for f in METRICS]
        matrix = np.hstack([v for key,v in cols.items() if key[1]==s])
        for name,keep in selections.items():
            size = np.bincount(groups[keep],minlength=len(products))
            den = weights@size
            live = den>0
            require(live[0] and live.sum()>1,"empty stratum")
            for start in range(0,len(labels),100):
                names = labels[start:start+100]
                u = np.zeros((len(size),len(names)))
                np.add.at(u,groups[keep],matrix[keep,start:start+len(names)])
                sample = (weights[live]@u)/den[live,None]
                lo,hi = np.quantile(sample[1:],[.025,.975],axis=0)
                for j,(m,r,b,k,f) in enumerate(names):
                    field = dict(model=m,support=s,reader=b,contrast=k,metric=f,stratum=name)
                    tabs["main"].append(dict(field,n=int(size.sum()),products=int((size>0).sum()),
                        draws=len(sample)-1,value=float(sample[0,j]),lo=float(lo[j]),hi=float(hi[j])))
                    if name=="all" and s in d.SUPPORTS and k in ("same","over_r","I","Q","B") and f in ("H","V","N"):
                        for p,product in enumerate(products):
                            if size[p]:
                                tabs["product"].append(dict(field,product=product,n=int(size[p]),value=u[p,j]/size[p]))


def decide(rows):
    src = {(z["model"],z["support"],z["reader"],z["contrast"],z["metric"],z["stratum"]):z for z in rows}
    for m in d.MODELS:
        def both(k="same",metric="H",level="all",cut=0.,field="lo",model=m):
            return int(min(src[model,s,"x",k,metric,level][field] for s in d.SUPPORTS)>cut)
        v = both(metric="V",cut=.5)
        h = both()
        control = both("over_r")
        found = int(v and h and control)
        camera = int(both("I") and both("I-number"))
        def path(k):
            return int(camera and both(k) and both(k+"_c",field="value") and both(k+"_w",field="value"))
        miss = int(both(level="miss") and both(metric="V",level="miss",cut=.5))
        yield dict(model=m,V_half=v,H_positive=h,over_r=control,source=found,
                   ad_over_qwen=int(found and both(model="ad-qwen")) if m=="ad" else "",
                   camera=camera,Q=path("Q"),B=path("B"),miss=miss,investigate=int(miss and found))


def summarize(pairs,data,native,draws=d.DRAWS):
    ids = sorted(pairs)
    products = sorted({p["product"] for p in pairs.values()})
    groups = np.array([products.index(pairs[i]["product"]) for i in ids])
    weights = d.bootstrap(len(products),draws,d.SEED)
    tabs = defaultdict(list)
    cols = columns(ids,pairs,data,native,tabs)
    report(tabs,cols,products,groups,weights,dict(all=np.ones(len(ids),bool),
        tiny=np.array([pairs[i]["bin"]=="tiny" for i in ids]),
        QS=np.array([pairs[i]["code"]=="QS" for i in ids]),
        same_p=np.array([pairs[i]["same_p"]==1 for i in ids]),
        changed_p=np.array([pairs[i]["same_p"]==0 for i in ids])))
    tabs["decision"] = list(decide(tabs["main"]))
    return tabs


def save(root,out):
    require(__debug__ and out==root/"summary/hidden-window" and not out.exists(),"new C9 path")
    proof = {}
    tabs = summarize(*inputs(root,proof))
    require(all(digest(f)==h for f,h in proof.items()),"unstable source")
    out.mkdir()
    for k,rows in tabs.items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),inputs=proof,
        manifest=d.X_MANIFEST,n=351,draws=d.DRAWS,seed=d.SEED,numpy=np.__version__,
        modules={k:digest(d.EXP/"e002"/(k+".py")) for k in
                ("inc_hidden_window","inc_decode_path_stats","inc_influence_check","inc_isolate_input","inc_fuse_stats")},
        sha={p.name:digest(p) for p in out.glob("*.csv")},decision=tabs["decision"],
        scope="C9. Same fixed C2 partition on each pair. Both options use labels. Diagnostic only.",
        effects="x=m(block P)-m(block T), r=matched open P minus open T, L=x-r, yes=Yes(block P)-Yes(block T). "
                "Score positive as 1, tie as half. H=score(V)-score(N). both V>0,N<0. reverse V<0,N>0. "
                "V6 controls aggregate four highest cells per window and average (or max) over T or P. "
                "miss conditions on g16 V non-win for the given support, not N. "
                "flow and mixed path definitions as C2. nIJ=loss/tie/win coded 0/1/2. "
                "repeat R1 to R2. switch g16 to x. Raw example fields with suffix V or N are signed differences.",
        gates="Both supports. Source if V lower >.5 and H, H over r lower >0. AD H superiority also needs "
              "paired lower >0. Camera if I and I-number H lower >0, Q or B needs camera and own lower >0 "
              "and both fixed sides positive. Investigate if also miss V lower >.5 and H lower >0."))
    print(out,{k:len(v) for k,v in tabs.items()},tabs["decision"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    save(**vars(parser.parse_args()))
