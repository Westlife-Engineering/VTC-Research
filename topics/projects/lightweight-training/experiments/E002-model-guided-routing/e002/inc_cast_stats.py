"""C6. Within-receiver V versus N donor switches on real and rotated axes."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_sender_stats as sender
from .config import digest
from .runlog import write_json
from .inc_account import table
from .inc_fuse import require,read,sha
from .inc_recipient_stats import MODELS,SUPPORTS,REGIONS,TERMS,DRAWS,SEED,bootstrap,X_MANIFEST


def index(rows):
    pairs,data,views = {},{},{}
    for z in rows:
        key = i,m,s,r,g,a = tuple(z[k] for k in ("pair_id","model","support","receiver","region","arm"))
        require(i and key not in data and m in MODELS and s in SUPPORTS and r in tuple("VNO") and
                g in REGIONS and a in tuple("VNvn") and str(z["yes"]) in ("0","1") and
                str(z["invalid"]) in ("0","1") and int(z["yes"])+int(z["invalid"])<=1,"invalid crossing")
        meta = {k:z[k] for k in ("peer","product","camera","batch","bin","code","n_u")}
        require(i!=z["peer"] and pairs.setdefault(i,meta)==meta and
                views.setdefault((i,r),z["view_id"])==z["view_id"],"receiver drift")
        data[key] = float(z["m"]),float(z["yes"]),float(z["invalid"])
    require(len(data)==96*len(pairs) and len(views)==3*len(pairs) and pairs and
            len({p["peer"] for p in pairs.values()})==len(pairs),"coverage")
    for i,p in pairs.items():
        j = p["peer"]
        require(len({views[i,r] for r in "VNO"})==3 and
            (j not in pairs or (views[i,"O"]==views[j,"N"] and p["product"]==pairs[j]["product"]
                                and p["camera"]==pairs[j]["camera"])),"cyclic allocation")
    return pairs,data


def change(v,n):
    f = v[...,0]-n[...,0]
    return dict(F=f,W=(1+np.sign(f))/2,tie=(f==0).astype(float),yes=v[...,1]-n[...,1],
                V_yes=v[...,1],N_yes=n[...,1],V_invalid=v[...,2],N_invalid=n[...,2])


def diff(left,right):
    return {k:v-right[k] for k,v in left.items()}


def collect(tabs,ids,pairs,data):
    terms = {}
    for m in MODELS:
        for s in SUPPORTS:
            signals = {}
            for r in "VNO":
                arm = {a:np.array([[data[i,m,s,r,g,a] for g in REGIONS] for i in ids]) for a in "VNvn"}
                signals[r] = {}
                for kind,k,h in (("real","V","N"),("blind","v","n")):
                    z = signals[r][kind] = change(arm[k],arm[h])
                    for j,t in enumerate(("T","P")):
                        b,a = arm[h][:,j,1],arm[k][:,j,1]
                        f = z["F"][:,j]
                        tabs["changes"].append(dict(model=m,support=s,receiver=r,term=t,kind=kind,n=len(ids),
                            before=int(b.sum()),after=int(a.sum()),added=int((a>b).sum()),lost=int((a<b).sum()),
                            up=int((f>0).sum()),down=int((f<0).sum()),tie=int((f==0).sum())))
                signals[r]["real-blind"] = diff(signals[r]["real"],signals[r]["blind"])
                for j,i in enumerate(ids):
                    tabs["examples"].append(dict(pair_id=i,**pairs[i],model=m,support=s,receiver=r,
                        **{k+"_"+a:float(z["F"][j,g]) for k,z in signals[r].items() for g,a in enumerate(("T","P"))},
                        **{k+"_E":float(z["F"][j,0]-z["F"][j,1]) for k,z in signals[r].items()}))
            for x,y in (("V","N"),("N","O"),("V","O")):
                signals[x+"-"+y] = {k:diff(z,signals[y][k]) for k,z in signals[x].items()}
            for r,arms in signals.items():
                for k,params in arms.items():
                    for f,z in params.items():
                        if f not in ("W","F","yes","tie") and ("-" in r or "-" in k):
                            continue
                        for t,values in zip(TERMS,(z[:,0],z[:,1],z[:,0]-z[:,1]),strict=True):
                            terms[m,s,k,r,t,f] = values
    terms.update({("ad-qwen",s,k,r,t,f):z-terms["qwen",s,k,r,t,f] for (m,s,k,r,t,f),z in terms.items()
                  if m=="ad" and f in ("W","yes")})
    return list(terms),np.column_stack(list(terms.values()))


def decisions(main):
    values = {(z["model"],z["support"],z["contrast"],z["kind"],z["term"],z["metric"]):z
              for z in main if z["stratum"]=="all"}
    for m in MODELS:
        for s in SUPPORTS:
            def get(k,t,f,h="lo",r="O"):
                return values[m,s,r,k,t,f][h]
            check = dict(T_W=get("real","T","W")>.5,E_W_size=get("real","E","W","value")>=.05,
                         E_W=get("real","E","W")>0,F=all(get("real",t,"F")>0 for t in "TE"),
                         above_blind=all(get("real-blind",t,f)>0 for t in "TE" for f in ("F","W")))
            both = all(get("real",t,"F",r=r)>0 for t in "TE" for r in "VN")
            yield dict(model=m,support=s,**check,passed=all(check.values()),bidirectional=both)


def summarize(pairs,data,draws=DRAWS):
    ids = sorted(pairs)
    products = sorted({z["product"] for z in pairs.values()})
    groups = np.array([products.index(pairs[i]["product"]) for i in ids])
    weights = bootstrap(len(products),draws,SEED)
    tabs = defaultdict(list)
    labels,values = collect(tabs,ids,pairs,data)
    require(np.isfinite(values).all(),"invalid scores")
    all_rows = np.ones(len(ids),bool)
    for name,mask in dict(all=all_rows,product_equal=all_rows,tiny=np.array([pairs[i]["bin"]=="tiny" for i in ids]),
                          QS=np.array([pairs[i]["code"]=="QS" for i in ids])).items():
        if mask.any():
            sender.estimates(tabs,labels,values,groups,products,weights,name,mask)
    tabs["decision"] = list(decisions(tabs["main"]))
    return tabs


def run(root,out):
    require(__debug__ and out==root/"summary/cast-stats" and not out.exists(),"new C6 statistics only")
    folder = root/"summary/cast"
    proof = {}
    audit = json.loads(read(folder/"audit.json",proof))
    raw = read(folder/"cases.csv",proof)
    require(sha(raw)==audit["sha"]["cases.csv"] and audit["manifest"]==X_MANIFEST and audit["n"]==351 and
            audit["verified"]==5616 and audit["replayed"]==128 and audit["stage"]=="cast01b","C6 audit")
    pairs,data = index(csv.DictReader(raw.decode().splitlines(),strict=True))
    require(len(pairs)==351 and len({z["product"] for z in pairs.values()})==18,"C6 coverage")
    tabs = summarize(pairs,data)
    out.mkdir()
    for name,rows in tabs.items():
        table(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),n=351,inputs=proof,
        manifest=X_MANIFEST,draws=DRAWS,seed=SEED,numpy=np.__version__,module=digest(__file__),
        estimator=digest(sender.__file__),sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="contrast is receiver or difference between receivers. F=m(V donor)-m(N donor), W gives half ties. "
              "real-blind subtracts the effects of donors shifted by half their channels; E=T-P. "
              "Changes count Yes from N to V donor, up/down on margins. Peer cycles stay inside products. "
              "Both supports required. Non-orthogonal receiver geometry is allowed to change."))
    print(out,{k:len(v) for k,v in tabs.items()},tabs["decision"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
