"""C8. Difference in camera benefit after rearranging U-to-reference attention."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_decode_path_stats as d
from .config import digest
from .inc_account import table
from .inc_fuse import read, require, sha
from .runlog import write_json

MODES = ("a","i","s")
DONORS = "abcd"
BEFORE = "a-i","a-s","i-s"


def index(rows, reference):
    """Join the diagonal C2 endpoints. Do not count an inherited generation twice."""
    pairs,old = reference
    cases = {}
    for r in rows:
        key = i,m,g,a,k,b = tuple(r[h] for h in ("pair_id","model","region","arm","donor","mode"))
        require(i in pairs and k in tuple(DONORS) and b in MODES and (i,m,g,a,k+k) in old and key not in cases
                and None not in r and None not in r.values(),"key")
        require(all(str(pairs[i][h])==str(r[h]) for h in ("product","batch","camera","bin","code","anchor","same_p")),
                "pair")
        require(all(str(r[h]) in ("0","1") for h in d.FLAGS),"parser flags")
        u = float(r["v"]),float(r["n"]),*(int(r[h]) for h in d.FLAGS)
        for j in range(2):
            x,yes,invalid,tie,changed = u[j::2]
            require(np.isfinite(x) and yes+invalid<=1 and changed<=tie,"answer")
        require(b!="a" or u==old[i,m,g,a,k+k],"C2 reproduction")
        cases[key] = u
    require(len(cases)==len(pairs)*96>0,"camera crossing")
    return cases


def metrics(data,ids,m,g,a,k,b):
    x = np.array([data[i,m,g,a,k,b] for i in ids])
    v,n = x.T[:2]
    z = {h:x[:,j] for j,h in enumerate(d.FLAGS,2)}
    return dict(z,V_m=v,N_m=n,rank=(v>n).astype(float),rank_tie=(v==n).astype(float),
                yes_sep=z["V_yes"]-z["N_yes"],D=v-n,C=(v+n)/2)


def transitions(tabs,views,m):
    for (g,a,k,b),z in views.items():
        head = dict(model=m,region=g,arm=a,donor=k,mode=b,n=len(z["D"]))
        tabs["answers"].append(dict(head,**{t:int(z[t].sum()) for t in (*d.FLAGS,"rank","rank_tie")}))
        if b=="a":
            continue
        old = views[g,a,k,"a"]
        for side,y in (("V",1),("N",0),("rank",1)):
            def state(ob):
                if side=="rank":
                    return ob["rank"]+2*ob["rank_tie"]
                return ob[side+"_yes"]+2*ob[side+"_invalid"]
            before,after = state(old),state(z)
            hist = np.bincount((before*3+after).astype(int),minlength=9)
            tabs["changes"].append(dict(head,side=side,
                rescued=int(((before!=y)&(after==y)).sum()),lost=int(((before==y)&(after!=y)).sum()),
                **{f"n{j//3}{j%3}":int(count) for j,count in enumerate(hist)}))


def columns(tabs,pairs,data,ids):
    values = {}
    for m in d.MODELS:
        raw = {(g,a,k,b):metrics(data,ids,m,g,a,k,b)
               for g in d.REGIONS for a in d.ARMS for k in DONORS for b in MODES}
        transitions(tabs,raw,m)
        for s,(near,far) in d.SUPPORTS.items():
            for h in d.METRICS:
                def effect(k,b):
                    dt,dp = (raw[g,"r",k,b][h]-raw[g,"x",k,b][h] for g in d.REGIONS)
                    return np.column_stack((dt,dp,dt-dp))
                modes = {}
                for b in MODES:
                    left,right = effect(near,b),effect(far,b)
                    modes[b] = left-right
                    modes["same_"+b],modes["other_"+b] = left,right
                for c in BEFORE:
                    l,r = c.split("-")
                    modes[c] = modes[l]-modes[r]
                    for p in ("same_","other_"):
                        modes[p+c] = modes[p+l]-modes[p+r]
                for c,arr in modes.items():
                    for j,t in enumerate(d.TERMS):
                        values[m,s,c,t,h] = arr[:,j]
                        if m=="qwen" and h in d.CROSS:
                            values["ad-qwen",s,c,t,h] = values["ad",s,c,t,h]-arr[:,j]
            for j,i in enumerate(ids):
                f = {b.replace("-","_")+"_"+h:float(values[m,s,b,"E",h][j])
                     for b in (*MODES,*BEFORE[:2]) for h in ("D","rank","yes_sep","V_m","N_m")}
                tabs["examples"].append(dict(model=m,support=s,pair_id=i,**pairs[i],**f))
    return list(values),np.column_stack(list(values.values()))


def decisions(main):
    rows = {(z["model"],z["support"],z["contrast"],z["term"],z["metric"]):z
            for z in main if z["stratum"]=="all"}
    for m in d.MODELS:
        for b in BEFORE[:2]:
            def both(rule):
                return int(all(rule(s) for s in d.SUPPORTS))
            def cell(s,c=b,t="E",h="D",key="value"):
                return rows[m,s,c,t,h][key]
            original = both(lambda s:cell(s,"a")>0)
            size = both(lambda s:cell(s)>=.05)
            lower = both(lambda s:cell(s,key="lo")>0)
            direct = both(lambda s:cell(s,t="T")>0)
            smaller = both(lambda s:abs(cell(s,b[-1]))<abs(cell(s,"a")))
            v = both(lambda s:cell(s,"a",h="V_m")>0 and cell(s,h="V_m")>0 and
                     abs(cell(s,b[-1],h="V_m"))<cell(s,"a",h="V_m"))
            n = both(lambda s:cell(s,"a",h="N_m")<0 and cell(s,h="N_m")<0 and
                     abs(cell(s,b[-1],h="N_m"))<-cell(s,"a",h="N_m"))
            yield dict(model=m,contrast=b,positive_origin=original,at_least_05=size,lower_positive=lower,
                       T_positive=direct,smaller=smaller,V_shrinks=v,N_shrinks=n,
                       dose_effect=int(original and size and lower and direct and smaller),
                       both_sides=int(v and n),upper_below_05=both(lambda s:cell(s,key="hi")<.05))


def summarize(pairs,data,draws=d.DRAWS):
    ids = sorted(pairs)
    products = sorted({p["product"] for p in pairs.values()})
    groups = np.array([products.index(pairs[i]["product"]) for i in ids])
    weights = d.bootstrap(len(products),draws,d.SEED)
    subsets = {"all":np.ones(len(ids),bool)}
    for k,v,n in (("bin","tiny","tiny"),("code","QS","QS"),("same_p",1,"same_p"),("same_p",0,"changed_p"),
                  ("anchor","R1","anchor_R1"),("anchor","R2","anchor_R2")):
        mask = np.array([pairs[i][k]==v for i in ids])
        if mask.any():
            subsets[n] = mask
    tabs = defaultdict(list)
    labels,values = columns(tabs,pairs,data,ids)
    require(np.isfinite(values).all(),"contrast")
    for name,mask in dict(subsets,product_equal=subsets["all"]).items():
        d.estimates(tabs,labels,values,groups,products,weights,name,mask)
    tabs["decision"] = list(decisions(tabs["main"]))
    return tabs


def save(root,out):
    require(__debug__ and out==root/"summary/marginal-stats" and not out.exists(),"fresh C8")
    proof = {}
    def cases(src,stage):
        path = root/"summary"/src
        meta = json.loads(read(path/"audit.json",proof))
        raw = read(path/"cases.csv",proof)
        require(meta["manifest"]==d.X_MANIFEST and meta["stage"]==stage and meta["n"]==351 and
                meta["root"]==str(root) and meta["sha"]["cases.csv"]==sha(raw),"cases")
        return list(csv.DictReader(raw.decode().splitlines(),strict=True))
    pairs,ref = d.index(cases("decode-path","decodepath01"))
    data = index(cases("marginal","marginal01"),(pairs,ref))
    tabs = summarize(pairs,data)
    base = root/"summary/decode-path-stats"
    old = json.loads(read(base/"audit.json",proof))
    raw = read(base/"main.csv",proof)
    require(old["sha"]["main.csv"]==sha(raw) and old["draws"]==d.DRAWS and old["seed"]==d.SEED,"parent")
    def key(z):
        return tuple(z[k] for k in ("stratum","model","support","term","metric"))
    reference = {key(z):z for z in csv.DictReader(raw.decode().splitlines()) if z["contrast"]=="I"}
    for z in tabs["main"]:
        if z["contrast"]=="a":
            require(all(abs(float(reference[key(z)][f])-z[f])<1.e-11 for f in ("value","lo","hi")),
                    "C2 aggregate")
    require(all(digest(p)==h for p,h in proof.items()),"input drift")
    out.mkdir()
    for k,rows in tabs.items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),inputs=proof,
        manifest=d.X_MANIFEST,n=len(pairs),draws=d.DRAWS,seed=d.SEED,numpy=np.__version__,
        modules={k:digest(d.EXP/"e002"/(k+".py")) for k in
                 ("inc_marginal_stats","inc_decode_path_stats","inc_recipient_stats","inc_fuse_stats","inc_account")},
        sha={p.name:digest(p) for p in out.glob("*.csv")},decision=tabs["decision"],
        scope="X. C2 physical inputs. Each row uses C2 product draws. No unexposed product.",
        effects="same_,other_ use same and other camera. Without prefix take their difference. "
                "a=natural, i=independent margins, s=paired transfer. T and P are restored minus blocked, E=T-P. "
                "a-i and a-s measure loss. Only compare models for rank and Yes. "
                "changes compares natural to treated. nIJ as in C2, invalid/ties=2.",
        gates="AD primary E(D) loss at least .05 with lower positive and T loss positive on both supports. "
              "Require smaller magnitude, not a larger reversal. Specific selection additionally needs both "
              "operations and V and N effects shrinking toward zero. Both upper bounds below .05 on both "
              "supports for common calibration. Exploratory, not a new rank test."))
    print(out,{k:len(v) for k,v in tabs.items()},tabs["decision"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    save(**vars(parser.parse_args()))
