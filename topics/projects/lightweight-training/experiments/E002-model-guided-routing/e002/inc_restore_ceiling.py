"""S10. Arithmetic role of the zero crossing in a change of readout.

This is post-hoc accounting of a preidentified saturation hazard. Off-diagonal
cells move scalars within the same sample and model. They are not answers.
"""
import argparse
from collections import defaultdict
import csv
import json
from itertools import product
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_restore_stats as b
from .config import digest
from .inc_account import table
from .inc_fuse import read,require,sha
from .runlog import write_json


def split(observed,base):
    """Each input is (pair, T/P, closed/open). Index b fixes the base; c the displacement."""
    require(set(observed)=={"u","d"} and base in (0,1),"comparison")
    effect = {}
    def yes(x):
        return (x>0).astype(float)
    for a,c in product("ud",repeat=2):
        x = observed[a][:,:,base]
        y = observed[c]
        require(y.ndim==3 and y.shape[1:]==(2,2) and y[:,:,0].shape==x.shape
                and np.isfinite(y).all(),"margins")
        change = y[:,:,1]-y[:,:,0]
        effect[a+c] = yes(x)-yes(x-change) if base else yes(x+change)-yes(x)
        if a==c:
            require(np.array_equal(effect[a+c],yes(y[:,:,1])-yes(y[:,:,0])),"diagonal drift")
    uu,ud,du,dd = (effect[k] for k in ("uu","ud","du","dd"))
    effect["base"] = ((uu-du)+(ud-dd))/2
    effect["shift"] = ((uu-ud)+(du-dd))/2
    effect["gap"] = uu-dd
    effect["interaction"] = uu-ud-du+dd
    require(np.array_equal(effect["base"]+effect["shift"],effect["gap"]),"accounting")
    return {k:np.column_stack((x,x[:,0]-x[:,1])) for k,x in effect.items()}


def collapse(keys,data,s,m):
    observed = defaultdict(dict)
    for route in "ud":
        raw = np.array([[[data[a,s,m,route,i] for i in (g,"r"+g)] for g in "tp"] for a in keys])
        require((raw[...,:2]!=0).all() and np.array_equal(raw[...,:2]>0,raw[...,2:4]),"actual first answer")
        v,n = raw[...,0],raw[...,1]
        observed["D"][route] = v-n
        observed["V_m"][route] = v
        observed["N_m"][route] = n
    return observed


def analyze(pairs,windows,data,draws=b.DRAWS):
    products = sorted({p["product"] for p in pairs.values()})
    weights = b.bootstrap(len(products),draws,b.SEED)
    tabs = defaultdict(list)
    for method in ("original","swap"):
        keys = sorted(k for k in windows if bool(k[1])==(method=="swap"))
        columns = {}
        for m,s in product(b.MODELS,b.SUPPORTS):
            for metric,observed in collapse(keys,data,s,m).items():
                for j,baseline in enumerate(("closed","open")):
                    block = split(observed,j)
                    for k,values in block.items():
                        for l,t in enumerate(("rt-t","rp-p","E")):
                            columns[m,s,k,baseline+"_"+metric,t] = values[:,l]
        labels = list(columns)
        values = np.column_stack(list(columns.values()))
        for stratum,units in b.strata(keys,pairs,windows,method):
            if stratum=="all":
                b.estimates(tabs,keys,pairs,labels,values,products,weights,method,stratum,units)
    return tabs


def save(root,out):
    require(__debug__ and out==root/"summary/restore-ceiling" and not out.exists(),"fresh")
    proof = {}
    def checked(folder,name,stage):
        f = root/"summary"/folder
        meta = json.loads(read(f/"audit.json",proof))
        raw = read(f/name,proof)
        require(meta.get("stage")==stage and meta["n"]==351 and meta["manifest"]==b.X_MANIFEST and sha(raw)==meta["sha"][name],
                "parent summary")
        if folder=="restore-stats":
            require(meta["inputs"][str(root/"summary/restore/cases.csv")]==proof[str(root/"summary/restore/cases.csv")]
                    and meta["inputs"][str(root/"summary/restore/audit.json")]==proof[str(root/"summary/restore/audit.json")],
                    "different raw parents")
        return csv.DictReader(raw.decode().splitlines(),strict=True)
    pairs,windows,_,data = b.index(checked("restore","cases.csv","restore01"))
    require(b.inventory(pairs,windows)=={k:v for k,v in b.X_GRAPH.items() if k!="changed"},"S10 graph")
    tabs = analyze(pairs,windows,data)
    prior = {(z["method"],z["model"],z["support"],z["route"],z["metric"],z["term"]):z
             for z in checked("restore-stats","main.csv",None) if z["stratum"]=="all"}
    reference = {"uu":"u","dd":"d","gap":"u-d"}
    for z in tabs["main"]:
        z["source"] = z.pop("route")
        if z["source"] not in reference:
            continue
        field = {"D":"rank","V_m":"V_yes","N_m":"N_yes"}[z["metric"].split("_",1)[1]]
        parent = prior[z["method"],z["model"],z["support"],reference[z["source"]],field,z["term"]]
        require(all(z[k]==float(parent[k]) for k in ("value","lo","hi")),"direct estimates do not match S10")
    out.mkdir()
    table(out/"main.csv",tabs["main"])
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),module=digest(__file__),
        manifest=b.X_MANIFEST,stats=digest(b.__file__),inputs=proof,stage="restore-ceiling",
        draws=b.DRAWS,seed=b.SEED,sha={"main.csv":digest(out/"main.csv")},
        scope="S10 saturation accounting only. source=bc puts within-pair D, V_m or N_m shifts from c on "
              "the corresponding closed or open level from b. Binary outputs are crossings at 0, exact on "
              "uu/dd. Off-diagonals are arithmetic only. base and shift split uu-dd by averaging both "
              "replacement orders. Changes of baseline alter both allocations. Same S10 bootstrap."))
    print(out,len(tabs["main"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    save(**vars(p.parse_args()))
