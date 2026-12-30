"""O6 paired gap effects. Use O5's full-image estimators and physical joins."""
import argparse
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_history_stats as st
from .config import EXP,digest
from .inc_fuse import require,read,sha
from .inc_account import table
from .runlog import write_json

ARMS = ("a","i","m","t")
EXTRA = (("m","t"),("i","t"),("i","m"))


def decisions(main):
    """a is long in AD, t is long in Qwen. Preserve both signed estimands."""
    d = {(r["model"],r["support"],r["contrast"],r["term"],r["metric"]):r for r in main}
    require(len(d)==len(main),"duplicate O6 estimand")
    for m in st.MODELS:
        sign = 1 if m=="ad" else -1
        for s in st.SUPPORTS:
            def aligned(c,metric="D",term="same",bound=False):
                field = ("lo" if sign==1 else "hi") if bound else "value"
                return sign*d[m,s,c,term,metric][field]

            def contribution(c):
                return int(aligned(c,term="A",bound=True)>0 and aligned(c)>0)
            positive = int(d[m,s,"a","A","D"]["lo"]>0)
            both = contribution("a-t")
            healthy = int(aligned("a-t","mN")<0)
            keep = int(both and healthy and (m=="qwen" or positive))
            inner = int(keep and contribution("a-i") and contribution("m-t"))
            mass = int(keep and contribution("a-m") and contribution("i-t"))
            def val(k, bound=False):
                return aligned("a-t",k,bound=bound)
            route = int(m=="qwen" and val("within_auc",True)>0 and val("batch_hit10")>=.03-1.e-12
                        and val("batch_fp10")<=.01+1.e-12 and val("V_yes")>=-1.e-12
                        and val("N_yes")<=.01+1.e-12)
            yield dict(model=m,support=s,A_a=positive,long_joint=both,long_reduces_same_mN=healthy,
                       long_read=keep,conditional=inner,mass=mass,shortlist=route)


def first_layer(root,proof,pairs):
    """One baseline per input. First-layer row and column marginals give exact uniform nulls."""
    z = root/"summary/spacing"
    info = json.loads(read(z/"audit.json",proof))
    raw = read(z/"first.csv",proof)
    require(sha(raw)==info["sha"]["first.csv"],"first-layer evidence")
    ids = sorted(pairs)
    products,g = np.unique([pairs[i]["product"] for i in ids],return_inverse=True)
    w = st.bootstrap(len(products),st.DRAWS,st.SEED)
    # Only i is needed. t's first-layer conditional is identical by acceptance.
    records = {}
    for row in csv.DictReader(raw.decode().splitlines()):
        if row["arm"]!="i":
            continue
        k = tuple(row[t] for t in ("model","support","role","camera_mode","pair_id"))
        require(k not in records and row["view_id"]==pairs[k[-1]][k[2]]["view_id"], "duplicate first layer")
        records[k] = row
    require(len(records)==5760,"complete first layer")
    rows = []
    for m in st.MODELS:
        for s in st.SUPPORTS:
            for side in ("before","after"):
                gap = (102 if m=="ad" else 26) if side=="before" else (26 if m=="ad" else 102)
                for measure,null in dict(region=1/16,window=1/36,cell=1/576).items():
                    x = {}
                    for role in st.ROLES:
                        for mode in st.MODES:
                            x[role,mode]=np.asarray([float(records[m,s,role,mode,i][measure+"_"+side])
                                                     for i in ids])-null
                        x[role,"A"]=x[role,"same"]-x[role,"shift"]
                    for term in (*st.MODES,"A"):
                        x["N-V",term]=x["normal",term]-x["visible",term]
                    for (role,term),v in x.items():
                        rows.append(st.interval(dict(model=m,support=s,gap=gap,role=role,term=term,n=len(v),
                                                     null_share=null),measure,st.weighted(v,g,w)))
    return rows


def run(root,out):
    require(__debug__ and out==root/"summary/spacing-stats" and not out.exists()
            and out.resolve()==out, "fresh O6 output")
    modules = ("inc_spacing_stats","inc_history_stats","inc_account","inc_camera_inputs","inc_source_swap",
               "inc_camera_stats","inc_cascade","inc_fuse","inc_parent","inc_stats","config","runlog")
    code = {k:digest(EXP/"e002"/(k+".py")) for k in modules}
    proof = {}
    pairs,data,stage = st.load(root,proof,"spacing",ARMS)
    tabs = st.summarize(pairs,data,st.DRAWS,ARMS,EXTRA,decisions)
    tabs["first"] = first_layer(root,proof,pairs)
    require(all(digest(path)==v for path,v in proof.items())
            and all(digest(EXP/"e002"/(k+".py"))==v for k,v in code.items()), "O6 source drift")
    out.mkdir()
    for name,records in tabs.items():
        table(out/(name+".csv"),records)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),stage=stage,inputs=proof,
        modules=code,manifest=st.X_MANIFEST,n=len(pairs),answers=len(data),numpy=np.__version__,
        sha={k+".csv":digest(out/(k+".csv")) for k in tabs},draws=st.DRAWS,seed=st.SEED,decision=tabs["decision"],
        scope="O6 query-to-normal only, X 576+576, AD comparison removed. a original, i conditional, "
              "m mass, t both. AD gap 102 to 26 and native gap 26 to 102. Each arm uses its own live state.",
        inference="A is same minus shift. Main contrasts are left minus right. Decision favors gap 102, so "
                  "the native signs are reversed. Each decision must hold for both supports. Only probability "
                  "effects are compared across models. Same O5 clustered intervals and held-product thresholds. "
                  "The control gate is frozen at a.same by support, model and batch. Changes are before to after.",
        attention="Layer 1 of i, equal-weight conditional means minus the uniform null of exact, 4x4-window or "
                  "6x6-region matches. The null applies to levels. It cancels in A and N-V differences."))
    print(out,{k:len(v) for k,v in tabs.items()},tabs["decision"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
