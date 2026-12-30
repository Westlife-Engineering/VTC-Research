"""C7. Paired native write comparisons and sign-by-axis interactions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_compete_stats as v,inc_terminal_stats as tm
from .config import digest
from .runlog import write_json
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import require
from .inc_steer_op import AXES,ARMS

CONTROLS = dict(q="rdp",s="qdt")
PAIRS = ([(a,"a") for a in ARMS[1:]]+[(a+"+",a+"-") for a in AXES]+
         [(k+"+",a+"+") for k,controls in CONTROLS.items() for a in controls])


def evaluate(out):
    keys = ("support","arm","reference","metric")
    def index(name):
        return {tuple(z[k] for k in keys):z for z in out[name]}
    direct,interaction = index("contrasts"),index("interaction")
    for a,controls in CONTROLS.items():
        for s in v.SUPPORTS:
            def val(metric,ref="a",col="value"):
                return direct[s,a+"+",ref,metric][col]
            gate = dict(hit=val("hit10")>=.03-1.e-12,fp=val("fp10")<=.01+1.e-12,
                        raw_hit=val("V_binary")>=0,raw_fp=val("N_yes")<=.01+1.e-12,
                        auc=val("within_auc",col="lo")>0)
            gate["binary"] = all(gate.values())
            gate["signed"] = val("within_auc",a+"-","lo")>0 and val("hit10",a+"-")>0
            gate["specific"] = all(interaction[s,a,b,"within_auc"]["lo"]>0 for b in controls)
            gate["extra"] = a=="q" or (val("within_auc","q+","lo")>0 and val("hit10","q+")>0)
            gate["attributed"] = all(gate.values())
            gate["safe"] = all(val(k+"_"+t)>=-.02-1.e-12 for k in ("V","N") for t in ("type","location","joint"))
            gate["three"] = gate["safe"] and gate["binary"]
            yield dict(support=s,arm=a,**{k:int(b) for k,b in gate.items()})


def analyze(path,draws=v.DRAWS):
    with path.open(newline="") as stream:
        rows = v.load(stream,ARMS)
    base = rows["R1","a"]
    products,g = np.unique([z["product"] for z in base],return_inverse=True)
    batch = np.array([z["batch"] for z in base])
    weights = v.stats.bootstrap(len(products),draws,v.SEED)
    out = defaultdict(list)
    strata = v.groups(base)
    for s in v.SUPPORTS:
        x,est,frozen = {},{},None
        for a in ARMS:
            group = rows[s,a]
            x[a],est[a],limits = v.measure(group,g,batch,weights,frozen)
            if a=="a":
                frozen = limits
            out["arms"].extend(tm.intervals(est[a],support=s,arm=a))
            out["answers"].extend(tm.answers(group,support=s,arm=a))
            for (b,j,_),t in limits.items():
                n = x[a]["n"][(batch==b)&(g!=j)]
                out["thresholds"].append(dict(support=s,arm=a,batch=b,held=products[j],donors=len(n),
                                               fp=int((n>t[0]).sum()),ties=int((n==t[0]).sum()),t10=t[0]))
        for a,b in PAIRS:
            key = dict(support=s,arm=a,reference=b)
            out["contrasts"].extend(tm.intervals(tm.subtract(est[a],est[b]),**key))
            out["changes"].extend(v.changes(x[a],x[b],slice(None),**key))
            if a in ("q+","s+"):
                out["flips"].extend(v.flips(base,x[a],x[b],**key))
                if b=="a":
                    for (axis,level),take in strata.items():
                        out["strata"].extend(v.changes(x[a],x[b],take,**key,axis=axis,level=level))
        signs = {a:tm.subtract(est[a+"+"],est[a+"-"]) for a in AXES}
        for a,controls in CONTROLS.items():
            for b in controls:
                out["interaction"].extend(tm.intervals(tm.subtract(signs[a],signs[b]),support=s,arm=a,reference=b))
    out["decision"] = list(evaluate(out))
    return out


def run(root,out):
    require(__debug__ and out==root/"summary/steer-stats" and not out.exists(),"new C7 estimates")
    folder = root/"summary/steer"
    audit,path = folder/"audit.json",folder/"cases.csv"
    proof = {str(p):digest(p) for p in (audit,path)}
    meta = json.loads(audit.read_bytes())
    require(meta["manifest"]==X_MANIFEST and meta["stage"]=="steer01" and meta["n"]==360
            and meta["sha"][path.name]==proof[str(path)],"source")
    result = analyze(path)
    require(all(digest(p)==proof[str(p)] for p in (audit,path)),"input changed")
    out.mkdir()
    for k,rows in result.items():
        if rows:
            table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=X_MANIFEST,inputs=proof,n=360,
        stage=meta["stage"],modules={str(p):digest(p) for p in
            (__file__,v.__file__,v.camera.__file__,v.stats.__file__,tm.__file__)},
        numpy=np.__version__,draws=v.DRAWS,seed=v.SEED,sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="Signed writes. Direct arm minus reference; interaction is (plus-minus) minus same contrast on "
              "control axis. Refit normal cutoffs per batch, leave entire product out. Frozen at a in frozen_*. "
              "Product resampling shared between all arms; both supports required."))
    print(out,{k:len(z) for k,z in result.items()},result["decision"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    run(**vars(p.parse_args()))
