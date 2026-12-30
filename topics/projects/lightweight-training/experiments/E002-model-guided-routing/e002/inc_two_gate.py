"""C10. Geometry disagreement as a label-blind trigger on two supplied regions."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_hidden_window as c9
from .inc_hidden_window import d, score, read, require, sha, digest, table, write_json

ARMS = "base deep h16 ad qwen ad_r qwen_r".split()


def trigger(g16,g24):
    """Only two scalar scores for the same image. Zeros retain the incumbent."""
    return (np.sign(g16)*np.sign(g24))<0


def resolve(g16,g24,reader):
    return np.where(trigger(g16,g24),reader,g16)


def inputs(root,proof):
    pairs,data,native = c9.inputs(root,proof)
    folder = root/"summary/hidden-window"
    meta = json.loads(read(folder/"audit.json",proof))
    raw = read(folder/"examples.csv",proof)
    require(meta["n"]==351 and meta["manifest"]==d.X_MANIFEST and meta["sha"]["examples.csv"]==sha(raw)
            and meta["modules"]["inc_hidden_window"]==digest(c9.__file__)
            and all(proof[k]==h for k,h in meta["inputs"].items()),"C9 reference")
    witness = {}
    for z in csv.DictReader(raw.decode().splitlines()):
        i,s,m = (z[k] for k in ("pair_id","support","model"))
        require((i,s,m) not in witness,"repeat")
        f = d.SUPPORTS[s][0]*2
        x = c9.image_diffs({(g,a):data[i,m,g,a,f] for g in d.REGIONS for a in d.ARMS})
        for key in ("x","r","yes","L","g16"):
            src = native[i,s,key] if key=="g16" else x[key]
            require(list(src)==[float(z[key+"_"+side]) for side in ("V","N")],"unit replay")
        witness[i,s,m] = x
    require(len(witness)==1404,"C9 crossing")
    return pairs,native,witness


def estimates(tabs,pairs,ids,values,draws):
    products = sorted({pairs[i]["product"] for i in ids})
    g = np.array([products.index(pairs[i]["product"]) for i in ids])
    w = d.bootstrap(len(products),draws,d.SEED)
    for s,arms in values.items():
        for a,mat in arms.items():
            others = ["none"]+([b for b in ARMS if b!=a] if a in d.MODELS else [])
            for b in others:
                x = mat if b=="none" else mat-arms[b]
                sums = np.zeros((len(products),x.shape[1]))
                np.add.at(sums,g,x)
                den = np.bincount(g,minlength=len(products))
                u = (w@sums)/(w@den)[:,None]
                lo,hi = np.quantile(u[1:],[.025,.975],axis=0)
                for j,k in enumerate(c9.METRICS):
                    head = dict(support=s,arm=a,ref=b,metric=k)
                    tabs["main"].append(dict(head,n=len(ids),value=u[0,j],lo=lo[j],hi=hi[j]))
                    if k in ("V","N","H"):
                        for t,p in enumerate(products):
                            tabs["product"].append(dict(head,product=p,n=int(den[t]),value=sums[t,j]/den[t]))


def changes(tabs,s,base,active,arms):
    for j,side in enumerate(("V","N")):
        for name,keep in (("all",np.ones(len(base),bool)),("disagree",active[:,j]),
                          ("g16_T",active[:,j]&(base[:,j]>0)),("g16_P",active[:,j]&(base[:,j]<0))):
            for a,mat in arms.items():
                before,after = arms["base"][keep,j],mat[keep,j]
                counts = np.bincount((6*before+2*after).astype(int),minlength=9)
                tabs["changes"].append(dict(support=s,side=side,path=name,arm=a,n=int(keep.sum()),
                        former=before.sum(),final=after.sum(),net=(after-before).sum(),
                        **{f"n{k//3}{k%3}":int(t) for k,t in enumerate(counts)}))


def decide(rows):
    low = {(z["support"],z["arm"],z["ref"],z["metric"]):z["lo"] for z in rows}
    for m,other in (("ad","qwen"),("qwen","ad")):
        tests = {b:int(min(low[s,m,b,h] for s in d.SUPPORTS for h in ("V","H"))>0)
                 for b in ("base","deep","h16",other,m+"_r")}
        yield dict(model=m,over_base=tests["base"],over_deep=tests["deep"],over_h16=tests["h16"],
                   over_other=tests[other],over_open=tests[m+"_r"],
                   complementary=int(tests["base"] and tests["deep"] and tests[other]),
                   investigate=int(m=="qwen" and tests["base"] and tests["deep"] and tests["h16"] and tests[m+"_r"]))


def summarize(pairs,native,witness,draws=d.DRAWS):
    ids = sorted(pairs)
    tabs = defaultdict(list)
    results,called = {},{}
    for s in d.SUPPORTS:
        base,deep,loc = [np.array([native[i,s,k] for i in ids]) for k in ("g16","g24","h16")]
        active = trigger(base,deep)
        candidate = dict(base=base,deep=deep,h16=loc)
        for m in d.MODELS:
            for k,suffix in (("x",""),("r","_r")):
                candidate[m+suffix] = np.stack([witness[i,s,m][k] for i in ids])
        arms = {}
        for a in ARMS:
            diff = resolve(base,deep,candidate[a])
            require(np.array_equal(diff,-resolve(-base,-deep,-candidate[a])) and
                    np.array_equal(diff[~active],base[~active]),"privileged direction or wrong gate")
            arms[a] = score(diff)
        require(np.array_equal(active,((base>0)&(deep<0))|((base<0)&(deep>0))),"gate")
        results[s],called[s] = arms,active
        changes(tabs,s,base,active,arms)
        for j,i in enumerate(ids):
            for t,side in enumerate(("V","N")):
                if active[j,t]:
                    out = {k:z[j,t] for k,z in arms.items()}
                    tabs["examples"].append(dict(pair_id=i,**pairs[i],support=s,side=side,**out))
    for j,side in enumerate(("V","N")):
        act1,act2 = (called[s][:,j] for s in d.SUPPORTS)
        for a in ARMS:
            x,y = (results[s][a][:,j] for s in d.SUPPORTS)
            tabs["repeat"].append(dict(side=side,arm=a,n=len(ids),twice=int((act1&act2).sum()),
                either=int((act1|act2).sum()),both_win=int(((x==1)&(y==1)).sum()),
                neither_win=int(((x==0)&(y==0)).sum()),both_changed=int(((x!=results["R1"]["base"][:,j])&
                                                                    (y!=results["R2"]["base"][:,j])).sum())))
    estimates(tabs,pairs,ids,results,draws)
    tabs["decision"] = list(decide(tabs["main"]))
    return tabs


def save(root,out):
    require(__debug__ and out==root/"summary/two-gate" and not out.exists(),"C10 target")
    proof = {}
    tabs = summarize(*inputs(root,proof))
    require(all(digest(f)==h for f,h in proof.items()),"input drift")
    out.mkdir()
    for k,z in tabs.items():
        table(out/(k+".csv"),z)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),inputs=proof,root=str(root),
        module=digest(__file__),parent=digest(c9.__file__),manifest=d.X_MANIFEST,n=351,
        draws=d.DRAWS,seed=d.SEED,numpy=np.__version__,sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="C10. C9 preselected regions. Disagreement trigger uses single-image geometry. Diagnostic only.",
        rule="V and N trigger separately on g16*g24<0. Otherwise use g16. deep chooses g24. "
             "ad_r,qwen_r use open reorder controls. H=V-N. nIJ g16 to final, 0/1/2 loss/tie/win. "
             "Rows g16_T and g16_P are disjoint subsets of disagreement. Higher N is a position bias.",
        gates="Both supports, lower bounds on full-cohort V and H over both geometric and competing model "
              "for complementarity. Native follow-up also checks h16 and matched numerical control.",
        decision=tabs["decision"]))
    print(out,{k:len(v) for k,v in tabs.items()},tabs["decision"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    save(**vars(parser.parse_args()))
