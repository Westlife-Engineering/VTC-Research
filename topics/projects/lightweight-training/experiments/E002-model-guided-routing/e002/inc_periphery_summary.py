"""C4. Rejoin both ends of the physical edge before comparing concrete alternatives."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_periphery_check as check, inc_periphery_shuffle as shuffle, inc_periphery_stats as stats
from .config import digest
from .inc_account import table
from .inc_fuse import require,read,sha
from .runlog import write_json

w = check.w
DISTINCT = {"type":160,"location":201}
DRAWS = 4000
SEED = 42


def design(kind,pairs,masks,graph):
    options = list(w.questions.OPTIONS[kind])
    require(options[-1]==w.questions.NONE,"none order")
    groups,meta,edges = defaultdict(dict),{},{}
    for i,p in sorted(pairs.items()):
        code = masks[i,"type"]
        require(code==p["code"],"type label")
        k = p["product"],p["camera"]
        groups[k][i] = options.index(masks[i,kind]) if masks[i,kind] is not None else None
        trials = graph.get((i,"R1"),[])
        meta[i] = dict(product=p["product"],camera=p["camera"],code=code,quadrant=masks[i,"location"] or "",
                       bin=p["bin"],batch=p["batch"],n_t=trials[0]["n_t"] if trials else 0)
        for z in trials[1:]:
            j = z["peer"]
            if kind in w.allowed(masks,i,j):
                require((i,j) not in edges,"repeated S10 pair")
                edges[i,j] = z
    for (i,j),z in edges.items():
        other = edges[j,i]
        require(z["readable"]==other["readable"] and z["truth"]==other["placebo"] and
                (z["product"],z["camera"],z["support_id"])==
                (other["product"],other["camera"],other["support_id"]),"different shared U")
    ids = sorted((i,j) for i,j in edges if i<j)
    require(len(groups)==90 and len(ids)==check.NUM[kind] and
            sum(masks[i,kind]!=masks[j,kind] for i,j in ids)==DISTINCT[kind],"edge inventory")
    return options,groups,ids,meta,edges


def arrays(data,kind,options,ids,edges,pairs,masks):
    shape = (2,2,len(ids),2,2,5,2)
    scores = np.full((*shape,len(options)),np.nan)
    actual = np.full(shape,-2,dtype=np.int16)
    lookup = {k:(a,b) for a,z in enumerate(ids) for b,k in enumerate((z,z[::-1]))}
    for z in data:
        if z["kind"]!=kind:
            continue
        i,j,role = z["pair_id"],z["peer"],z["role"]
        target = masks[i,kind]
        require(z["target"]==target and z["other"]==masks[j,kind] and z["view_id"]==pairs[i][role]["view_id"]
                and int(z["n_u"])==len(edges[i,j]["readable"]) and
                z["truth"]==(target if role=="visible" else w.questions.NONE),"orientation")
        k = (w.MODELS.index(z["model"]),w.SUPPORTS.index(z["support"]),*lookup[i,j],
             w.MENUS.index(z["menu"]),w.ARMS.index(z["arm"]),check.SIDES.index(role))
        require(actual[k]==-2 and int(z["correct"])==(z["pred"]==z["truth"])
                and int(z["invalid"])==int(not z["pred"]),"decision or duplicate")
        actual[k] = options.index(z["pred"]) if z["pred"] else -1
        scores[k] = [float(z["score_"+t]) for t in options]
    require(np.isfinite(scores).all() and np.max(np.abs(np.exp(scores).sum(-1)-1))<1.e-5 and
            (actual>=-1).all(),"C4 missing edge, arm or option")
    return scores,actual


def analyze(groups,ids,scores,actual,meta,draws=DRAWS):
    require(tuple(stats.ARMS)==w.ARMS and tuple(stats.SUPPORTS)==w.SUPPORTS and
            tuple(stats.MODELS)==w.MODELS and tuple(stats.MENUS)==w.MENUS,"tensor order")
    permutation = shuffle.run(groups,ids,scores[:,:,:,:,:,1:,:,:-1],draws=draws,seed=SEED)
    require(all(0<z["draws"]<=draws for z in permutation),"empty permutation")
    tabs = stats.summarize(groups,ids,scores,actual,meta,permutation,draws=draws,seed=SEED)
    return dict(tabs,permutation=permutation)


def run(root,out):
    require(__debug__ and out==root/"summary/periphery-stats" and not out.exists(),"fresh C4 statistics")
    proof = {}
    pairs,_,h = check.c.cohort(root/"dataset/data",proof)
    source = root/"summary/periphery"
    audit = check.c.load(source/"audit.json",proof)
    require(audit["manifest"]==w.X_MANIFEST==h and audit["edges"]==check.NUM and
            audit["stage"]=="periphery01" and audit["counts"]["tests"]==check.N,"C4 acceptance")
    path = source/"cases.csv"
    require(digest(path)==audit["sha"][path.name],"C4 answers")
    proof[str(path)] = audit["sha"][path.name]
    with path.open(newline="") as f:
        data = list(csv.DictReader(f))
    require(len(data)==check.N,"tasks")
    parent = w.history(root)
    graph = w.base.design.index(parent)
    design_file = parent/"summary/restore-input/inputs.jsonl"
    require(sha(read(design_file,proof))==audit["inputs"][str(design_file)],"geometry drift")
    masks,_,_ = w.inputs(w.Sample(root/"dataset"))
    order,result = {},defaultdict(list)
    for kind in w.KINDS:
        options,groups,ids,meta,edges = design(kind,pairs,masks,graph)
        scores,actual = arrays(data,kind,options,ids,edges,pairs,masks)
        rows = analyze(groups,ids,scores,actual,meta)
        require(all(z["n"]==DISTINCT[kind] for z in rows["permutation"]),"different-edge subset")
        order[kind] = options
        for k,tab in rows.items():
            result[k].extend(dict(kind=kind,**row) for row in tab)
    out.mkdir()
    for k,tab in result.items():
        table(out/(k+".csv"),tab)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=h,
        edges=check.NUM,distinct=DISTINCT,inputs=proof,module=digest(__file__),order=order,draws=DRAWS,seed=SEED,
        modules={str(m.__file__):digest(m.__file__) for m in (w,check,stats,shuffle)},
        sha={f.name:digest(f) for f in out.glob("*.csv")},
        scope="Only edges with two available questions and different concrete labels. Within edge, average "
              "both ends and both menus unless noted. The normal side is scored with the visible side's "
              "alternatives for F, but with NONE for actual correctness. Permutations keep entire items "
              "together within product and camera, and preserve missing location questions."))
    print(out,{k:len(v) for k,v in result.items()},result["decision"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    run(**vars(p.parse_args()))
