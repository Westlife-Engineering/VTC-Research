"""B8. Paired reassessment of the original and four equal-angle perturbations."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import shlex
import sys

from . import inc_binary_contrasts as b
from .config import EXP,digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import cohort,require
from .inc_fuse_stats import SUPPORTS
from .runlog import write_json

ARMS=("a","r","p","s","f")
CONTRASTS=[(a,"a") for a in ARMS[1:]]+[("r",a) for a in ARMS[2:]]


def load(root):
    hashes={}
    pairs,_,manifest=cohort(root/"dataset/data",hashes)
    rows,data=b.source(root,"subspace",hashes)
    base,_=b.source(root,"mlp",hashes)
    models=data["models"]
    require(manifest==X_MANIFEST and len(pairs)==data["n"]==360 and data["source"]==str(root/"dataset")
            and models and set(models)<={"ad","qwen"},"B8 parent manifest")
    old={(z["model"],z["support"],z["pair_id"],z["role"]):z for z in base if z["mode"]=="a"}
    evidence={}
    for z in rows:
        k=(m,s,i,t)=(z["model"],z["support"],z["pair_id"],z["role"])
        a=z["arm"]
        ref=old[k]
        require((k,a) not in evidence and ref["row_sha"]==z["parent_sha"] and
                all(z[x]==ref[x] for x in ("product","camera","bin","batch","code","view_id","ref"))
                and pairs[i][t]["view_id"]==z["view_id"] and z["ref"]==pairs[i]["support"][s],
                "B8 join")
        if a=="a":
            require(all(z[c]==ref[c] for c in ("m","yes","tie","invalid","answer_sha256")),"B8 replay")
        evidence[k,a]=z
    require(evidence.keys()==set(product(product(models,SUPPORTS,pairs,b.ROLES),ARMS)),"B8 keys")
    return models,pairs,evidence,hashes


def screen(tables,models):
    index={(z["model"],z["support"],z["reference"],z["metric"]):z for z in tables["paired"] if z["arm"]=="r"}
    for m,s in product(models,SUPPORTS):
        def item(k,other="a"):
            return index[m,s,other,k]
        def change(k,other="a"):
            return item(k,other)["contrast"]
        ci=item("within_auc")
        wins={key+"_"+other:change(key,other) for key in ("within_auc","batch_m_hit10") for other in "psf"}
        base=(change("batch_m_hit10")>=.05-1e-12 and change("batch_m_fp10")<=1e-12
              and ci["contrast"]>=.02-1e-12 and ci["lo"]>1e-12)
        tables["decision"].append(dict(model=m,support=s,auc=ci["contrast"],lo=ci["lo"],hi=ci["hi"],
            hit_change=change("batch_m_hit10"),fp_change=change("batch_m_fp10"),
            **wins,base_pass=base,passed=base and min(wins.values())>1e-12))
    return "qwen" in models and all(z["passed"] for z in tables["decision"] if z["model"]=="qwen")


def analyze(models,design,evidence):
    output=defaultdict(list)
    for s in SUPPORTS:
        all_results={}
        for m in models:
            first=None
            result={}
            for a in ARMS:
                ctx=dict(model=m,support=s,arm=a)
                raw=[[evidence[(m,s,i,t),a] for t in b.ROLES] for i in design.ids]
                result[a]=b.estimate(design,raw,first,("m",),{},{},output,ctx)
                if first is None:
                    first=result[a][0]
                for j,role in enumerate(b.ROLES):
                    counts={}
                    vals=[t[j] for t in raw]
                    for key in ("pred","strict","period","library"):
                        for val in ("Yes","No",""):
                            counts[key+"_"+(val or "invalid")]=sum(z[key]==val for z in vals)
                    output["answers"].append(dict(**ctx,role=role,n=len(raw),**counts,
                        ties=sum(int(z["tie"]) for z in vals),changed_ties=sum(int(z["changed_tie"]) for z in vals)))
            for a,ref in CONTRASTS:
                b.contrast(output,dict(model=m,support=s,arm=a,reference=ref),result,{a:1,ref:-1})
            all_results[m]=result
        if set(models)=={"ad","qwen"}:
            for a,ref in CONTRASTS:
                for metric in ("within_auc","camera_auc","V_yes","N_yes","rank","batch_m_hit10","batch_m_fp10",
                               "batch_m_hit5","batch_m_fp5","QS__batch_m_hit10","tiny__batch_m_hit10"):
                    d=[all_results[m][a][1][metric]-all_results[m][ref][1][metric] for m in ("ad","qwen")]
                    output["cross"].append(dict(support=s,arm=a,reference=ref,metric=metric,
                                               ad=d[0][0],qwen=d[1][0],**b.ci(d[0]-d[1])))
    promote=screen(output,models)
    return output,promote


def run(root,out):
    require(__debug__ and out.parent==root/"summary" and not out.exists(),"fresh output")
    models,pairs,evidence,hashes=load(root)
    tabs,promote=analyze(models,b.Design(pairs),evidence)
    out.mkdir()
    for k,rows in tabs.items():
        table(out/(k+".csv"),rows)
    modules=("inc_subspace_stats","inc_binary_contrasts","inc_cycle_stats","inc_fuse_stats","inc_geom_fuse","inc_fuse")
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=X_MANIFEST,n=len(pairs),
            inputs=hashes,modules={k:digest(EXP/"e002"/(k+".py")) for k in modules},
            sha={n+".csv":digest(out/(n+".csv")) for n in tabs},models=models,
            draws=b.DRAWS,seed=b.SEED,promote=promote,
            scope="Main table events are counts. D,C and subgroup estimates are means. "
                  "Batch gates refit on remaining products on each resample. Fixed uses the original a "
                  "gate from that batch. Cross-model changes use AD minus Qwen and paired draws."))
    print(out,models,{k:len(v) for k,v in tabs.items()},promote)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.root.resolve(),a.out.resolve())
