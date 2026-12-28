"""Z3. Independently check Z2 endpoints, grid exchanges and paired response effects."""
import argparse
from collections import defaultdict
import gzip
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer

from . import field_order as fo, pixel_audit as px, reference_score as rs
from . import tile_audit as z2, tile_factor as z3, reference_factor_audit as x4
from .control_score import digest, load_panels, read, stable
from .map_factor_audit import profile
from .score_io import check, FIELDS

OPERATOR="d58812746db0730723cfbfc20b087c63b1d071c37323a6427b2646bf6f201688"
CONFIG="f8f8e60087b1e584351675384118b4b948423b95969f3d7116e7ef5b9ad85db6"


def validate(root,d,plans):
    c=read(d/"config.json")
    reg=read(z2.EXP/"results"/"runs"/(d.name+".json"))
    r=read(d/"result.json")
    check(d.resolve()==(root/"runs"/d.name).resolve() and reg["status"]=="passed" and
          reg["label"]==c["label"] and reg["config_hash"]==digest(d/"config.json") and
          reg["working_tree_hash"]==c["source_hash"] and
          reg["evidence"][0]["sha256"]==digest(d/"evidence.json"),"registration")
    src=Path(c["source_dir"])
    check(digest(src/"lt/tile_factor.py")==OPERATOR and
          digest(src/"lt/tile_views.py")==z2.OPERATOR and
          digest(src/"configs/z3.json")==CONFIG,"source drift")
    z3.validate(c)
    check(c["label"] in plans and all(c[k]==v for k,v in plans[c["label"]].items() if k!="parents")
          and set(plans[c["label"]]["parents"])<=set(c["parents"]) and c["deterministic"] and
          c["manifests"]=={str(root/"manifests"/(p+".jsonl")):rs.LOCKS[p] for p in z2.DEVS}
          and c["model_revision"]==rs.MODEL and c["dataset_revision"]==rs.DATA and
          r["cache_hits"]==1152 and r["cache_writes"]==r["tile_calls"]==0,"Z3 provenance")
    return c


def add_layout(locks,t,vid,ad,plan,old):
    ref,q=t["slots"]
    z2.geometry(q,ad,"wide")
    sel,mer,mp=map(int,plan)
    meta=q["meta"]
    if not old:
        fact=meta.pop("tile_factor")
        check((fact["selection"],fact["merger"],fact["map"])==
              (sel,mer,mp if ad=="e1_map" else None),"role mismatch")
        stable(locks["selection"],(vid,sel),fact["selection_scores"],"selection scores")
        if ad=="e1_map":
            field=fact["map_field"]
            stable(locks["fields"],(vid,mp),field,"field between arms")
            check(len(field)==256 and meta["selected_wide"]==[field[i] for i in q["idx"]],"queried scores")
            extra=profile(torch.tensor(field,dtype=torch.float32),q["idx"])
            check(rs.signature(extra)==q["extra_sha256"],"unreproducible profile")
        else:
            check(fact["map_field"] is None,"unexpected profile")
    stable(locks["support"],vid,ref,"support change")
    stable(locks["position"],(vid,sel),(q["idx"],t["positions"]),"route positions")
    stable(locks["value"],(vid,sel,mer),q["feature_sha256"],"inconsistent merger")
    stable(locks["packed"],(vid,ad,plan),q,"endpoint mismatch")


def saved_trace(trace):
    # The worker's JSON writer serializes the ordered ROLES tuple as a list.
    check(trace["roles"] == z3.ROLES,"Z3 factor order")
    return {**trace, "roles":list(trace["roles"])}


def collect(root,dirs):
    config=z2.EXP/"configs/z3.json"
    check(digest(config)==CONFIG and digest(Path(z3.__file__))==OPERATOR and
          digest(fo.TOKENIZER)==rs.TOKENIZER,"local snapshot drift")
    spec=read(config)
    jobs={j["label"]:{**spec["common"],**j} for j in spec["jobs"]}
    parents={root/"runs"/p for j in spec["jobs"] for p in j["parents"]}
    check(len(parents)==4 and len(set(dirs))==len(jobs)==6,"incomplete parent sets")
    files,runs=[],[]
    panels=load_panels(root/"manifests",z2.DEVS,1,files)
    rows=[r for p in z2.DEVS for r in panels[p]]
    tok=Tokenizer.from_file(str(fo.TOKENIZER))
    fake=SimpleNamespace(side=448,n=256,taps=(16,),cache_dir=root/"cache/vision-448",
                         device=torch.device("cpu"),hits=0,writes=0)
    wrapper=z3.TileFactorHost(fake)
    trace=[saved_trace(wrapper.trace(r)) for r in rows]
    locks=defaultdict(dict)
    old_preds,new_preds={},{}
    values=defaultdict(dict)
    for d in [*sorted(parents),*dirs]:
        old=d in parents
        if old:
            c,ad,view,_=z2.job(root,d,False)
            check(view in ("WW","TW"),"unexpected Z2 source")
            targets={"wide":"000" if view=="WW" else ("111" if ad=="e1_map" else "110")}
        else:
            c=validate(root,d,jobs)
            ad=c["adapter"][3:]
            targets={route:route[-3:] for route in c["routes"]}
            check(read(d/"preprocess.json")==trace,"trace")
        block=defaultdict(dict)
        run=fo.collect(d,panels,1,tok,defaultdict(dict),block,files)
        stable(locks["protocol"],ad,run["protocol"],"training or inference drift")
        check(digest(d/"preprocess.json")==read(d/"evidence.json")["preprocess.json"]["sha256"],"trace SHA")
        runs.append(dict(label=c["label"],receipt=digest(d/"evidence.json"),**run))
        with gzip.open(d/"layouts.jsonl.gz") as stream:
            for row in rows:
                vid=row["view_id"]
                for name in c["routes"]:
                    t=rs.parse(next(stream))
                    check((t["view_id"],t["route"])==(vid,name),"layout order")
                    if name in targets:
                        add_layout(locks,t,vid,ad,targets[name],old)
            check(not stream.read(),"layout tail")
        for name,p in targets.items():
            b=block[c["adapter"]+"/"+name]
            saved=old_preds if old else new_preds
            check((ad,p) not in saved,"duplicate plan")
            saved[ad,p]={qid:(q["first_id"],q["logits"]) for qid,q in b.items()}
            if not old:
                values[ad][p]={r["view_id"]:px.decode(r,{f:b[r["questions"][f]["question_id"]]
                                for f in FIELDS},"identity") for r in rows}
    replay=[dict(adapter=a,plan=p,**px.compare(old,new_preds[a,p])) for (a,p),old in old_preds.items()]
    check(len(replay)==4 and all(t["first_changed"]==t["logits_changed"]==0 and t["n"]==1536
                                 for t in replay),"Z2 replay failed")
    check(set(values["m512"])==set(x4.POLICIES[::2]) and set(values["e1_map"])==set(x4.POLICIES),
          "incomplete factorial")
    for row in rows:
        v=row["view_id"]
        w=wrapper.images(row)
        for sel in (0,1):
            idx=locks["position"][v,sel][0]
            field=locks["fields"][v,sel]
            ranked=sorted(range(256),key=lambda i:(-field[i],i))
            check(sorted(ranked[:64])==idx and [field[i] for i in idx]==locks["selection"][v,sel],
                  "selection not reproduced by profile")
            for mer,q in enumerate((w,w.tiled)):
                check(rs.signature(q.z[idx])==locks["value"][v,sel,mer],"crossed raw BF16 values")
    check(fake.hits==1152 and fake.writes==wrapper.tile_calls==0,"CPU replay cache drift")
    return panels,values,replay,dict(cached_queries=len(rows),files=files,runs=runs,tokenizer=rs.TOKENIZER)


def summarize(panels,values,draws,seed):
    """Map uses all three switches. MLP has no profile switch and is integrated over two."""
    result=defaultdict(list)
    rename=dict(zip(x4.ROLES,z3.ROLES))
    for ad,by in values.items():
        full=ad=="e1_map"
        check(set(by)==set(x4.POLICIES if full else x4.POLICIES[::2]),"bad cells")
        table=x4.summarize(panels,by if full else {k:by[k[:2]+"0"] for k in x4.POLICIES},draws,seed)
        for name,data in table.items():
            for r in data:
                if not full:
                    if "plan" in r and r["plan"][-1]=="1": continue
                    if "map" in r.get("factor",""): continue
                    if "a" in r and r["a"][-1]=="1": continue
                    if r.get("b")=="111":r["b"]="110"
                if "factor" in r:
                    r["factor"]="*".join(rename.get(k,k) for k in r["factor"].split("*"))
                    if not full and r["factor"]=="111-000":r["factor"]="110-000"
                result[name].append(dict(adapter=ad,**r))
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--runs",nargs=6,type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--bootstrap",type=int,default=2000)
    ap.add_argument("--seed",type=int,default=20261228)
    a=ap.parse_args()
    root=Path(os.environ["LT_ROOT"])
    check(a.out.resolve().parent==root/"scores" and not a.out.exists() and a.bootstrap>0,"output")
    panels,v,replay,meta=collect(root,a.runs)
    tables=summarize(panels,v,a.bootstrap,a.seed)
    px.save(a.out,dict(**tables,replay=replay),dict(**meta,code=digest(Path(__file__)),
            command=sys.argv,bootstrap=a.bootstrap,seed=a.seed,operator=OPERATOR,config=CONFIG))
    print(a.out,digest(a.out/"summary.json"))


if __name__=="__main__":
    main()
