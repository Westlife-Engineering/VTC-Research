"""Q2: paired menu perturbations of type and location at the same B1 inspection input."""
import argparse
import ast
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import control_score as cs, distractors as gen, field_order as fo
from .score import bootstrap
from .score_io import NONE, check, load_predictions, unique_keys, validate_question
from .swap_brief import receipt

EXP = Path(__file__).resolve().parents[1]
PLAN = EXP/"configs/q2.json"
PLAN_HASH = "b71496e657897d28315a62f24e84de931ba830cec109dcfa2ef109f5da2edb81"
QIDS = {"dev1":"fc847d45e8ea05a2ef6326ad3d92c1baf23c66a382665227439eee62b29b99c2",
        "dev2":"9c9ddaaac1ca63a19a982d4a0288d1bb972856d3d52c6042049aeec3e18d8055"}
VERSIONS = ("original","concrete","all_wrong","swap")
FIELDS = ("type","loc")
PANELS = ("dev1","dev2")
# Target minus reference. Q2 always deploys wide at 64.
CONTRASTS = (("original384","repeat384"),("stratified384","stratrepeat384"),
             ("original192","original96"),("original384","original192"),("original384","original96"),
             ("stratified384","original384"),("wide384","original384"),("full384","original384"))


def verify(row,items):
    check([(v,f) for v,f,q in items]==[(v,f) for v in VERSIONS for f in FIELDS],"variant order")
    concrete={}
    for v,f,q in items:
        validate_question(row,f,q)
        src=row["questions"][f]
        parent=src["question_id"]
        key=json.dumps(["lt-distractors-v1",42,"qid",parent,f,v,q["prompt"]],
                       ensure_ascii=False,separators=(",",":"))
        lines=q["prompt"].splitlines()
        parent_lines=src["prompt"].splitlines()
        check(q["question_id"]==sha256(key.encode()).hexdigest() and q["parent_question_id"]==parent
              and q["variant"]==v and q["semantic_answer"]==src["semantic_answer"]
              and q["letters"]==src["letters"] and len(lines)==len(parent_lines)
              and (lines[0],lines[-1])==(parent_lines[0],parent_lines[-1]), "question identity or truth")
        raw=[src["option_ids"][l] for l in src["letters"]]
        cur=[q["option_ids"][l] for l in q["letters"]]
        t,e=src["target"],raw.index(NONE)
        wrong=set(range(len(raw)))-{t,e}
        moved={i for i,(a,b) in enumerate(zip(raw,cur)) if a!=b}
        if v=="original":
            check(not moved and q["prompt"]==src["prompt"],"original changed")
        elif v=="concrete":
            check(moved==wrong,"incorrect derangement")
            concrete[f]=cur
        elif v=="all_wrong":
            extra={i for i,(a,b) in enumerate(zip(concrete[f],cur)) if a!=b}
            check((t==e and not extra) or (t!=e and e in extra and len(extra)==2
                  and moved==wrong|{e}),"wrong empty exchange")
        else:
            check(t in moved and len(moved)==2 and len(moved & wrong)==1,"truth exchange")


def questions(root,files):
    panels=cs.load_panels(root/"manifests",PANELS,1,files)
    rows,expected=[],{}
    for panel in PANELS:
        for original in panels[panel]:
            items=gen.variants(original)
            verify(original,items)
            row=dict(original,panel=panel,items=items)
            rows.append(row)
            for v,f,q in items:
                expected[q["question_id"]]=(row,f+"__"+v,q)
    check(len(rows)==len({r["group_id"] for r in rows})==384 and len(expected)==3072,"Q2 coverage")
    for panel in PANELS:
        raw="".join(qid+"\n" for qid,(r,_,_) in expected.items() if r["panel"]==panel)
        check(sha256(raw.encode()).hexdigest()==QIDS[panel],"eight-question ledger")
    return rows,expected


def implementation(path):
    code=ast.parse(path.read_text())
    funcs=[ast.dump(n) for n in code.body if getattr(n,"name","") in ("key","orders","render","variants")]
    check(len(funcs)==4,"variant generator")
    return sha256("".join(funcs).encode()).hexdigest()


def validate_job(d,c,job,result,locks):
    root=d.parents[1]
    init=Path(job["init"])
    check(all(c[k]==v for k,v in job.items()) and c["taps"]==c["ref_k"]==[16] and c["slots"]==[0]
          and (c["start"],c["stop"],c["stride"],c["side"])==(0,None,1,448)
          and list(c["manifests"].items())==[(str(root/"manifests"/(p+".jsonl")),cs.LOCK[p]) for p in PANELS]
          and not any(c.get(k) for k in ("feature","mass_base","bridge","spatial","scan_order","pool",
                                          "exchange_labels","pixel_mirror","resolution","math_lm")),
          "Q2 protocol")
    check(result["complete"] and result["processed"]==result["layouts"]==384 and result["predictions"]==3072
          and result["panels"]==dict(dev1=1536,dev2=1536),"Q2 result coverage")
    model=cs.model_lock(c,result)
    shared={k:v for k,v in model.items() if k not in ("weights","init_sha256")}
    cs.stable(locks["common"],"host",shared,"protocol")
    src=Path(c["source_dir"])
    archive=cs.read(src/"sha256.json")
    for m in ("host","worker","learn","distractors","routes"):
        f="lt/"+m+".py"
        check(cs.digest(src/f)==archive[f],"worker source")
        cs.stable(locks["code"],f,archive[f],"worker code")
    check(implementation(src/"lt/distractors.py")==implementation(Path(gen.__file__)),"generator drift")
    train,prior,info=receipt(init.parent,"train")
    check(init.parent.name in c["parents"] and train["arch"]=="m512"
          and prior[init.name]["sha256"]==model["init_sha256"]
          and prior["stdout.log"]["sha256"]==cs.digest(init.parent/"stdout.log"),"training source")
    saved=[json.loads(line) for line in (init.parent/"stdout.log").read_text().splitlines()
           if line.startswith('{"saved":') and init.name in line]
    check(saved and all(r["model"]==model["weights"] and r["sha256"]==model["init_sha256"] for r in saved),
          "checkpoint state versus loaded weights")
    return dict(protocol=model,training=info,checkpoint=str(init))


def validate_run(d,c,rows,expected,tok,locks,files):
    arms=load_predictions([d/"pred.jsonl"],expected,files)
    name=c["adapter"]
    check(set(arms)=={(name,"wide")},"unexpected arm")
    pred=arms[name,"wide"]
    check(list(pred)==list(expected),"B1 question order")
    count=0
    with gzip.open(d/"layouts.jsonl.gz") as traces:
        for i,r in enumerate(rows):
            t=json.loads(next(traces),object_pairs_hook=unique_keys)
            ref,q=t["slots"]
            vid=r["view_id"]
            check((t["id"],t["view_id"],t["route"])==(i,vid,"wide") and
                  len(ref["idx"])==16 and ref["meta"]["name"]=="pool" and ref["meta"]["grid"]==[4,4]
                  and len(q["idx"])==64 and q["meta"]["name"]=="wide" and
                  q["sources"]==[[n] for n in q["idx"]] and
                  all(len(bytes.fromhex(x["feature_sha256"]))==32 and "extra_sha256" not in x
                      and "adapted_sha256" not in x for x in t["slots"]),"layout")
            cs.stable(locks["image"],vid,t,"same raw input or positions")
            cs.stable(locks["ref"],r["support_view_ids"][0],ref,"reference")
            seen={}
            for (v,f,question),position in zip(r["items"],t["positions"],strict=True):
                p=pred[question["question_id"]]
                order=[question["option_ids"][l] for l in question["letters"]]
                offsets=fo.tokens(tok,question["prompt"],1)
                check(p["layout_id"]==i and p["run_id"]==d.name and p["object_id"]==r["object_id"]
                      and p["option_order"]==order and (p["kq"],p["kr"],p["kextra"])==(64,[16],0)
                      and fo.positions(offsets,t["slots"],16)==(position,p["length"])
                      and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"],"B1 input or token")
                if p["pred"] in question["letters"]:
                    check(p["logits"][question["letters"].index(p["pred"])]==max(p["logits"]),"greedy conflict")
                cs.stable(seen,f,position,"positions across variants")
                if r["visibility"]!="visible" and v in ("concrete","all_wrong"):
                    cs.stable(seen,("duplicate",f),(question["prompt"],p["first_id"],p["logits"]),
                              "negative repeated request")
                    count+=int(v=="all_wrong")
        check(not traces.read() and count==384,"extra layout or missing repeats")
    with (d/"pred.jsonl").open("rb") as stream:
        for panel in PANELS:
            h=sha256()
            for _ in range(1536):
                h.update(next(stream))
            check(h.hexdigest()==cs.digest(d/f"panel-{panel}.jsonl"),"panel split")
    return pred


def collect(root,dirs):
    from tokenizers import Tokenizer
    check(cs.digest(PLAN)==PLAN_HASH,"Q2 plan changed")
    spec=cs.read(PLAN)
    jobs={j["label"]:{**spec["common"],**j} for j in spec["jobs"]}
    files,runs,locks,arms=[],[],defaultdict(dict),{}
    rows,expected=questions(root,files)
    sha=cs.digest(fo.TOKENIZER)
    check(sha==cs.read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],"tokenizer")
    tok=Tokenizer.from_file(str(fo.TOKENIZER))
    for d in dirs:
        check(d.parent==root/"runs","Q2 run path")
        c,ledger,info=receipt(d,"eval")
        hashes={f:cs.digest(d/f) for f in ("request.json","result.json","exit.json","layouts.jsonl.gz",
                                          "pred.jsonl","panel-dev1.jsonl","panel-dev2.jsonl")}
        check(all(ledger[f]["sha256"]==h for f,h in hashes.items()) and
              cs.read(d/"request.json")["config_sha256"]==info["config"],"evidence changed")
        check(c["label"] in jobs,"unexpected Q2 label")
        protocol=validate_job(d,c,jobs.pop(c["label"]),cs.read(d/"result.json"),locks)
        arms[c["label"][3:]]=validate_run(d,c,rows,expected,tok,locks,files)
        runs.append(dict(**info,**protocol,hashes=hashes,source=c["source_hash"]))
    check(not jobs and len(arms)==8,"missing Q2 arms")
    return rows,arms,dict(files=files,runs=runs,tokenizer=sha,worker=locks["code"])


def response(q,p):
    z=dict(zip(p["option_order"],p["logits"],strict=True))
    first=q["option_ids"].get(p["pred"])
    truth=q["semantic_answer"]
    concrete={s:v for s,v in z.items() if s!=NONE}
    top=max(concrete,key=concrete.get)
    n=sum(x==concrete[top] for x in concrete.values())
    forced=truth!=NONE
    values=dict(actual=first==truth,all_tie=sum(v==max(z.values()) for v in z.values())>1,alarm=first not in (None,NONE),invalid=first is None,
                margin=z[truth]-max(v for s,v in z.items() if s!=truth),
                alarm_margin=concrete[top]-z[NONE])
    if forced:
        gap=z[truth]-max(v for s,v in concrete.items() if s!=truth)
        values.update(specific=top==truth,unique=gap>0,credit=(gap>=0)/n,tie=n>1,specific_margin=gap)
    return values,dict(first=first or "",letter=p["pred"] if first else "",top=top,
                       top_letter=q["letters"][p["option_order"].index(top)],untied=n==1)


def observations(rows,arms):
    data=defaultdict(list)
    for r in rows:
        for name,arm in arms.items():
            for v,f,q in r["items"]:
                stats,answers=response(q,arm[q["question_id"]])
                for k,x in {**stats,**answers}.items():
                    data[f,name,v,k].append(x)
    # Keep numerical columns aligned across negative and positive rows using a placeholder
    # only for metrics that are never emitted on negatives.
    visible=np.array([r["visibility"]=="visible" for r in rows])
    out={}
    for key,values in data.items():
        a=np.asarray(values)
        if len(a)!=len(rows):
            check(len(a)==visible.sum(),"attribute denominator")
            a=np.zeros(len(rows))
            a[visible]=values
        out[key]=a
    for name in arms:
        for v in VERSIONS:
            for k in ("actual","specific","unique","credit"):
                out["type_loc",name,v,k]=out["type",name,v,k]*out["loc",name,v,k]
    return out


def switches(get):
    x,y=get("first")
    same,other=get("letter")
    ok=(x!="")&(y!="")
    a,b=get("top")
    c,d=get("top_letter")
    left,right=get("untied")
    return dict(semantic_flip=ok&(x!=y),letter_kept=ok&(same==other),specific_flip=a!=b,
                specific_letter_kept=c==d,both_untied=left&right,unique_flip=left&right&(a!=b))


def training(base,target,prior_base,prior_target,binary):
    delta=target-base
    prior=prior_target-prior_base
    out=dict(base=base,target=target,delta=delta,original_delta=prior,interaction=delta-prior)
    if binary:
        out.update(up=delta>0,down=delta<0,original_up=prior>0,original_down=prior<0,
                   up_still_right=(prior>0)&(target==1),up_still_gain=(prior>0)&(delta>0),
                   down_still_loss=(prior<0)&(delta<0))
    return out


def tables(rows,arms,draws,seed):
    data=observations(rows,arms)
    results=defaultdict(list)
    for panel in (*PANELS,"pooled"):
        for state in ("visible","normal","invisible"):
            ix=[i for i,r in enumerate(rows) if (panel=="pooled" or r["panel"]==panel)
                and r["visibility"]==state]
            groups=[rows[i]["category"] for i in ix]
            if not groups:
                continue
            for field in (*FIELDS,"type_loc"):
                joint=field=="type_loc"
                if joint and state!="visible":
                    continue
                metrics=["actual"]
                if not joint:
                    metrics.extend(["alarm","invalid","all_tie","margin","alarm_margin"])
                if state=="visible":
                    metrics.extend(["specific","unique","credit"])
                    if not joint:
                        metrics.extend(["tie","specific_margin"])
                meta=dict(panel=panel,state=state,field=field,n=len(ix),products=len(set(groups)))
                obs={(a,v,k):np.asarray(data[field,a,v,k][ix],float) for a in arms
                     for v in VERSIONS for k in metrics}
                cube=np.column_stack(list(obs.values()))
                # One product draw per replicate, common to every model, perturbation and interaction.
                reps=bootstrap(cube,groups,draws,seed)
                rep={k:reps[:,j] for j,k in enumerate(obs)} if reps is not None else {}
                intervals={}
                requests={}
                def add(table,ident,values,contrasts):
                    record=dict(**meta,**ident)
                    for k,v in values.items():
                        record[k]=float(v.mean()) if v.dtype!=bool else int(v.sum())
                    for k,terms in contrasts.items():
                        record[k+"_lo"]=record[k+"_hi"]=None
                        if rep:
                            requests[len(requests)]=sum(w*rep[idx] for idx,w in terms)
                            intervals[len(intervals)]=record,k
                    results[table].append(record)
                for a in arms:
                    for v in VERSIONS:
                        for k in metrics:
                            idx=(a,v,k)
                            x=obs[idx]
                            add("arm",dict(arm=a,version=v,metric=k),dict(value=x),dict(value=[(idx,1)]))
                    for source,dest in (("original","concrete"),("original","all_wrong"),
                                        ("original","swap"),("concrete","all_wrong")):
                        ident=dict(arm=a,source=source,version=dest)
                        if not joint:
                            shifts=switches(lambda k:tuple(data[field,a,v,k][ix] for v in (source,dest)))
                            for k,v in shifts.items():
                                results["flips"].append(dict(**meta,**ident,metric=k,count=int(v.sum())))
                        for k in metrics:
                            x,y=(a,source,k),(a,dest,k)
                            diff=obs[y]-obs[x]
                            add("menu",dict(**ident,metric=k),
                                dict(before=obs[x],after=obs[y],delta=diff,up=diff>0,down=diff<0),
                                dict(delta=[(y,1),(x,-1)]))
                for target,base in CONTRASTS:
                    for v in VERSIONS:
                        for k in metrics:
                            x,y,b,t=(base,v,k),(target,v,k),(base,"original",k),(target,"original",k)
                            vals=training(obs[x],obs[y],obs[b],obs[t],k in
                                          ("actual","alarm","unique","specific","tie","invalid","all_tie"))
                            add("training",dict(arm=target,base_arm=base,version=v,metric=k),vals,
                                dict(delta=[(y,1),(x,-1)],interaction=[(y,1),(x,-1),(t,-1),(b,1)]))
                if requests:
                    bounds=np.percentile(np.column_stack(list(requests.values())),[2.5,97.5],axis=0)
                    for (record,k),lo,hi in zip(intervals.values(),*bounds,strict=True):
                        record[k+"_lo"],record[k+"_hi"]=lo,hi
    return results


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",type=Path,nargs=8,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    args=cli.parse_args(argv)
    root=Path(os.environ["LT_ROOT"]).resolve()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=4
          and args.bootstrap>0 and args.seed>=0,"CPU only up to four cores")
    check(args.out.parent.resolve()==root/"scores" and args.out.name.startswith("distractor-audit-")
          and not args.out.exists(),"expected new distractor-audit-* output")
    rows,arms,meta=collect(root,args.runs)
    output=tables(rows,arms,args.bootstrap,args.seed)
    args.out.mkdir()
    hashes={}
    for name,table in output.items():
        path=args.out/(name+".csv")
        with path.open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in table for k in r)),lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        hashes[path.name]=cs.digest(path)
    summary=dict(**meta,plan=PLAN_HASH,qids=QIDS,outputs=hashes,panels=PANELS,arms=list(arms),
                 contrasts=CONTRASTS,bootstrap=args.bootstrap,seed=args.seed,numpy=np.__version__,python=sys.version,
                 code={k:cs.digest(EXP/"lt"/(k+".py")) for k in ("distractor_audit","distractors","swap_brief",
                       "score","score_io","control_score","field_order")},
                 command=[sys.executable,"-m","lt.distractor_audit",*(sys.argv[1:] if argv is None else argv)])
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(args.out,cs.digest(args.out/"summary.json"))


if __name__=="__main__":
    main()
