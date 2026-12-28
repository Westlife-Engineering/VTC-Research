"""R4. Reinsert selected text into the one-slot control and audit both historical endpoints."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import reference_format_audit as fmt
from . import reference_score as rs
from .control_score import digest, load_panels, read, stable
from .field_order import TOKENIZER
from .score import bootstrap, interval, slices, specific
from .score_io import check, FIELDS, NONE

PLAN = fmt.EXP/"configs/r4.json"
SHA = "e8068d55a8d31adf6fdda355a0cecb315951055d0c32e450714b23f931864dfd"
OLD = {"R3-m512-fine":"20261227T232732Z-gpu41-70fc13f4a45448acb5b205fb3c4e85f1",
       "R3-e1_map-fine":"20261227T232733Z-gpu41-31f14c7cdf4b49429e4844885d03c29d"}
POLICIES = ("one","headgap","number","space","open","tags","words","two")


@lru_cache(maxsize=8192)
def skeleton(tok, prompt, count):
    """Expand only retained image spans in an independently encoded chat template."""
    image = "<|vision_start|><|image_pad|><|vision_end|>"
    labels = ["Normal reference"] if count==1 else ["Normal reference 1","Normal reference 2"]
    text = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"+
            "\n".join(s+":\n"+image for s in labels)+"\nInspection image:\n"+image+"\n"+
            prompt+"<|im_end|>\n<|im_start|>assistant\n")
    ids, spans = [], []
    for i in tok.encode(text, add_special_tokens=False).ids:
        if i==151655:
            k = 16//count if len(spans)<count else 64
            spans.append([len(ids),len(ids)+k])
            ids.extend([i]*k)
        else:
            ids.append(i)
    check(len(spans)==count+1,"image placeholder count")
    return ids, spans


@lru_cache(maxsize=8192)
def insertion(tok,prompt,policy):
    """Assemble expected IDs from one slot. No dependency on lt.bridge or its deletion list."""
    check(policy in POLICIES, "unknown bridge")
    one, ((a,b),(q,e)) = skeleton(tok,prompt,1)
    two, ((a2,b2),(c2,d2),(q2,e2)) = skeleton(tok,prompt,2)
    lead = two[a2-4:a2-2]
    bridge = two[b2:c2]
    check(a2==a+2 and q2==q+10 and e2==e+10 and d2==b+10 and lead==[220,16]
          and bridge==[151653,198,12206,5785,220,17,510,151652], "tokenizer drift")
    add_number = policy not in ("one","headgap","space")
    first = lead if add_number else []
    keep = {"tags":[0,7], "words":list(range(1,7)), "two":list(range(8))}.get(policy,[])
    mid = [bridge[j] for j in keep]
    split = a+8
    ids = one[:a-2]+first+one[a-2:split]+mid+one[split:]
    deleted = ([] if first else [a2-4,a2-3])+[b2+j for j in range(8) if j not in keep]
    check(ids == [v for i,v in enumerate(two) if i not in deleted], "retained token sequence")
    front = 0 if policy=="one" else 2
    gap = 0 if policy in ("one","headgap","number") else 24
    s = a+len(first)
    extra = len(first)+len(mid)
    return dict(policy=policy, deleted=deleted, reference_spans=[[s,s+8],[s+8+len(mid),s+16+len(mid)]],
                query_span=[q+extra,e+extra], shift_vs_one=front+gap, added_vs_one=extra), ids, keep


def reconstruct(tok,prompt,policy,slots):
    meta, ids, keep = insertion(tok,prompt,policy)
    ref = [i for s in slots[:-1] for i in s["idx"]]
    q = slots[-1]["idx"]
    check(len(ref)==16 and len(q)==64,"visual budget")
    one, ((a,b),(u,v)) = skeleton(tok,prompt,1)
    coord = np.tile(np.arange(len(one)),(3,1))
    coord[:,v:] -= 48  # 64 selected query tokens advance the native chart by 16
    for start, positions in ((a,ref),(u,q)):
        n = np.asarray(positions)
        coord[:,start:start+len(n)] = np.stack((n*0,n//16,n%16))+start
    head = meta["reference_spans"][0][0]-a
    shift = meta["shift_vs_one"]
    parts = [coord[:,:a-2], coord[:,a-2:a-2+head], coord[:,a-2:a+8]+min(shift,2),
             np.tile(a+18+np.array(keep,dtype=int),(3,1)), coord[:,a+8:]+shift]
    pos = np.concatenate(parts,axis=1).astype("<i8")
    check(pos.shape==(3,len(ids)), "position length")
    return sha256(pos.tobytes()).hexdigest(),len(ids),meta


def verify_meta(meta,expected,ref_hash,q,lock,key):
    check(set(meta) == set(expected)|{"reference_sha256","query_sha256"}, "bridge metadata schema")
    rs.expect(meta,"retained text and mapped spans",**expected,reference_sha256=ref_hash)
    check(len(bytes.fromhex(meta["query_sha256"]))==32 and
          q.get("adapted_sha256",meta["query_sha256"])==meta["query_sha256"], "mapped query digest")
    stable(lock,key,meta["query_sha256"],"post-adapter query")


def jobs(root,paths):
    check(digest(PLAN)==SHA,"R4 configuration")
    plan=read(PLAN)
    required={j["label"]:{**plan["common"],**j} for j in plan["jobs"]}
    found,protocol,code={}, {}, {}
    for d in [*(root/"runs"/i for i in OLD.values()),*paths]:
        c,run=fmt.registered(root,d)
        label=c["label"]
        check(label not in found,"duplicate label")
        if label in OLD:
            check(d.name==OLD[label],"R3 endpoint")
        else:
            check(label in required and all(c[k]==v for k,v in required[label].items() if k!="parents"),
                  "R4 grid changed")
            src=Path(c["source_dir"])
            check(digest(src/"configs/r4.json")==SHA,"snapshot configuration")
            for name in ("lt/learn.py","lt/bridge.py","lt/host.py"):
                h=digest(src/name)
                check(read(src/"sha256.json")[name]==h,"worker source")
                stable(code,name,h,"worker change")
        stable(protocol,c["adapter"],run["protocol"],"weight or model mismatch")
        found[label]=d,c,run
    check(found.keys()==(OLD.keys()|required.keys()),"missing jobs")
    return found


def collect(root,paths):
    todo=jobs(root,paths)
    files=[]
    panels=load_panels(root/"manifests",fmt.DEVS,1,files)
    rows=[r for part in panels.values() for r in part]
    check(len(rows)==len({r["group_id"] for r in rows})==384,"coverage")
    check(digest(TOKENIZER)==rs.TOKENIZER,"tokenizer")
    tok=Tokenizer.from_file(str(TOKENIZER))
    vocab=tok.get_vocab_size()
    locks,answers=defaultdict(dict),defaultdict(dict)
    formats={}
    for label,(d,c,_) in todo.items():
        old,ad=label in OLD,c["adapter"]
        with gzip.open(d/"layouts.jsonl.gz") as f, (d/"pred.jsonl").open("rb") as stream:
            for i,row in enumerate(rows):
                for j,route in enumerate(c["routes"]):
                    t=rs.parse(next(f))
                    vid=row["view_id"]
                    rs.expect(t,label,id=i*len(c["routes"])+j,view_id=vid,route=route)
                    preds=[rs.parse(next(stream)) for _ in FIELDS]
                    if old and route.startswith("format_global_"):
                        continue
                    count=int(route[-1]) if old else 2
                    native="format_wide_fine_"+str(count)
                    policy=("one" if count==1 else "two") if old else route.removeprefix("bridge_")
                    check(route==(native if old else "bridge_"+policy),"route")
                    fmt.layout(root,row,dict(t,route=native),ad,("wide","fine",count),False,locks)
                    dest=answers[ad,("r3_" if old else "")+policy]
                    meta=[None]*4 if old else t["bridge"]
                    for field,p,sig,m in zip(FIELDS,preds,t["positions"],meta,strict=True):
                        q=row["questions"][field]
                        qid,prompt=q["question_id"],q["prompt"]
                        if old:
                            expected,length=rs.position(rs.sequence(tok,prompt,count),t["slots"])
                        else:
                            expected,length,want=reconstruct(tok,prompt,policy,t["slots"])
                            ref=locks["ordered"][row["support_view_ids"][0],"fine"][0]
                            verify_meta(m,want,ref,t["slots"][-1],locks["project"],(ad,vid))
                            check(p["slot_kr"]==[8,8] and all(type(n) is int for n in p["slot_kr"]),
                                  "raw support segments")
                            stable(formats,policy,want,"layout prefix")
                        check(expected==sig,"M-RoPE")
                        fmt.check_prediction(p,row,field,ad,route,d.name,t,length,count,False,tok,vocab)
                        stable(locks["pos"],(qid,policy),(sig,length),"weights or R3 positions differ")
                        check(qid not in dest,"duplicate prediction")
                        dest[qid]=dict(first=p["first_id"],pred=p["pred"],logits=p["logits"])
            check(not f.read() and not stream.read(),"trailing data")
    check(answers.keys()=={(a,s) for a in fmt.ADAPTERS for s in (*POLICIES,"r3_one","r3_two")}
          and all(len(v)==1536 for v in answers.values()),"arm coverage")
    return panels,answers,[formats[s] for s in POLICIES],dict(
        runs=[r for d,c,r in todo.values()],manifests=files,query_checks=len(locks["project"]),
        reference_views=len(locks["ordered"]),positions=len(locks["pos"]))


def replay(rows,answers,report):
    for ad in fmt.ADAPTERS:
        for policy in ("one","two"):
            for field in FIELDS:
                info=dict(adapter=ad,policy=policy,field=field)
                first=logits=0
                largest=0
                for r in rows:
                    qid=r["questions"][field]["question_id"]
                    a,b=[answers[ad,s][qid] for s in ("r3_"+policy,policy)]
                    err=max(abs(x-y) for x,y in zip(a["logits"],b["logits"],strict=True))
                    first+=a["first"]!=b["first"]
                    logits+=err!=0
                    largest=max(largest,err)
                    if err or a["first"]!=b["first"]:
                        report["mismatch"].append(dict(**info,question_id=qid,r3=a,r4=b))
                report["replay"].append(dict(**info,n=len(rows),first_changed=first,
                                             logits_changed=logits,max_abs=largest))


# Effects are evaluated as (after - before) - (other_after - other_before).
PAIRS={
    "total":("one","two"), "coordinates":("one","space"), "head_gap":("one","headgap"),
    "number":("headgap","number"), "number_after_space":("space","open"),
    "space":("headgap","space"), "space_after_number":("number","open"),
    "tags":("open","tags"), "tags_after_words":("words","two"),
    "words":("open","words"), "words_after_tags":("tags","two")}
INTERACTIONS={"number_x_space":("number_after_space","number"),
              "tags_x_words":("tags_after_words","tags")}
TERMS=("head_gap","number","space","number_x_space","tags","words","tags_x_words")


def effects(values):
    deltas={k:values[b]-values[a] for k,(a,b) in PAIRS.items()}
    for k,(a,b) in INTERACTIONS.items():
        deltas[k]=deltas[a]-deltas[b]
    check(np.allclose(sum(deltas[k] for k in TERMS),deltas["total"],rtol=0,atol=1e-9),"decomposition")
    return deltas


def observation(row,arm):
    v,l=[row["questions"][field] for field in ("vis","loc")]
    a,b=[arm[q["question_id"]] for q in (v,l)]
    vis=v["option_ids"].get(a["pred"],"invalid")
    loc=l["option_ids"].get(b["pred"],"invalid")
    yes=dict(zip([v["option_ids"][c] for c in v["letters"]],a["logits"],strict=True))
    quad=dict(zip([l["option_ids"][c] for c in l["letters"]],b["logits"],strict=True))
    none=quad.pop(NONE)
    ok=b["pred"]==l["answer"]
    valid=loc not in (NONE,"invalid")
    metrics=dict(vis_correct=a["pred"]==v["answer"],vis_alarm=vis=="Yes",vis_margin=yes["Yes"]-yes["No"],
                 loc_correct=ok,loc_answer=valid,loc_wrong_quadrant=valid and not ok,loc_empty=loc==NONE,
                 loc_margin=max(quad.values())-none)
    if row["visibility"]=="visible":
        forced=specific(l,b["logits"])["specific_top1"]
        metrics.update(loc_forced=forced,loc_suppressed=forced and not valid,
                       loc_truth_margin=quad[l["semantic_answer"]]-max(x for c,x in quad.items()
                                                                       if c!=l["semantic_answer"]))
    return metrics, (vis,loc)


def contrast(rows,answers,ad,context,report,draws,seed):
    groups=[r["category"] for r in rows]
    info=dict(adapter=ad,**context,n=len(rows),products=len(set(groups)))
    values,states={},{}
    for policy in POLICIES:
        obs=[observation(r,answers[ad,policy]) for r in rows]
        fields=list(obs[0][0])
        values[policy]=np.asarray([list(x.values()) for x,_ in obs],float)
        states[policy]=[y for _,y in obs]
    for effect,delta in effects(values).items():
        before=after=""
        if effect in PAIRS:
            before,after=PAIRS[effect]
            for i,field in enumerate(("vis","loc")):
                counts=Counter()
                for r,x,y in zip(rows,states[before],states[after],strict=True):
                    def status(z):
                        if field=="vis" or z in ("invalid",NONE):
                            return z
                        return "correct" if z==r["questions"][field]["semantic_answer"] else "wrong"
                    counts[status(x[i]),status(y[i]),x[i]!=y[i]]+=1
                for (src,dst,changed),count in counts.items():
                    report["moves"].append(dict(**info,effect=effect,field=field,src=src,dst=dst,
                                                changed=changed,count=count))
        rep=bootstrap(delta,groups,draws,seed)
        for j,key in enumerate(fields):
            z=delta[:,j]
            report["paired"].append(dict(**info,effect=effect,metric=key,
                before=before,after=after,
                before_mean=values[before][:,j].mean() if before else None,
                after_mean=values[after][:,j].mean() if after else None,
                up=int(sum(z>0)),down=int(sum(z<0)),delta=z.mean(),
                **interval(None if rep is None else rep[:,j])))


def tables(panels,answers,draws,seed):
    report=defaultdict(list)
    pooled=[r for part in panels.values() for r in part]
    replay(pooled,answers,report)
    for ad in fmt.ADAPTERS:
        for name,part in [*panels.items(),("pooled",pooled)]:
            for subset in ("visible","normal","invisible","tiny"):
                rows=[r for r in part if subset in slices(r)]
                if rows:
                    contrast(rows,answers,ad,dict(panel=name,subset=subset),report,draws,seed)
    return report


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",nargs="+",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a=cli.parse_args()
    root=Path(os.environ["LT_ROOT"])
    check(a.out.resolve().parent==(root/"scores").resolve() and a.out.name.startswith("bridge-audit-")
          and a.bootstrap>0 and a.seed>=0 and os.environ.get("CUDA_VISIBLE_DEVICES")==""
          and all(p.is_absolute() and p.resolve().parent==(root/"runs").resolve() for p in a.runs),
          "audit settings")
    panels,answers,formats,meta=collect(root,a.runs)
    report=tables(panels,answers,a.bootstrap,a.seed)
    report["formats"]=formats
    exact=not report.get("mismatch")
    a.out.mkdir(exist_ok=True)
    hashes={}
    for name,rows in report.items():
        path=a.out/(name+".csv")
        with path.open("x",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        hashes[path.name]=digest(path)
    src={f:digest(Path(__file__).with_name(f+".py")) for f in ("bridge_audit","reference_format_audit",
         "reference_score","control_score","field_order","score","score_io")}
    summary=dict(**meta,source=src,command=sys.argv,outputs=hashes,groups=384,config=SHA,bootstrap=a.bootstrap,
                 seed=a.seed,replay_exact=exact)
    with (a.out/"summary.json").open("x") as f:
        json.dump(summary,f,allow_nan=False,indent=2)
    print(hashes)
    check(exact,"R3 replay differs. See mismatch.csv")


if __name__=="__main__":
    main()
