"""K7. CPU reconstruction of non-core inputs and fixed-span depth interventions."""
import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
import os
from pathlib import Path
import sys

import numpy as np

from . import key_depth_audit as k4,depth_trace as dt
from .control_score import digest,read,stable,load_panels,run_predictions
from .host import tensor_hash
from .locks import ROOT
from .score_io import check,FIELDS
from .swap_brief import receipt

k1 = k4.k1
PLAN = k1.EXP/"configs/k7.json"
HISTORY = ROOT/"scores/key-depth-audit-20261228T050416Z-gpu41-77ba4d2a-fa3e-4f17-a02a-48a0fb5eb98c"
HISTORY_SHA = "4e6c674a19ef992877fa48e137c72c931beeda908e42ed6c21d7c79a1d21213a"
DEPTH = ("core4","open4","early4","late4")
CONTENT = ("original","normal","permute")


def history():
    check(digest(HISTORY/"summary.json")==HISTORY_SHA,"K4 summary")
    old = read(HISTORY/"summary.json")
    check(old["groups"]==384 and old["k"]==64 and old["ref_k"]==16 and
          all(digest(HISTORY/f)==h for f,h in old["outputs"].items()) and
          all(digest(k1.EXP/"lt"/(m+".py"))==h for m,h in old["source"].items()) and
          old["operators"]["lt/key_depth.py"]==dt.SOURCES["key_depth"],"K4 audit drift")
    labels = {f"K4-{w}-{b}":(w,b) for w in k1.WEIGHTS for b in k1.ROUTES}
    jobs = {}
    for run in old["k4"]:
        w,b = labels.pop(run["label"])
        d = ROOT/"runs"/run["run"]
        c,res,ledger = dt.receipt(ROOT,d,depth=True)
        _,_,proof = receipt(d,"eval")
        check(all(run[k]==v for k,v in proof.items()) and
              c["key_depth"]==b and c["adapter"]=="k4_"+w and c["panels"]==list(k1.DEVS)
              and len(c["routes"])==6 and set(c["routes"])=={b+"__"+m for m in k4.MODES}
              and run["trace"]["depth_sha256"]==ledger["depth.jsonl"]["sha256"]
              and run["trace"]["calls"]==384*6*28 and res["processed"]==384,"K4 identity")
        jobs[w,b] = d,c,run
    check(not labels,"incomplete K4")
    return jobs


def traces(d,c,rows,panels,files):
    """Source indices may differ from their positions. Validate the two independently."""
    tok = dt.tokenizer()
    audit = run_predictions(d,panels,1,set(),{}, {},files)
    audit["request_panels"] = c["panels"]
    route = c["key_depth"]
    matrix = defaultdict(dict)
    layouts = {}
    check(audit["batches"]==[4],"B4 only")
    with gzip.open(d/"layouts.jsonl.gz") as f,(d/"pred.jsonl").open("rb") as g,(d/"depth.jsonl").open("rb") as h:
        for i,row in enumerate(rows):
            vid = row["view_id"]
            trace = dt.parse(next(h))
            qids = [row["questions"][field]["question_id"] for field in FIELDS]
            check(trace["view_id"]==vid and trace["questions"]==qids,"depth order")
            offsets = [k1.fo.tokens(tok,row["questions"][field]["prompt"],1) for field in FIELDS]
            start, = set(z[1]+15 for z in offsets)
            for j,(name,record) in enumerate(zip(c["routes"],trace["records"],strict=True)):
                arm = name.split("__")[1]
                t = dt.parse(next(f))
                check(t["route"]==name==route+"__"+arm and t["id"]==i*len(c["routes"])+j
                      and t["view_id"]==vid,"layout request")
                answers = [dt.parse(next(g)) for _ in FIELDS]
                lengths = [p["length"] for p in answers]
                for p,qid,offset,pos in zip(answers,qids,offsets,t["positions"],strict=True):
                    check(p["question_id"]==qid and p["layout_id"]==t["id"] and p["route"]==name
                          and p["adapter"]==c["adapter"] and p["run_id"]==d.name and qid not in matrix[arm]
                          and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"]
                          and k1.fo.positions(offset,t["slots"],16)==(pos,p["length"]),"K7 request or positions")
                    matrix[arm][qid] = p
                q = t["slots"][1]
                core = q["meta"]["key_depth"]["core"]
                check(len(core)==len(set(core))==16 and core==sorted(core) and set(core)<set(q["idx"]),"core")
                dt.verify_record(record,arm,t["slots"],core,start,lengths)
                layouts[vid,arm] = t,record
        check(not f.read() and not g.read() and not h.read(),"trailing records")
    return matrix,layouts,audit


def originals():
    parents = history()
    files,locks = [],defaultdict(dict)
    panels = load_panels(ROOT/"manifests",k1.DEVS,1,files)
    rows = sum(panels.values(),[])
    check(len(rows)==len({r["group_id"] for r in rows})==384,"workpiece coverage")
    data = {}
    for (w,b),(d,c,run) in parents.items():
        matrix,layouts,audit = traces(d,c,rows,panels,files)
        check(audit==run["record"],"K4 prediction or input digest")
        for (vid,arm),(t,record) in layouts.items():
            if arm not in DEPTH:
                continue
            old = layouts[vid,"core4"][0]
            ref,q = old["slots"]
            core = q["meta"]["key_depth"]["core"]
            check(q["idx"]==sorted(set(q["idx"])) and len(q["idx"])==64 and
                  q["sources"]==[[j] for j in q["idx"]] and q["meta"]["name"]==b
                  and t==dict(old,id=t["id"],route=t["route"],slots=[ref,dict(q,
                        meta=dict(q["meta"],key_depth=k4.policy(arm,core)))]),"K4 endpoint layout")
            stable(locks["base"],(b,vid),old["slots"],"K4 same input across training")
        data[w,b,"original"] = matrix,layouts
    return panels,rows,parents,data,files

PLAN_SHA = "1828012ecf8350f95d0409e07043962394f6e28e1f01e4070a4d504355c75785"
OPERATOR_SHA = "3370c61947f27d3699b84c8c10d85ff1bcf7475a0b8d849c66675a2d9689225f"
# Successor of each sorted position in a single PCG64(20261228) cycle.
PERM = (4,45,37,6,5,17,44,13,20,22,34,15,24,8,9,29,0,7,16,28,2,32,21,11,
        1,35,3,33,25,40,18,36,42,10,26,30,27,31,43,41,14,38,39,47,46,19,23,12)


def plan():
    check(digest(PLAN)==PLAN_SHA,"K7 configuration changed")
    cfg = read(PLAN)
    expected = {f"K7-{w}-{b}-{m}":(w,b,m)
                for w in k1.WEIGHTS for b in k1.ROUTES for m in CONTENT[1:]}
    targets = {}
    for j in cfg["jobs"]:
        label = j["label"]
        w,b,m = expected.pop(label)
        check(j["adapter"]==f"k7_{w}_{m}" and j["content_weight"]==w and j["key_depth"]==b
              and j["extra_content"]==m and j["routes"]==[b+"__"+a for a in DEPTH],"content job")
        targets[label] = (w,b,m,dict(cfg["common"],**j))
    check(not expected,"incomplete content plans")
    return targets


def reconstruct(q,z,normal,mode):
    """Take the raw 256-position features before any pooling or adaptation."""
    import torch
    idx = q["idx"]
    core = q["meta"]["key_depth"]["core"]
    extra = [i for i in idx if i not in core]
    check(mode in CONTENT[1:] and len(extra)==48 and len(core)==16
          and idx==sorted(set(idx)) and set(core)<set(idx) and core==sorted(set(core))
          and q["feature_sha256"]==tensor_hash(z[idx]),"original query or core")
    donor = extra if mode=="normal" else [extra[j] for j in PERM]
    source = "support0" if mode=="normal" else "query"
    lookup = dict(zip(extra,donor))
    origins = [lookup.get(i,i) for i in idx]
    new = torch.stack([normal[i] if mode=="normal" and i in lookup else z[lookup.get(i,i)] for i in idx])
    check(torch.equal(new[[idx.index(j) for j in core]],z[core]),"core bytes")
    meta = dict(mode=mode,core=core,extra=extra,donor_idx=donor,extra_source=source,original=q["feature_sha256"])
    return dict(feature_sha256=tensor_hash(new),sources=[[i] for i in origins]),meta


def donors(rows,data):
    from .routes_map_extract import load
    refs = lru_cache(maxsize=120)(load)
    expected,proof = {},[]
    for row in rows:
        vid = row["view_id"]
        query,qid,qh = load(vid,row["image_sha256"])
        ref,rid,rh = refs(row["support_view_ids"][0],row["support_sha256s"][0])
        for b in k1.ROUTES:
            t = data["wide",b,"original"][1][vid,"core4"][0]
            q = t["slots"][1]
            for m in CONTENT[1:]:
                restore,meta = reconstruct(q,query["z"],ref["z"],m)
                check(restore["feature_sha256"]!=q["feature_sha256"],"replacement was inert")
                expected[vid,b,m] = (restore,meta)
                # Noncore inputs after the last core have no causal path to eligible image keys.
                core,extra,donor = meta["core"],meta["extra"],meta["donor_idx"]
                reach = [sum(i<j for j in core) for i in extra]
                visible = {i for i,x in zip(extra,reach) if x}
                moved = sum(a in visible and d not in visible for a,d in zip(extra,donor))
                proof.append(dict(view=vid,route=b,content=m,query=qid,ref=rid,qsha=qh,rsha=rh,
                                  core_sha256=tensor_hash(query["z"][core]),original=meta["original"],
                                  actual=restore["feature_sha256"],reachable=len(visible),
                                  causal_pairs=sum(reach),formerly_hidden=moved))
    return expected,proof


def compare(original,edited,replacement):
    t,log = original
    u,changed = edited
    ref,q = t["slots"]
    values,meta = replacement
    expected = dict(q,**values,meta=dict(q["meta"],extra_content=meta))
    check(u==dict(t,id=u["id"],slots=[ref,expected]),"content, position, or reference mismatch")
    check(changed==dict(log,logits=changed["logits"]),"depth mask, span, or schedule changed")
    if log["arm"]=="core4":
        check(log==changed,"core4 full-vocabulary drift")


def collect(dirs):
    from . import extra_content
    check(digest(Path(extra_content.__file__))==OPERATOR_SHA,"operator changed")
    pending = plan()
    check(len(dirs)==len(pending),"eight new jobs required")
    panels,rows,parents,data,files = originals()
    expected,cache = donors(rows,data)
    sources,records,replay = {},[],[]
    for d in dirs:
        label = k4.k2.passed(ROOT,d)
        check(label in pending,"unknown or repeated evaluation")
        w,b,m,j = pending.pop(label)
        c = k1.protocol(ROOT,d,w,64,b)
        _,ledger,ev = receipt(d,"eval")
        extra_content.parent_config(c)
        parent,old,prior = parents[w,b]
        check(j["parents"]==[parent.name] and c["parents"]==[parent.name,Path(c["init"]).parent.name]
              and all(c[k]==v for k,v in j.items() if k!="parents")
              and all(c.get(k)==old.get(k) for k in ("env_hash","attention","precision","seed","init","init_sha256"))
              and ledger["depth.jsonl"]["sha256"]==digest(d/"depth.jsonl"),"K4 to K7 linkage")
        src = Path(c["source_dir"])
        index = read(src/"sha256.json")
        pins = dict(read(HISTORY/"summary.json")["operators"])
        pins.update({"configs/k7.json":PLAN_SHA,"lt/extra_content.py":OPERATOR_SHA,
                     "lt/key_share.py":dt.FULL_SHARE})
        check(digest(src/"sha256.json")==c["source_hash"],"snapshot digest")
        for key,h in pins.items():
            if key=="configs/k4.json":
                continue
            check(index[key]==digest(src/key) and (key in ("lt/learn.py","lt/worker.py") or index[key]==h),
                  "K7 operator "+key)
            stable(sources,key,index[key],"mixed K7 operator")
        matrix,layouts,run = traces(d,c,rows,panels,files)
        check(run["protocol"]==prior["record"]["protocol"],"K4/K7 model mismatch")
        before,baseline = data[w,b,"original"]
        for (vid,arm),edited in layouts.items():
            compare(baseline[vid,arm],edited,expected[vid,b,m])
        questions = k4.exact(before["core4"],matrix["core4"])
        for arm in DEPTH:
            changed = [p for key,p in matrix[arm].items() if p["first_id"]!=before[arm][key]["first_id"]]
            different = sum(p["logits"]!=before[arm][key]["logits"] for key,p in matrix[arm].items())
            full = sum(layouts[row["view_id"],arm][1]["logits"]!=baseline[row["view_id"],arm][1]["logits"]
                       for row in rows)
            replay.append(dict(train=w,route=b,content=m,arm=arm,questions=questions,changed_first=len(changed),
                               changed_candidates=different,batches=len(rows),changed_vocab_batches=full))
        data[w,b,m] = matrix,None
        records.append(dict(**ev,record=run,depth=ledger["depth.jsonl"]["sha256"],parent=parent.name))
    check(not pending and len(data)==12,"missing content cell")
    return panels,data,cache,replay,dict(runs=records,files=files,operators=sources,history=HISTORY_SHA)

CELLS = tuple((m,arm) for m in CONTENT for arm in DEPTH)


def contrasts(x):
    """Last axis follows CELLS. Always subtract the first endpoint from the second."""
    values = dict(zip(CELLS,np.moveaxis(x,-1,0),strict=True))
    deltas = {}
    for m in CONTENT:
        c,o,e,l = [values[m,a] for a in DEPTH]
        for name,pair in (("open_core",(c,o)),("early_late",(l,e)),("early_core",(c,e)),
                          ("late_core",(c,l)),("half_interaction",(e-c,o-l))):
            yield (m,"",name),pair
            deltas[m,name] = pair[1]-pair[0]
    for m,b in (("original","normal"),("original","permute"),("permute","normal")):
        for name in ("open_core","early_late","early_core","late_core"):
            yield (m,b,name),(deltas[b,name],deltas[m,name])


def effects(rows,by,draws,seed,info):
    data = [[k1.metrics(row,by[m][depth]) for m,depth in CELLS] for row in rows]
    def report(metrics,subset,x,reps,ii):
        samples = dict(contrasts(reps))
        changes = dict(contrasts(x)) if len(x)==len(ii) else {}
        for key,(a,b) in contrasts(x.mean(0)):
            before,after = samples[key]
            lo,hi = np.percentile(after-before,[2.5,97.5],axis=0)
            mode,base,name = key
            delta = changes[key][1]-changes[key][0] if changes else None
            for j,metric in enumerate(metrics):
                yield dict(**info,content=mode,minus=base,effect=name,subset=subset,metric=metric,n=len(ii),
                           products=len({rows[i]["category"] for i in ii}),before=a[j],after=b[j],
                           delta=b[j]-a[j],lo=lo[j],hi=hi[j],
                           up=None if delta is None else int((delta[:,j]>0).sum()),
                           down=None if delta is None else int((delta[:,j]<0).sum()))
    for state in ("visible","normal","invisible"):
        ii = [i for i,r in enumerate(rows) if r["visibility"]==state]
        metrics = ["vis_alarm","vis_score","loc_alarm","type_alarm","singles"]
        if state=="visible":
            metrics += ["loc_hit","loc_strict","loc_margin","loc_fractional","type_hit","type_strict"]
        x = np.array([[[v[k] for v in data[i]] for k in metrics] for i in ii],float)
        reps = k1.bootstrap(x.reshape(len(x),-1),[rows[i]["category"] for i in ii],draws,seed)
        yield from report(metrics,state,x,reps.reshape(draws,len(metrics),len(CELLS)),ii)
    scores = np.asarray([[v["vis_score"] for v in item] for item in data])
    for neg in ("normal","invisible","both"):
        ii = [i for i,r in enumerate(rows) if neg=="both" or r["visibility"] in ("visible",neg)]
        mean,reps = k1.auc_replicates(scores[ii],[rows[i]["visibility"]=="visible" for i in ii],
                                      [rows[i]["category"] for i in ii],draws,seed)
        yield from report(["AUROC"],"visible_vs_"+neg,mean[None,None,:],reps[:,None,:],ii)


def audit_old(table,draws,seed):
    import csv
    names = dict(open_core="inner4",early_late="early_minus_late",early_core="early_alone",
                 late_core="late_alone",half_interaction="half_interaction")
    def key(r,kind):
        return tuple(r[k] for k in ("train","route","panel","metric","subset"))+(kind,)
    with (HISTORY/"effects.csv").open() as src:
        archived = {key(r,r["effect"]):r for r in csv.DictReader(src) if r["effect"] in names.values()}
    columns = ["before","after","delta"]
    if (draws,seed)==(2000,20261228):
        columns.extend(("lo","hi"))
    count = 0
    for row in table:
        if row["content"]!="original" or row["minus"] or (row["subset"]=="visible" and
                                                         row["metric"] in ("loc_alarm","type_alarm")):
            continue
        other = archived[key(row,names[row["effect"]])]
        check(all(abs(row[k]-float(other[k]))<1e-12 for k in columns),"K4 effects replay")
        count += 1
    check(count==12*22*5,"replay scope")
    return count


def summarize(panels,data,draws,seed):
    table = []
    for w in k1.WEIGHTS:
        for b in k1.ROUTES:
            by = {m:data[w,b,m][0] for m in CONTENT}
            for panel,rows in {**panels,"pooled":sum(panels.values(),[])}.items():
                table.extend(effects(rows,by,draws,seed,dict(train=w,route=b,panel=panel)))
    primary = [r for r in table if r["panel"]=="pooled" and r["effect"] in ("early_late","open_core")
               and r["metric"] in ("loc_hit","loc_strict","singles","vis_alarm")
               and (r["metric"]=="vis_alarm" or r["subset"]=="visible")]
    return dict(effects=table,primary=primary)


def access_strata(rows,data,cache,draws,seed):
    """Post hoc: whether the permutation changes which features can reach any core token."""
    lookup = {(r["route"],r["view"]):r for r in cache if r["content"]=="permute"}
    for w in k1.WEIGHTS:
        for b in k1.ROUTES:
            parts = defaultdict(list)
            for row in rows:
                if row["visibility"]!="visible":
                    continue
                detail = lookup[b,row["view_id"]]
                moved = bool(detail["formerly_hidden"])
                scores = {(m,a):k1.metrics(row,data[w,b,m][0][a]) for m in ("original","permute") for a in DEPTH}
                for effect,l,r in (("open_core","core4","open4"),("early_late","late4","early4")):
                    for metric in ("loc_hit","loc_strict","singles"):
                        edges = [int(scores[m,r][metric])-int(scores[m,l][metric]) for m in ("original","permute")]
                        parts[moved,effect,metric].append((row["category"],edges))
            for (moved,effect,metric),vals in sorted(parts.items()):
                labels,edges = zip(*vals)
                matrix = np.array(edges,float)
                original,permuted = matrix.mean(0)
                reps = k1.bootstrap(matrix,labels,draws,seed)
                lo,hi = (None,None) if reps is None else np.percentile(reps[:,0]-reps[:,1],[2.5,97.5])
                yield dict(train=w,route=b,moved=moved,n=len(labels),products=len(set(labels)),effect=effect,
                           metric=metric,original=original,permute=permuted,delta=original-permuted,lo=lo,hi=hi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,nargs=8,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    a = parser.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(24,28))
          and a.out.parent.resolve()==ROOT/"scores" and not a.out.exists() and not a.out.is_symlink()
          and a.out.name.startswith("extra-content-audit-") and a.bootstrap>0 and a.seed>=0,"CPU or output scope")
    panels,data,cache,replay,meta = collect(a.runs)
    tables = summarize(panels,data,a.bootstrap,a.seed)
    tables["access"] = list(access_strata(sum(panels.values(),[]),data,cache,a.bootstrap,a.seed))
    verified = audit_old(tables["effects"],a.bootstrap,a.seed)
    k1.save(a.out,dict(**tables,cache=cache,replay=replay),
            dict(**meta,groups=384,script=digest(Path(__file__)),command=sys.argv,bootstrap=a.bootstrap,
                 seed=a.seed,arms=CELLS,prior_rows=verified,permutation=PERM))
    print(a.out,digest(a.out/"summary.json"))


if __name__=="__main__":
    main()
