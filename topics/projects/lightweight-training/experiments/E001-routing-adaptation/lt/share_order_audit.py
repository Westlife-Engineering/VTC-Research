"""K5. Verify single-question key shares and paired O5 visibility controls."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from . import control_score as cs, field_order as fo, share_order as spec, swap_score as o5
from .key_access_audit import policy, ROUTES, WEIGHTS
from .score import bootstrap
from .score_compare import auc_replicates
from .score_io import check, unique_keys
from .swap_brief import EXP, receipt

ORDERS = ("forward","reverse")
HASHES = {"lt/share_order.py":"d8c38a1e5d49eb6f715c5b8ed6a43600e436ce96fd6ac61a5fc7fdd385cb0023",
          "lt/key_share.py":"ad6bab7b0bde85e6dc61db8a7b3bf25678b6639088894726f914cf452810ad92",
          "lt/key_access.py":"b7917cacd215095cbb631db4302515288046a2e19569335e9405c670eebf299d"}
EPS = 3e-6
PLANS = {"k5-smoke":"a281aebd52ecc22b221411737b13ffe1db5da3a2e6f93b78a66c12b070f3d91a",
         "k5":"fec96d5dcba6739cf939303fa845bfeaea5b68a9c5f0aafb7955c39954957acf"}


def registered(root,names):
    found = {}
    for f in (EXP/"results/runs").glob("*.json"):
        card = cs.read(f)
        n = card.get("label")
        if n in names and card["status"]=="passed":
            check(n not in found,"ambiguous registration")
            found[n] = root/"runs"/f.stem
    check(found.keys()==set(names),"missing registrations")
    return found


def trace(records,arms,end,length):
    check(tuple(r["arm"] for r in records)==arms,"share arm order")
    summaries, by = {}, {r["arm"]:r for r in records}
    for arm,r in by.items():
        check(r["lengths"]==[length] and 80<r["end"]==end<length and len(bytes.fromhex(r["logits"]))==32
              and 0<=r["mass_error"]<2e-6 and 0<=r["sum_error"]<2e-6,"suffix or normalization")
        for kind in ("native","actual"):
            z = r[kind]
            x = np.array(z["by_field_layer"])
            check(len(bytes.fromhex(z["sha256"]))==32 and x.shape==(1,28,4)
                  and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
                  and (x[:,:,2:3]<=x[:,:,:2]+EPS).all() and (x[:,:,:2]<=x[:,:,3:4]+EPS).all(),"layer summary")
            summaries[arm,kind] = x[0]
        if arm not in ("CL","C4"):
            source = by[arm[1]*2]
            check(r["actual"]==source["actual"],"donor trajectory mismatch")
            if arm in ("DD","CC") or arm.endswith("_replay"):
                check(r["native"]==r["actual"] and r["logits"]==source["logits"],"endpoint self-replay")
    for a in ("CL","C4","CD","DC"):
        check(np.allclose(summaries[a,"native"][0],summaries[a[0]*2,"actual"][0],rtol=0,atol=EPS),
              "first-layer native mismatch")
    dense = summaries["DD","actual"]
    live = summaries["CL","actual"]
    check(np.allclose(live[0],dense[0],rtol=0,atol=EPS) and (live+EPS>=summaries["CL","native"]).all(),
          "live share bounds")
    native,actual = summaries["C4","native"],summaries["C4","actual"]
    upper = 4*native/(1+3*native)
    # Odds scaling is monotone and concave. Its mean is bounded by Jensen, not equal to f(mean).
    check(np.allclose(upper[:,2:],actual[:,2:],rtol=0,atol=EPS) and (native<=actual+EPS).all()
          and (actual<=upper+EPS).all(),"C4 odds bounds")
    return summaries


def layout(row,t,route,a,locks):
    ref,q = t["slots"]
    o5.audit_layout(dict(t,route=route),dict(k=64,adapter="K5"),locks)
    cs.stable(locks["reference"],row["support_view_ids"][0],ref,"reference")
    m = q["meta"]["key_share"]
    core = m["core"]
    keep = policy(q["idx"],core,{"D":"dense","C":"tail","O":"offset"}[a[0]])["active"]
    check(m==dict(core=core,arm=a,active=keep,source=a[1],scope="tail"),"wrong active content or share")
    cs.stable(locks["core"],(route,row["view_id"]),core,"core across weights and orders")


def parse(line):
    return json.loads(line,object_pairs_hook=unique_keys)


def collect(root,dirs=None):
    smoke = dirs is None
    arms = spec.SMOKE if smoke else spec.ARMS
    recipe = "k5-smoke" if smoke else "k5"
    path = EXP/"configs"/(recipe+".json")
    check(cs.digest(path)==PLANS[recipe],"plan digest")
    plan = cs.read(path)
    jobs = {j["label"]:dict(plan["common"],**j) for j in plan["jobs"]}
    expected = ({f"K5-smoke-{n}":("wide",n,"forward") for n in ROUTES} if smoke else
                {f"K5-{w}-{n}-{o}":(w,n,o) for w in WEIGHTS for n in ROUTES for o in ORDERS})
    if smoke:
        dirs = list(registered(root,expected).values())
    files, runs, answers, locks, means = [], [], {}, defaultdict(dict), {}
    panels,rows = o5.panels(root/"manifests",files)
    if smoke:
        rows = rows[:8]
    check(cs.digest(fo.TOKENIZER)==cs.read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],
          "tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    for d in dirs:
        check(d.resolve()==root/"runs"/d.name,"run path")
        c,ledger,ev = receipt(d,"eval")
        check(c["label"]==ev["label"] and ev["label"] in expected,"unexpected or duplicate Run")
        w,n,o = expected.pop(ev["label"])
        spec.validate(c)
        check((c["adapter"],c["key_share"],c["share_order"])==("k5_"+w,n,o)
              and c["stop"]==(8 if smoke else None) and list(c["manifests"])==
              [str(root/"manifests"/(p+".jsonl")) for p in c["panels"]],"K5 scope")
        src = Path(c["source_dir"])
        snap = cs.read(src/"sha256.json")
        for f,h in HASHES.items():
            check(h==snap[f]==cs.digest(src/f),"K5 source drift")
        for f in ("lt/host.py","lt/learn.py","lt/worker.py","lt/routes.py"):
            check(snap[f]==cs.digest(src/f),"implementation")
            cs.stable(locks["code"],f,snap[f],"same deployment")
        init = Path(c["init"])
        job = jobs[ev["label"]]
        check(init.parent.parent==root/"runs" and init.name=="step-00384.pt"
              and c["parents"]==job["parents"]+[init.parent.name]
              and all(c[key]==v for key,v in job.items() if key!="parents"),"checkpoint and ancestry")
        _,training,tr = receipt(init.parent,"train")
        check(tr["label"]=="A2-"+w and training[init.name]["sha256"]==spec.INIT[c["adapter"]]
              and training["result.json"]["sha256"]==cs.digest(init.parent/"result.json"),"A2 origin")
        with patch.dict(cs.LOCK,o5.LOCK):
            run = cs.run_predictions(d,panels,1,{c["adapter"]+"/"+r for r in c["routes"]},defaultdict(dict),
                                     defaultdict(lambda:defaultdict(dict)),files)
        check(run["batches"]==[1] and run["protocol"]["weights"]==cs.read(init.parent/"result.json")["model_hash"],
              "A2 weights")
        for f,v in run["protocol"].items():
            cs.stable(locks["protocol"],(f,w if f in ("weights","init_sha256") else ""),v,"K5 protocol")
        h = cs.digest(d/"shares.jsonl")
        check(h==ledger["shares.jsonl"]["sha256"],"shares hash")
        data = [r for name in c["panels"] for r in panels[name]][:c["stop"]]
        check([r["view_id"] for r in data]==[r["view_id"] for r in rows],"manifest order")
        errors,invalid = [],0
        stats = {a:[] for a in arms}
        records = {a:[] for a in arms}
        with gzip.open(d/"layouts.jsonl.gz") as ls,(d/"pred.jsonl").open() as ps,(d/"shares.jsonl").open() as ss:
            for i,row in enumerate(data):
                q = row["questions"]["vis"]
                offsets = fo.tokens(tok,q["prompt"],1)
                item = parse(next(ss))
                check(item["view_id"]==row["view_id"] and item["questions"]==[q["question_id"]]
                      and item["columns"]==["mean","last","min","max"],"trace alignment")
                traces = trace(item["records"],arms,offsets[1]+15+64,offsets[-1]+78)
                errors.extend(max(r["sum_error"],r["mass_error"]) for r in item["records"])
                for j,a in enumerate(arms):
                    t,p = parse(next(ls)),parse(next(ps))
                    layout(row,t,n,a,locks)
                    position,length = fo.positions(offsets,t["slots"],16)
                    check(p["route"]==t["route"]==n+"__"+a and p["layout_id"]==t["id"]==i*len(arms)+j
                          and p["length"]==length and t["positions"]==[position] and p["question_id"]==q["question_id"]
                          and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"],"K5 request")
                    invalid += p["pred"] not in q["letters"]
                    if a.endswith("_replay"):
                        prev = records[a[:2]][-1]
                        check(all(p[k]==prev[k] for k in ("pred","first_id","logits")),"replay predictions")
                    records[a].append(p)
                    stats[a].append(np.stack([traces[a,k][:,:2] for k in ("actual","native")]))
            check(not ls.read() and not ps.read() and not ss.read(),"unexpected tail")
        answers[w,n,o] = records
        means[w,n,o] = stats
        runs.append(dict(receipt=ev,train=tr,record=run,trace_sha256=h,invalid=invalid,
                         groups=len(data),max_error=max(errors)))
    check(not expected,"missing evaluations")
    return rows,answers,means,locks,dict(runs=runs,files=files,modules=HASHES,source=locks["code"],
                                         recipe=PLANS[recipe])


def drift(root,rows,answers,locks,meta):
    """Use only the identical semantic order and source question, matching via the O5 parent."""
    wanted = {f"K3-{w}-{n}":(w,n) for w,n,o in answers}
    out,parents = [],[]
    for label,path in registered(root,wanted).items():
        w,n = wanted[label]
        c,ledger,ev = receipt(path,"eval")
        check(c["label"]==label and c["micro_eval"]==4 and c["panels"]==["dev1","dev2"]
              and c["init_sha256"]==spec.INIT["k5_"+w] and c["share_version"]=="share-v1"
              and c["routes"]==[n+"__"+a for a in spec.ARMS[:5]],"K3 anchor")
        hashes = {f:cs.digest(path/f) for f in ("pred.jsonl","layouts.jsonl.gz","result.json")}
        check(all(ledger[f]["sha256"]==h for f,h in hashes.items())
              and cs.read(path/"result.json")["weights"]==locks["protocol"]["weights",w],"K3 evidence")
        parents.append(dict(**ev,hashes=hashes))
        changes = defaultdict(list)
        with gzip.open(path/"layouts.jsonl.gz") as ls,(path/"pred.jsonl").open() as ps:
            for i,r in enumerate(rows[:384]):
                for a in spec.ARMS[:5]:
                    t = parse(next(ls))
                    check(t["view_id"]==r["view_id"] and t["route"]==n+"__"+a,"K3 layout")
                    layout(r,dict(t,positions=t["positions"][:1]),n,a,locks)
                    p = parse(next(ps))
                    for _ in range(3):
                        next(ps)
                    check(p["field"]=="vis" and p["route"]==t["route"] and p["view_id"]==r["view_id"]
                          and p["question_id"]==r["questions"]["vis"]["parent_question_id"],"K3 question")
                    o = "forward" if p["option_order"]==["Yes","No"] else "reverse"
                    cs.stable(locks["original"],i,o,"K3 original menu")
                    if (w,n,o) not in answers:  # smoke includes only forward
                        continue
                    q = answers[w,n,o][a][i]
                    check(all(q[k]==p[k] for k in ("option_order","target","prompt_sha256","length",
                          "view_id","support_view_ids","kq","kr","kextra")),"literal overlap")
                    changes[a].append((p["first_id"]!=q["first_id"],
                                       np.max(np.abs(np.subtract(q["logits"],p["logits"]))),
                                       semantic(q)[1]-semantic(p)[1]))
            if len(rows)>=384:
                check(not ls.read() and not ps.read(),"extra K3 predictions")
        for a,values in changes.items():
            first,mag,delta = np.array(values).T
            out.append(dict(train=w,route=n,arm=a,n=len(first),changed=int(first.sum()),
                            max_abs=mag.max(),nonzero=int(sum(mag>0)),mean_margin_delta=delta.mean()))
    meta["K3"] = parents
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke",action="store_true")
    group.add_argument("--runs",nargs=8,type=Path)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=4,"CPU only")
    check(a.seed>=0 and a.bootstrap>0 and ((a.smoke and a.out is None) or
          (not a.smoke and a.out and a.out.resolve().parent==root/"scores" and not a.out.exists())),"new directory")
    rows,answers,means,locks,meta = collect(root,a.runs)
    old = drift(root,rows,answers,locks,meta)
    if a.smoke:
        print(json.dumps(dict(smoke=[dict(**r["receipt"],groups=r["groups"],max_error=r["max_error"],
              invalid=r["invalid"],shares=r["trace_sha256"]) for r in meta["runs"]],
              replay=len(rows)*4,overlap=old),allow_nan=False))
        return
    from .pixel_audit import save
    tables = summarize(rows,answers,means,a.bootstrap,a.seed,locks["original"])
    tables["drift"] = old
    meta.update(groups=len(rows),command=sys.argv,seed=a.seed,bootstrap=a.bootstrap,code=cs.digest(Path(__file__)),
                comparisons=PAIRS,dependencies={n:cs.digest(EXP/"lt"/(n+".py")) for n in
                ("control_score","field_order","score_io","score","score_compare","swap_score",
                 "key_access_audit","swap_brief","pixel_audit")})
    save(a.out,tables,meta)
    print(a.out,cs.digest(a.out/"summary.json"))


PAIRS = {"CL-DD":("CL","DD"),"CL-CC":("CL","CC"),"CL-C4":("CL","C4"),
         "CD-CL":("CD","CL"),"CC-DD":("CC","DD"),"CD-DD":("CD","DD"),
         "DC-DD":("DC","DD"),"OD-CD":("OD","CD")}


def semantic(p):
    y = dict(zip(p["option_order"],p["logits"],strict=True))
    raw = dict(zip("AB",p["option_order"],strict=True)).get(p["pred"],"invalid")
    return raw,y["Yes"]-y["No"]


def changes(x):
    # Last axis follows spec.ARMS. Factorial effects are oriented D -> C.
    v = dict(zip(spec.ARMS,np.moveaxis(x,-1,0),strict=True))
    delta = {k:v[a]-v[b] for k,(a,b) in PAIRS.items()}
    dd,cc,cd,dc = (v[k] for k in spec.ARMS[:4])
    return dict(**delta,content=(cd-dd+cc-dc)/2,share=(dc-dd+cc-cd)/2,interaction=cc-dc-cd+dd)


def matched(rows,raw,z,pairs):
    i,j = pairs.T
    pos = np.array([r["visibility"]=="visible" for r in rows])
    check((pos[i]!=pos[j]).all(),"pair labels")
    a,b = np.where(pos[i],i,j),np.where(pos[i],j,i)
    delta = z[a]-z[b]
    both = (raw[a]=="Yes") & (raw[b]=="No")
    def credit(x):
        return (x>0)+.5*(x==0)
    score = delta.mean(-1)
    return dict(pair_auc=credit(score),pair_gap=score,pair_tie=score==0,
                pair_auc_f=credit(delta[...,0]),pair_auc_r=credit(delta[...,1]),
                wins_both=(delta>0).all(-1),opposite=delta.prod(-1)<0,
                hit_pair_f=both[...,0],hit_pair_r=both[...,1],hit_four=both.all(-1))


def legacy_pairs(rows,raw,z,pairs,original):
    """Compare original and flipped wording on previously eligible pairs, both using K5 B1."""
    order = np.array([ORDERS.index(original[i]) for i in range(len(rows))])
    i,j = pairs.T
    p = pairs[order[i]==order[j]]
    same = matched(rows,raw,z,p)
    swapped = order[p[:,0],None]==1
    for name in ("pair_auc","hit_pair"):
        f,r = same[name+"_f"],same[name+"_r"]
        same[name+"_original"] = np.where(swapped,r,f)
        same[name+"_flipped"] = np.where(swapped,f,r)
        same[name+"_flip_delta"] = same[name+"_flipped"].astype(float)-same[name+"_original"]
    return p,same


def summarize(rows,answers,means,draws,seed,original):
    settings = [(w,n,a) for w in WEIGHTS for n in ROUTES for a in spec.ARMS]
    raw = np.empty((len(rows),len(settings),2),dtype="U7")
    scores = np.empty_like(raw,dtype=float)
    for j,(w,n,a) in enumerate(settings):
        for h,o in enumerate(ORDERS):
            raw[:,j,h],scores[:,j,h] = zip(*(semantic(p) for p in answers[w,n,o][a]))
    levels,effects,layers = [],[],[]

    def emit(head,points,reps,items=None):
        shape = (len(WEIGHTS),len(ROUTES),len(spec.ARMS))
        x = points.reshape(shape)
        check(reps is not None,"too few product clusters")
        dist = reps.reshape(-1,*shape)
        lo,hi = np.percentile(dist,[2.5,97.5],axis=0)
        for j,(w,n,a) in enumerate(settings):
            levels.append(dict(**head,train=w,route=n,arm=a,value=points[j],
                               lo=lo.flat[j],hi=hi.flat[j],reps=len(reps)))
        values = changes(x)
        sampled = changes(dist)
        diffs = changes(items.reshape(-1,*shape)) if items is not None else {}
        for label,v in values.items():
            bs = sampled[label]
            for k,w in enumerate(WEIGHTS):
                for h,n in enumerate((*ROUTES,"wide_minus_div")):
                    if h==2 and label not in ("CL-DD","CL-CC","CL-C4","CD-CL"):
                        continue
                    def view(t):
                        return t[...,k,h] if h<2 else t[...,k,0]-t[...,k,1]
                    low,high = np.percentile(view(bs),[2.5,97.5])
                    z = view(diffs[label]) if diffs else None
                    effects.append(dict(**head,train=w,route=n,effect=label,delta=view(v),lo=low,hi=high,
                                        reps=len(bs),up=None if z is None else int(sum(z>0)),
                                        down=None if z is None else int(sum(z<0))))

    def stats(subset,idx,data,pairs=None):
        products = [part[j]["category"] for j in idx]
        unique = Counter(pairs.ravel()) if pairs is not None else None
        block = np.stack(list(data.values()),axis=1).astype(float)
        res = bootstrap(block.reshape(len(block),-1),products,draws,seed)
        check(res is not None,"insufficient products")
        for j,name in enumerate(data):
            head = dict(panel=panel,subset=subset,metric=name,n=len(idx),products=len(set(products)),
                        groups=len(unique) if unique else len(idx),max_reuse=max(unique.values()) if unique else 1)
            emit(head,block[:,j].mean(0),res.reshape(-1,len(data),len(settings))[:,j],block[:,j])

    for panel in (*o5.DEVS,"old","pooled"):
        ids = [j for j,r in enumerate(rows) if panel=="pooled" or r["source_panel"]==panel
               or (panel=="old" and r["source_panel"] in ("dev1","dev2"))]
        part = [rows[j] for j in ids]
        state = np.array([r["visibility"] for r in part])
        z,y = scores[ids],raw[ids]
        pairs,groups = o5.edges(part,"vis")
        if panel=="pooled":
            check(len(pairs)==775,"O5 pair count")
        for sub in ("visible","normal","invisible"):
            i = np.flatnonzero(state==sub)
            alarm = y[i]=="Yes"
            stats(sub,i,dict(margin=z[i].mean(-1),margin_f=z[i,:,0],margin_r=z[i,:,1],
                             yes_f=alarm[...,0],yes_r=alarm[...,1],yes_both=alarm.all(-1),
                             yes_any=alarm.any(-1),yes_avg=alarm.mean(-1),
                             hit_both=(y[i]==("Yes" if sub=="visible" else "No")).all(-1),
                             flip=y[i,:,0]!=y[i,:,1]))
            if panel=="pooled":
                for w,n,a in settings:
                    vv = np.mean([np.asarray(means[w,n,o][a])[i] for o in ORDERS],axis=(0,1))
                    for j in range(28):
                        layers.append(dict(train=w,route=n,arm=a,subset=sub,n=len(i),layer=j,
                                           mean=vv[0,j,0],last=vv[0,j,1],native=vv[1,j,0],native_last=vv[1,j,1]))
        for neg in ("normal","invisible","both"):
            i = np.arange(len(part)) if neg=="both" else np.flatnonzero((state==neg)|(state=="visible"))
            products = [part[j]["category"] for j in i]
            values = np.stack([z[i].mean(-1),z[i,:,0],z[i,:,1]],axis=1)
            point,bs = auc_replicates(values.reshape(len(i),-1),state[i]=="visible",products,draws,seed)
            for h,metric in enumerate(("auc","auc_f","auc_r")):
                head = dict(panel=panel,subset=neg,metric=metric,n=len(i),products=len(set(products)),
                            groups=len(i),max_reuse=1)
                emit(head,point.reshape(3,-1)[h],bs.reshape(-1,3,len(settings))[:,h])
            p = pairs if neg=="both" else pairs[groups[neg]]
            stats(neg,p[:,0],matched(part,y,z,p),p)
            if panel=="old":
                p,data = legacy_pairs(part,y,z,p,original)
                check(len(p)==dict(normal=69,invisible=77,both=146)[neg],"K3 pair count")
                stats("K3_"+neg,p[:,0],data,p)
    return dict(levels=levels,effects=effects,layers=layers)


if __name__=="__main__":
    main()
