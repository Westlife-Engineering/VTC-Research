"""W2x. Cross two frozen W2 checkpoints with three local-direction coefficients."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import reliability_audit as w
from .control_score import digest, read, stable
from .score_io import check

CONFIG = w.EXP/"configs/w2x.json"
PLAN_SHA = "84e332e2b25ab62ab2034848b9bf0aabc33d9d7e2f386ff04f2bdab86bf9b4a5"
HISTORY = "reliability-audit-20261228T031530Z-gpu41-68a58345-8f89-4882-8ab1-df04a1740e89"
ANCHOR = "f7ed5c908b8c9cd859b6eb1e557dc85825c66a1652243bda93b95a6c30c1e3f6"
TRAIN = ("unit", "gap")
DEPLOY = (*TRAIN, "off")
CELLS = tuple((t,d) for t in TRAIN for d in DEPLOY)
NAMES = ("UU","UG","UO","GU","GG","GO")
CONTRASTS = {
    "deploy_U": (-1,1,0,0,0,0), "deploy_G": (0,0,0,-1,1,0),
    "train_U": (-1,0,0,1,0,0), "train_G": (0,-1,0,0,1,0), "train_O": (0,0,-1,0,0,1),
    "interaction": (1,-1,0,-1,1,0), "diagonal": (-1,0,0,0,1,0),
    "deploy_mean": (-.5,.5,0,-.5,.5,0), "train_mean": (-.5,-.5,0,.5,.5,0),
    "UU-UO": (1,0,-1,0,0,0), "UG-UO": (0,1,-1,0,0,0),
    "GU-GO": (0,0,0,1,0,-1), "GG-GO": (0,0,0,0,1,-1),
    "train_U_minus_O": (-1,0,1,1,0,-1), "train_G_minus_O": (0,-1,1,0,1,-1)
}


def history(root):
    base = root/"scores"/HISTORY
    check(digest(base/"summary.json")==ANCHOR and digest(CONFIG)==PLAN_SHA, "W2 or W2x lock")
    hist = read(base/"summary.json")
    check(hist["checkpoint"]==w.A2 and hist["recipe"]==digest(w.PLAN)
          and hist["outputs"]["views.jsonl"]==digest(base/"views.jsonl"), "W2 evidence")
    priors = {}
    for line in (base/"views.jsonl").read_text().splitlines():
        row = json.loads(line,object_pairs_hook=w.unique_keys)
        key = row["k"],row["group"]
        check(key not in priors, "duplicate W2 anchor")
        priors[key] = row
    old = {}
    for entry in hist["runs"]:
        k,t = entry["k"],entry["mode"]
        if t not in TRAIN:
            continue
        tr = entry["train"]
        path = root/"runs"/tr["run"]
        c,ledger,ev = w.receipt(path,"train")
        check(all(tr[n]==v for n,v in ev.items()) and ev["label"]==f"W2-{k}-{t}"
              and c["init_sha256"]==w.A2 and c["w2"]["mode"]==t and c["k"]==k
              and ledger["step-00048.pt"]["sha256"]==tr["hashes"]["step-00048.pt"], "W2 training")
        old[k,t] = entry
    check(len(priors)==768 and len(old)==4 and len({e["train"]["models"]["0"]
          for e in old.values()})==1, "W2 coverage and common start")
    return old, priors


def scope(c, parent, original, job, deploy):
    """Compare every deployment setting except run bookkeeping and the specified intervention."""
    from .reliability_gate import config
    ignored = {"label","adapter","w2","quadrant_flip","parents","source_hash","source_dir",
               "commit","timeout_seconds","soft_limit"}
    clean = lambda v:{n:x for n,x in v.items() if n not in ignored}
    check(clean(c)==clean(original) and c.get("micro_eval")==4
          and c.get("w2")==(None if deploy=="off" else config(deploy))
          and c.get("quadrant_flip")==("off" if deploy=="off" else None), "changed deployment")
    if job is not None:
        check(job["parents"]==[parent["eval"]["run"]]
              and c["parents"]==job["parents"]+[parent["train"]["run"]]
              and all(c[n]==v for n,v in job.items() if n!="parents"), "W2x recipe or parent")


def verify_slots(cell, k, slots, invariant):
    """The off branch still emits W1 direction values with a zero multiplier."""
    t,d = cell
    if d!="off":
        w.verify_signals(slots,d,k,False)
    for i,q in enumerate(slots):
        m = q["meta"]
        if d=="off":
            check("w2" not in m and m["flip"]=="off"
                  and q["signal_sha256"]==w.follow.signal_hash(q["idx"],m["preference"],0),
                  "off coefficient or local vector")
        else:
            stable(invariant,(i,"scores"),{a:b for a,b in m["w2"].items() if a not in ("applied","own")},
                   "readout")
        check(all(len(bytes.fromhex(q[n+"_sha256"]))==32 for n in ("adapted","map","extra","signal")),
              "missing input or output hash")
        common = {a:b for a,b in q.items() if a not in
                  ("meta","extra_sha256","signal_sha256","adapted_sha256")}
        common["meta"] = {a:b for a,b in m.items() if a not in ("flip","w2")}
        stable(invariant,(i,"input"),common,"query, map or preference")
        stable(invariant,(i,"deploy",d),(q["signal_sha256"],q["extra_sha256"]),"deployed input")
        stable(invariant,(i,t,q["extra_sha256"]),q["adapted_sha256"],"deterministic adapter")


def load(root, dirs):
    """dirs=None is the CPU test of the two historical diagonals only."""
    from tokenizers import Tokenizer
    from .reliability_gate import validate
    old, priors = history(root)
    plan = read(CONFIG)
    jobs = {j["label"]:dict(plan["common"],**j) for j in plan["jobs"]}
    files = []
    panels = w.load_panels(root/"manifests",("dev1","dev2"),1,files)
    rows = [dict(row,panel=n) for n in panels for row in panels[n]]
    check(len(rows)==len({r["group_id"] for r in rows})==384, "dev groups")
    check(digest(w.fo.TOKENIZER)==read(root/"provenance/model.json")["files"][str(w.fo.TOKENIZER)][0],
          "tokenizer")
    tok = Tokenizer.from_file(str(w.fo.TOKENIZER))
    locks = {k:defaultdict(dict) for k in w.BUDGETS}
    locks[16]["reference"] = locks[64]["reference"] = {}
    invariant, payloads, preds, anchors, records = defaultdict(dict), {}, defaultdict(dict), {}, []
    host_lock = {}
    def consume(path,k,t,d,job=None):
        check(path.resolve()==root/"runs"/path.name and (k,t,d) not in payloads, "Run directory or duplicate")
        c,_,ev = w.receipt(path,"eval")
        parent = old[k,t]
        tr = parent["train"]
        if job is None:
            check(ev==parent["eval"] and ev["label"]==c["label"]==f"W2-dev-{k}-{t}"
                  and c["adapter"]==f"w2_{k}_{t}", "W2 diagonal")
            validate(c,"wide",k)
            anchors[k,t] = c
        else:
            check(ev["label"]==f"W2x-{k}-{t}-{d}" and c["adapter"]==f"w2x_{k}_{t}_{d}", "W2x cell")
        scope(c,parent,anchors[k,t],job,d)
        check(c["panels"]==list(panels) and c["k"]==k and c["routes"]==["wide"]
              and Path(c["init"])==root/"runs"/tr["run"]/"step-00048.pt"
              and c["init_sha256"]==tr["hashes"]["step-00048.pt"], "checkpoint source")
        src = Path(c["source_dir"])
        source = read(src/"sha256.json")
        stable(host_lock,"host",source["lt/host.py"],"vision and language host")
        check(source["lt/learn.py"]==digest(src/"lt/learn.py"),"evaluation implementation")
        for name in ("evidence","reliability_gate","quadrant_signal","spatial_readout","spatial_reliability"):
            f = "lt/"+name+".py"
            check(source[f]==digest(src/f)==digest(w.EXP/f), "feature source")
        if job is not None:
            check(source["configs/w2x.json"]==PLAN_SHA, "snapshot plan")
        run = w.fo.collect(path,panels,1,tok,locks[k],preds,files)
        check(run["protocol"]==parent["record"]["protocol"] and run["protocol"]["weights"]==tr["models"]["48"]
              and (job is not None or run==parent["record"]), "frozen model, template or diagonal drift")
        arm = c["adapter"]+"/wide"
        query = [locks[k]["image"][arm,r["view_id"]][0] for r in rows]
        verify_slots((t,d),k,query,invariant[k])
        payloads[k,t,d] = (arm,query)
        records.append(dict(k=k,train=t,deploy=d,receipt=ev,record=run,host=source["lt/host.py"],
                            learn=source["lt/learn.py"]))
    for (k,t),entry in old.items():
        consume(root/"runs"/entry["eval"]["run"],k,t,t)
    if dirs is not None:
        for path in dirs:
            _,_,ev = w.receipt(path,"eval")
            check(ev["label"] in jobs,"unexpected W2x evaluation")
            j = jobs[ev["label"]]
            _,k,t,d = j["label"].split("-")
            consume(path,int(k),t,d,j)
    cells = CELLS if dirs is not None else tuple((t,t) for t in TRAIN)
    check(set(payloads)=={(k,t,d) for k in w.BUDGETS for t,d in cells}, "incomplete grid")
    samples = []
    for k in w.BUDGETS:
        for i,r in enumerate(rows):
            v = priors[k,r["group_id"]]
            q = payloads[k,"unit","unit"][1][i]
            g = q["meta"]["w2"]
            check((v["panel"],v["product"],v["subset"])==(r["panel"],r["category"],r["visibility"])
                  and v["truth"]==(w.follow.Q.index(r["loc"]) if v["subset"]=="visible" else -1)
                  and v["preference"]==q["meta"]["preference"] and v["cue"]==g["cue"]
                  and v["gap"]==g["gap"] and v["keys"]==np.bincount(w.follow.quadrant(q["idx"]),minlength=4).tolist(),
                  "W2 anchor identity")
            answers, adapted = {}, {}
            for t,d in cells:
                arm,slots = payloads[k,t,d]
                a = w.follow.answer(r,preds[arm])
                if t==d:
                    check(v["responses"][t]==a, "W2 response drift")
                answers[t,d] = outcome(v,a,r,preds[arm])
                adapted[t,d] = slots[i]["adapted_sha256"]
            samples.append(dict(k=k,group=v["group"],product=v["product"],subset=v["subset"],
                                truth=v["truth"],cue=v["cue"],tie=v["tie"],g=float(np.float32(g["gap"])),
                                answers=answers,adapted=adapted))
    return samples,dict(history=HISTORY,history_sha256=ANCHOR,recipe=PLAN_SHA,files=files,runs=records,
                        training=[p["train"] for p in old.values()])


def outcome(v,a,row,pred):
    """Metrics on the same responses, including the original letter-order tie convention."""
    from .control_score import semantic
    x = a["logits"]
    actual, forced = a["actual"],a["forced"]
    t,p = v["truth"],v["cue"]
    qs = row["questions"]
    def hit(field):
        q = qs[field]
        return pred[q["question_id"]]["pred"]==q["answer"]
    def state(i):
        if i<0:
            return "none" if i==-1 else "invalid"
        return "truth" if i==t else "cue" if i==p else "other"
    vis = qs["vis"]
    y = dict(yes=a["yes"],vis_score=semantic(vis,pred[vis["question_id"]])[1],named=actual>=0,
             vs_blank=max(x)-a["blank"],tied=x.count(max(x))>1,type_hit=hit("type"),
             singles=all(hit(f) for f in w.FIELDS),actual_state=state(actual),forced_state=state(forced))
    for name,i in (("cue",p),("truth",t)):
        if i<0 or (name=="cue" and v["tie"]):
            continue
        rest = x[:i]+x[i+1:]
        y.update({name+"_actual":actual==i,name+"_forced":forced==i,name+"_strict":x[i]>max(rest),
                  name+"_fraction":float(x[i]==max(x))/x.count(max(x)),name+"_margin":x[i]-max(rest),
                  name+"_vs_rest":x[i]-sum(rest)/3})
    if t>=0:
        y["dual"] = forced==t and a["type_ok"]
        if not v["tie"] and p!=t:
            y["cue_vs_truth"] = x[p]-x[t]
    return y


def shrinkage(x,g,products):
    """Sufficient statistics for unit->gap vs the line through off and unit, per frozen weight."""
    u,a,o = x.T
    z = u-o
    # A product is always resampled with every eligible image, preserving its means.
    _,idx,count = np.unique(products,return_inverse=True,return_counts=True)
    def within(v):
        return v-(np.bincount(idx,weights=v)/count)[idx]
    return np.column_stack([g,z,g*z,a-u,within(g)*within(z)])


def split(m):
    g,z,gz,obs,within = m.T
    return dict(mean_gate=g,unit_effect=z,uniform=(g-1)*z,alignment=gz-g*z,
                within_product=within,between_products=gz-g*z-within,residual=obs+z-gz,observed=obs)


def estimate(means):
    return dict(value=float(means[0]),**w.fo.interval(means[1:] if len(means)>1 else None))


def summarize(samples,draws,seed):
    groups = defaultdict(list)
    for v in samples:
        groups[v["k"],v["subset"]].append(v)
        if v["truth"]>=0 and not v["tie"]:
            groups[v["k"],"old_true" if v["truth"]==v["cue"] else "old_wrong"].append(v)
    levels, effects, gate, transitions = [], [], [], []
    coeff = np.array(list(CONTRASTS.values()))
    for (k,sub),data in sorted(groups.items()):
        for name in sorted(set().union(*(a["answers"][CELLS[0]] for a in data))):
            if name.endswith("_state"):
                continue
            eligible = [v for v in data if name in v["answers"][CELLS[0]]]
            x = np.array([[v["answers"][c][name] for c in CELLS] for v in eligible],float)
            g = np.array([v["g"] for v in eligible])
            products = [v["product"] for v in eligible]
            head = dict(k=k,subset=sub,metric=name,n=len(x),products=len(set(products)))
            parts = name in ("cue_vs_truth","cue_vs_rest","truth_vs_rest","vis_score")
            payload = np.column_stack([x,shrinkage(x[:,:3],g,products),
                                       shrinkage(x[:,3:],g,products)]) if parts else x
            bs = w.fo.bootstrap(payload,products,draws,seed)
            means = payload.mean(0,keepdims=True)
            if bs is not None:
                means = np.vstack((means,bs))
            levels.append(dict(**head,**dict(zip(NAMES,means[0,:6]))))
            raw, contrasts = x@coeff.T,means[:,:6]@coeff.T
            for j,label in enumerate(CONTRASTS):
                effects.append(dict(**head,contrast=label,**estimate(contrasts[:,j]),
                                    up=int(sum(raw[:,j]>0)),down=int(sum(raw[:,j]<0))))
            if parts:
                for t,i in zip(TRAIN,(6,11)):
                    for component,values in split(means[:,i:i+5]).items():
                        gate.append(dict(**head,train=t,component=component,**estimate(values)))
        if sub=="old_wrong":
            from collections import Counter
            for label,c in CONTRASTS.items():
                if c.count(-1)!=1 or c.count(1)!=1:
                    continue
                left,right = CELLS[c.index(-1)],CELLS[c.index(1)]
                for mode in ("actual","forced"):
                    def state(v,cell):
                        return v["answers"][cell][mode+"_state"]
                    counts = Counter((state(v,left),state(v,right)) for v in data)
                    for (before,after),n in sorted(counts.items()):
                        transitions.append(dict(k=k,contrast=label,mode=mode,before=before,after=after,n=n))
    return dict(levels=levels,effects=effects,gate=gate,transitions=transitions)


def main():
    from .pixel_audit import save
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",type=Path,nargs=8,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=4,"CPU only")
    check(a.bootstrap>0 and a.seed>=0 and a.out.resolve().parent==root/"scores"
          and not a.out.exists() and all(p.resolve()==root/"runs"/p.name for p in a.runs),"paths or bootstrap")
    samples,meta = load(root,a.runs)
    tables = summarize(samples,a.bootstrap,a.seed)
    checks = {}
    for k in w.BUDGETS:
        vs = [v for v in samples if v["k"]==k]
        checks[k] = dict(n=len(vs),ties=sum(v["tie"] for v in vs),
                         same_adapted={f"{t}_{d}_{e}":sum(v["adapted"][t,d]==v["adapted"][t,e] for v in vs)
                         for t in TRAIN for d,e in (("unit","off"),("gap","off"),("unit","gap"))})
    meta.update(checks=checks,cells=dict(zip(NAMES,CELLS)),contrasts=CONTRASTS,
                argv=sys.argv[1:],bootstrap=a.bootstrap,seed=a.seed,code=digest(Path(__file__)),
                dependencies={s:digest(w.EXP/"lt"/(s+".py")) for s in
                              ("reliability_audit","quadrant_follow","control_score","field_order","score",
                               "score_io","swap_brief","pixel_audit")})
    save(a.out,tables,meta)
    print(a.out,digest(a.out/"summary.json"),checks)


if __name__=="__main__":
    main()
