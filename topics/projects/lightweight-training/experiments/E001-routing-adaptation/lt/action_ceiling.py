"""B5b. Hindsight reachability for fixed development predictions, then optional mask audit."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import action_score as ac
from .control_score import digest, load_panels, read, stable
from .field_order import TOKENIZER, positions, tokens
from .score import bootstrap, interval
from .score_compare import auc_replicates
from .score_io import check, load_predictions, NONE, unique_keys

EXP = Path(__file__).resolve().parents[1]
RUNS = {"m512":"20261227T235458Z-gpu41-9f0f51b9e538457290d6d2257e8deca9",
        "e1_map":"20261227T235519Z-gpu41-7c31e084d9544f0691192c8c84b57af8"}
DEVS = ("dev1","dev2")
ROUTES = (ac.WIDE,*ac.TRIO,*ac.REPEATS)
FIELDS = dict(vis=[0],type=[1],loc=[2],vis_type=[0,1],vis_loc=[0,2],type_loc=[1,2],singles=[0,1,2])
NAMES = ("primary","near","second","edge")


def receipt(d,files):
    card = EXP/"results"/"runs"/(d.name+".json")
    rec = read(card)
    check(rec["status"]=="passed" and read(d/"exit.json")["status"]=="passed" and
          digest(d/"evidence.json")==rec["evidence"][0]["sha256"] and
          digest(d/"config.json")==rec["config_hash"],"unregistered or changed B5 run")
    ledger = read(d/"evidence.json")
    checks = {f:digest(d/f) for f in files}
    check(all(ledger[f]["sha256"]==v for f,v in checks.items()),"B5 evidence mismatch")
    return dict(run=d.name,card=digest(card),label=rec["label"],files=checks,
                config=rec["config_hash"],evidence=digest(d/"evidence.json"))


def layouts(runs,rows,adapter,shared):
    plans,entry = [],{}
    with ExitStack() as ctx:
        streams = {b:ctx.enter_context(gzip.open(p/"layouts.jsonl.gz")) for b,p in runs.items()}
        for i,row in enumerate(rows):
            group = {}
            for batch,stream in streams.items():
                for j,name in enumerate(batch):
                    t = json.loads(next(stream),object_pairs_hook=unique_keys)
                    check((t["id"],t["view_id"],t["route"])==(4*i+j,row["view_id"],name),"layout id")
                    group[name]=t
                    if name in ROUTES:
                        q = t["slots"][-1]
                        stable(shared,(row["view_id"],name),
                               (q["feature_sha256"],q["idx"],t["positions"],t["slots"][0]),"input")
                        entry[row["view_id"],name] = t
            plan = ac._plan(group,adapter)
            stable(shared,row["view_id"],plan,"plan across adapters")
            plans.append(plan)
    return plans,entry


def concrete(q,z):
    choices = [i for i,a in enumerate(q["letters"]) if q["option_ids"][a]!=NONE]
    top = max(z[i] for i in choices)
    wins = [i for i in choices if z[i]==top]
    t = q["target"]
    return int(t==wins[0]),int(wins==[t]),int(t in wins)/len(wins)


def read_panel(rows,dev,adapter,runs,trace,tok,files):
    qs = {q["question_id"]:(r,f,q) for r in rows for f in ac.FIELDS for q in [r["questions"][f]]}
    data = {}
    for batch,d in runs.items():
        arms = load_predictions([d/("panel-"+dev+".jsonl")],qs,files)
        check(set(arms)=={(adapter,name) for name in batch},"unexpected actions")
        for name in batch:
            if name not in ROUTES:
                continue
            arm = arms[adapter,name]
            check(list(arm)==list(qs),"query order")
            for key,(row,f,q) in qs.items():
                vid,p = row["view_id"],arm[key]
                t = trace[vid,name]
                idx = ac.FIELDS.index(f)
                expected = positions(tokens(tok,q["prompt"],1),t["slots"],16)
                check(p["run_id"]==d.name and p["object_id"]==row["object_id"] and
                      p["layout_id"]==t["id"] and (p["kq"],p["kr"],p["kextra"])==(70,[16],0)
                      and p["option_order"]==[q["option_ids"][a] for a in q["letters"]]
                      and expected==(t["positions"][idx],p["length"]) and
                      tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"],"request or cost")
                z = p["logits"]
                check(p["pred"] not in q["letters"] or z[q["letters"].index(p["pred"])]==max(z),"greedy")
                dest = data.setdefault(vid,{}).setdefault(name,dict(first=[],forced=[],strict=[],share=[]))
                correct = int(p["pred"]==q["answer"])
                dest["first"].append(correct)
                if f=="vis":
                    scores = dict(zip(p["option_order"],z))
                    dest["margin"] = scores["Yes"]-scores["No"]
                    dest["alarm"] = int(q["option_ids"].get(p["pred"])=="Yes")
                if row["visibility"]=="visible":
                    values = (correct,)*3 if f=="vis" else concrete(q,z)
                    for mode,value in zip(("forced","strict","share"),values):
                        dest[mode].append(value)
    return data


def collect(root):
    files,runs_out,shared,observations = [],[],{},[]
    panels = load_panels(root/"manifests",DEVS,1,files)
    rows = sum(panels.values(),[])
    check(len(rows)==len({r["group_id"] for r in rows})==384,"development objects")
    token_hash = digest(TOKENIZER)
    check(read(root/"provenance/model.json")["files"][str(TOKENIZER)][0]==token_hash,"tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    for ad,run_id in RUNS.items():
        run = root/"runs"/run_id
        out = run/"score"
        proof = receipt(run,["score/summary.json","score/model.json",
                             *(f"score/{n}.{s}" for n in DEVS for s in ("decisions.json","arm.csv"))])
        check(proof["label"]=="SC-B5b-"+ad,"score run")
        runs_out.append(proof)
        c,score = read(run/"config.json"),read(out/"summary.json")
        model = read(out/"model.json")
        check(model["identity"]==score["identity"] and model["train_sha256"]==ac.LOCK["route"]
              and score["identity"]["layout_order"]==["dev1","dev2","route"]
              and digest(run/"src/lt/action_score.py")==digest(Path(ac.__file__)),"scoring lock")
        sources = {}
        for name in c["parents"]:
            d = root/"runs"/name
            runs_out.append(receipt(d,["result.json","layouts.jsonl.gz","panel-dev1.jsonl","panel-dev2.jsonl"]))
            cfg = read(d/"config.json")
            batch = tuple(cfg["routes"])
            check(cfg["adapter"]==ad and batch in ac.BATCHES and batch not in sources and
                  cfg["fields"]==list(ac.FIELDS) and cfg["slots"]==[0] and cfg["ref_k"]==[16]
                  and [Path(p).stem for p in cfg["manifests"]]==["dev1","dev2","route"]
                  and cfg["init_sha256"]==model["identity"]["init_sha256"]
                  and read(d/"result.json")["weights"]==model["identity"]["weights"],"worker")
            sources[batch]=d
        check(set(sources)==set(ac.BATCHES),"missing batch")
        plans,trace = layouts(sources,rows,ad,shared)
        for offset,dev in enumerate(DEVS):
            subset = plans[192*offset:192*(offset+1)]
            saved = read(out/(dev+".decisions.json"))
            gains,choice = ac.predict(model,subset)
            check(saved["model_sha256"]==digest(out/"model.json") and saved["manifest_sha256"]==ac.LOCK[dev]
                  and np.array_equal(gains,saved["gains"])
                  and all(np.array_equal(v,saved["choices"][k]) for k,v in choice.items()),"replay choice")
            raw = read_panel(panels[dev],dev,ad,sources,trace,tok,files)
            for i,(r,p) in enumerate(zip(panels[dev],subset,strict=True)):
                data = raw[r["view_id"]]
                if p["features"]["edge_equals_second"]:
                    for suffix in ("","_repeat"):
                        check(data[ac.SECOND+suffix]==data[ac.EDGE+suffix],"alias")
                observations.append(dict(dev=dev,adapter=ad,group=r["group_id"],product=r["category"],
                    state=r["visibility"],tiny=0<r["mask_pixels"]*400<1024**2,view=r["view_id"],
                    truth=r["loc"],cells={n:p["cells"][n] for n in NAMES},image=choice["image"][i,0],
                    ratio=choice["ratio"][i,0],actions=data))
            verify_registered(observations[-192:],out/(dev+".arm.csv"))
    return observations,dict(files=files,runs=runs_out,tokenizer=token_hash)


def action(r,name):
    return r["actions"][r["image"] if name=="image" else name]


def verify_registered(rows,path):
    with path.open() as f:
        table = {(s["route"],s["mode"],s["field"],s["metric"]):float(s["value"])
                 for s in csv.DictReader(f) if s["subset"]=="visible"}
    visible = [r for r in rows if r["state"]=="visible"]
    for name in (*ROUTES,"image"):
        for mode,kind,metric in (("first","first","accuracy"),("forced","constrained","specific_top1"),
                                 ("strict","tie_sensitivity","strict_top1")):
            x = np.array([action(r,name)[mode] for r in visible])
            for f in (("vis","type","loc","singles") if mode=="first" else ("type","loc","type_loc")):
                check(abs(x[:,FIELDS[f]].prod(1).mean()-table[name,kind,f,metric])<1e-12,"score mismatch")
    for kind,names in (("trio",ac.TRIO),("repeats",ac.REPEATS)):
        x = np.asarray([[action(r,a)["first"] for a in names] for r in visible])
        for unit,v in zip(("image","question"),upper(x)):
            key = (f"oracle_{kind}_{unit}_first","first","singles","accuracy")
            check(abs(v.mean()-table[key])<1e-12,"joint upper mismatch")


def upper(values):
    """Rows are workpieces. Second axis is actions, third is questions."""
    return values.prod(axis=2).max(axis=1),values.max(axis=1).prod(axis=1)


def ceilings(rows,info):
    for mode in ("first","forced","strict","share"):
        data = np.array([[action(r,a)[mode] for a in (*ROUTES,"image")] for r in rows],float)
        for field,ix in FIELDS.items():
            if mode!="first" and field=="vis":
                continue
            x = data[:,:,ix]
            counts = x.prod(2)
            wide = counts[:,0]
            for unit,actual,repeated,pair in zip(("image","question"),upper(x[:,1:4]),
                                                upper(x[:,4:7]),upper(x[:,1:3])):
                check((actual>=pair).all() and (actual>=counts[:,-1]).all(),"infeasible upper")
                both = np.minimum(wide,actual)
                delta = actual-repeated
                yield dict(**info,mode=mode,field=field,unit=unit,n=len(rows),wide=wide.sum(),
                    near=counts[:,1].sum(),second=counts[:,2].sum(),edge=counts[:,3].sum(),
                    image=counts[:,-1].sum(),pair=pair.sum(),reachable=actual.sum(),
                    repeated=repeated.sum(),overlap=both.sum(),rescue=(actual-both).sum(),
                    lost=(wide-both).sum(),neither=(1-np.maximum(wide,actual)).sum(),
                    unique_edge=(actual-pair).sum(),real_only=delta.clip(min=0).sum(),
                    repeat_only=(-delta).clip(min=0).sum())


def paired(rows,info,draws,seed):
    arms = (ac.WIDE,ac.NEAR,"image")
    positive = np.array([r["state"]=="visible" for r in rows])
    scores = np.array([[action(r,a)["margin"] for a in arms] for r in rows])
    products = np.asarray([r["product"] for r in rows])
    for neg in ("normal","invisible","both"):
        ix = np.array([r["state"] in ("visible",neg) or neg=="both" for r in rows])
        means,rep = auc_replicates(scores[ix],positive[ix],products[ix],draws,seed)
        for i,base in enumerate(arms[:2]):
            yield dict(**info,base=base,metric="auroc_"+neg,n=int(ix.sum()),products=len(set(products[ix])),
                       before=means[i],after=means[2],delta=means[2]-means[i],up=None,down=None,
                       **interval(rep[:,2]-rep[:,i]))
    visible = [r for r in rows if r["state"]=="visible"]
    names = []
    values = []
    for mode in ("first","forced","strict","share"):
        z = np.array([[action(r,a)[mode] for a in arms] for r in visible])
        for field in ("vis","type","loc","type_loc","singles"):
            if mode!="first" and field in ("vis","singles"):
                continue
            names.append(mode+"_"+field)
            values.append(z[:,:,FIELDS[field]].prod(2))
    groups = [r["product"] for r in visible]
    for name,z in zip(names,values):
        yield from differences(z,groups,name,arms,info,draws,seed)
    for state in ("normal","invisible"):
        neg = [r for r in rows if r["state"]==state]
        z = np.asarray([[action(r,a)["alarm"] for a in arms] for r in neg])
        yield from differences(z,[r["product"] for r in neg],state+"_alarm",arms,info,draws,seed)


def differences(z,groups,name,arms,info,draws,seed):
    diff = z[:,2:3]-z[:,:2]
    rep = bootstrap(diff,groups,draws,seed)
    for i,base in enumerate(arms[:2]):
        yield dict(**info,base=base,metric=name,n=len(z),products=len(set(groups)),
                   before=z[:,i].mean(),after=z[:,2].mean(),delta=diff[:,i].mean(),
                   up=int((diff[:,i]>0).sum()),down=int((diff[:,i]<0).sum()),
                   **interval(None if rep is None else rep[:,i]))


def split(records):
    for ad in RUNS:
        for panel in (*DEVS,"pooled"):
            part = [r for r in records if r["adapter"]==ad and (r["dev"]==panel or panel=="pooled")]
            yield part,dict(adapter=ad,panel=panel)


def output(path,records):
    with path.open("x",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def freeze(root,draws,seed,out):
    records,meta = collect(root)
    ceiling,compare = [],[]
    for part,info in split(records):
        compare.extend(paired(part,info,draws,seed))
        for label in ("visible","tiny"):
            selected = [r for r in part if r["state"]=="visible" and (label=="visible" or r["tiny"])]
            ceiling.extend(ceilings(selected,dict(**info,subset=label)))
    with (out/"decisions.jsonl").open("x") as f:
        for record in records:
            print(json.dumps(record,allow_nan=False),file=f)
    output(out/"ceiling.csv",ceiling)
    output(out/"paired.csv",compare)
    return meta,["decisions.jsonl","ceiling.csv","paired.csv"]


# The decisions and all three-action bounds were frozen before loading any mask.
FROZEN = "ba727026e24e6077feb2a31c50ce2443abcbb9b4bec6b54536e9d34fd2689d11"


def foreground(pixels,cells):
    totals = np.asarray(pixels).reshape(8,2,8,2).sum((1,3)).ravel()
    check(totals.sum()>0 and totals.min()>=0,"empty mask")
    return {n:int(totals[cells[n]]) for n in NAMES}


def strata(r):
    mass = r["mass"]
    yield "all"
    if mass["primary"]:
        yield "hit"
        if mass["near"]:
            yield "hit_near_extra"
    else:
        yield "miss"
        if mass["second"]:
            yield "miss_second_hit"
        if mass["near"]:
            yield "miss_near_hit"
        if not any(mass.values()):
            yield "all_missed"


def touch(root,frozen,out,draws,seed):
    from .selection_audit import mask
    summary = read(frozen/"summary.json")
    check(summary["scores"]==RUNS and summary["outputs"]["decisions.jsonl"]==FROZEN
          and all(digest(frozen/f)==h for f,h in summary["outputs"].items()),"unfrozen stage one")
    files = []
    views = load_panels(root/"manifests",DEVS,1,files)
    with (frozen/"decisions.jsonl").open() as stream:
        records = [r for r in map(json.loads,stream) if r["state"]=="visible"]
    plans = {}
    for r in records:
        stable(plans,r["view"],r["cells"],"different actions")
    positives = [r for rows in views.values() for r in rows if r["visibility"]=="visible"]
    check(len(positives)==len(plans)==192 and len(records)==384 and
          set(plans)=={r["view_id"] for r in positives},"mask eligibility")
    masses,receipt = {},[]
    for r in positives:
        vid = r["view_id"]
        counts = foreground(mask(r),plans[vid])
        masses[vid] = counts,r["mask_pixels"]
        receipt.append(dict(view=vid,group=r["group_id"],mask_sha256=r["mask_sha256"],
                       area=r["mask_pixels"],**{n+"_cell":i for n,i in plans[vid].items()},**counts))
    for r in records:
        r["mass"],r["area"] = masses[r["view"]]
    stats,changed = [],[]
    for part,info in split(records):
        bins = defaultdict(list)
        for r in part:
            for subset in strata(r):
                bins[subset].append(r)
        for subset,items in bins.items():
            meta = dict(**info,subset=subset)
            groups = [r["product"] for r in items]
            for name in ("near","second","edge","ratio","image"):
                picked = [r[name].removeprefix("action_") if name in ("ratio","image") else name
                          for r in items]
                stats.append(dict(**meta,policy=name,n=len(items),products=len(set(groups)),
                    chose_second=picked.count("second"),
                    extra_hit=sum(r["mass"][a]>0 for r,a in zip(items,picked)),
                    mean_extra=np.mean([r["mass"][a]/r["area"] for r,a in zip(items,picked)])))
            pairs = ((ac.NEAR,ac.SECOND),(ac.NEAR,"image"),(ac.SECOND+"_repeat",ac.SECOND),
                     (ac.NEAR+"_repeat",ac.NEAR))
            for left,right in pairs:
                for mode in ("first","forced","strict"):
                    scores = np.asarray([[action(r,n)[mode] for n in (left,right)] for r in items])
                    for field in (("vis","type","loc","singles") if mode=="first" else ("type","loc","type_loc")):
                        v = scores[:,:,FIELDS[field]].prod(2)
                        d = v[:,1]-v[:,0]
                        reps = bootstrap(d[:,None],groups,draws,seed)
                        changed.append(dict(**meta,n=len(items),products=len(set(groups)),base=left,arm=right,
                            mode=mode,field=field,before=v[:,0].sum(),after=v[:,1].sum(),
                            up=int((d>0).sum()),down=int((d<0).sum()),delta=d.mean(),
                            **interval(None if reps is None else reps[:,0])))
    output(out/"masks.csv",receipt)
    output(out/"transfer.csv",stats)
    output(out/"transitions.csv",changed)
    return dict(frozen=str(frozen),parent_sha256=digest(frozen/"summary.json"),decisions=FROZEN,
                files=files),["masks.csv","transfer.csv","transitions.csv"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--frozen",type=Path)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="" and a.bootstrap>0 and a.seed>=0
          and a.out.resolve().is_relative_to(root/"scores"),"audit settings")
    a.out.mkdir()
    if a.frozen:
        meta,paths = touch(root,a.frozen,a.out,a.bootstrap,a.seed)
    else:
        meta,paths = freeze(root,a.bootstrap,a.seed,a.out)
    files = ("action_ceiling","action_score","budget_curve","score_io","control_score","field_order",
             "score_compare","score","selection_audit","data")
    summary = dict(**meta,command=sys.argv,scores=RUNS,bootstrap=a.bootstrap,seed=a.seed,
        code={f:digest(Path(__file__).with_name(f+".py")) for f in files},
        outputs={p:digest(a.out/p) for p in paths})
    with (a.out/"summary.json").open("x") as f:
        json.dump(summary,f,allow_nan=False,indent=2)
    print(digest(a.out/"summary.json"),a.out/"summary.json")


if __name__=="__main__":
    main()
