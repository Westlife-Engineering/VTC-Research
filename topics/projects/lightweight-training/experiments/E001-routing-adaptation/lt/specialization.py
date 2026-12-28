"""A3. Paired specialization, route and budget effects on a fixed A2 exposure schedule."""
import argparse
import ast
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import field_order as fo
from .control_score import digest, read, stable, run_predictions
from .exposure_audit import LOCKS
from .key_access_audit import metrics
from .score import bootstrap
from .score_compare import auc_replicates
from .score_io import FIELDS, check, load_manifest, unique_keys
from .swap_brief import EXP, receipt

BUDGETS = (16,64)
ROUTES = ("wide","div","global","pool")
MIX = {"mixed":("global","div","pool"),"wideMix":("wide","div","pool")}
TRAIN = (*ROUTES,*MIX)
PANEL = "a2_stratified_3072"
A2 = {(64,"wide"):"wide",(16,"wide"):"wide16",(64,"mixed"):"stratified",
      (64,"div"):"div",(64,"global"):"global"}
PLANS = {"a3":"3403f76ef549d63151f9e68b387abee9ad54397641aa280b5173cdac15543895",
         "a2-controls":"397661dde397a6d30288c5dd7d09bb0cd9b0cc13bb72055393bbaa38a7a08ba7",
         "a2-low":"57e14308aba79b26087f9b7157b9fd3d1d568b6fbad5516dbeb395b7d81d436f",
         "a2-cross":"678caf480bc7a87add7fc0f65455e78821848a97c7ccd935314e86209ea368aa"}
INITIAL = "7bbdb32f3fb790c6d3a1978c1e477c140893f524d9cf53facb28c95a998ce8ef"


def grid():
    out = {}
    for t in BUDGETS:
        for m in TRAIN:
            for b in BUDGETS:
                if (t,m) in A2 and (b,m)!=(16,"global"):
                    label = f"A2-{'low' if b==16 else 'dev'}-{A2[t,m]}-384"
                else:
                    label = f"A3-dev{b}-{t}-{m}"
                out[label] = t,m,b
    return out


def ancestors(root):
    wanted = {label for label in grid() if label.startswith("A2-")}
    runs = {}
    for card in (EXP/"results/runs").glob("*.json"):
        entry = read(card)
        label = entry.get("label")
        if label in wanted and entry["status"]=="passed":
            check(label not in runs, "ambiguous historical label")
            runs[label] = root/"runs"/card.stem
    check(runs.keys()==wanted, "missing A2 registration")
    return [runs[k] for k in sorted(runs)]


def jobs():
    table = {}
    for name,h in PLANS.items():
        p = EXP/"configs"/(name+".json")
        check(digest(p)==h,"plan mismatch")
        plan = read(p)
        for j in plan["jobs"]:
            table[j["label"]] = dict(plan["common"],**j)
    return table


def shared(c,locks):
    check((c["side"],c["slots"],c["ref_k"],c["taps"],c["start"],c["stop"],c["stride"])==
          (448,[0],[16],[16],0,None,1) and c["arch"]=="m512" and c["deterministic"]
          and c["require_cache"] and c["seed"]==42, "different protocol")
    runtime = {"commit","parents","source_dir","source_hash","soft_limit","timeout_seconds"}
    vary = {"label","k","routes","adapter","init","init_sha256"}
    stable(locks,c["action"],{k:v for k,v in c.items() if k not in runtime|vary},"Run settings")
    for key in ("model_revision","dataset_revision","env_hash","precision","attention"):
        stable(locks,key,c[key],"host")
    src = Path(c["source_dir"])
    check(digest(src/"sha256.json")==c["source_hash"],"source")
    files = read(src/"sha256.json")
    for module,names in (("worker",{"task_ce","optimizer"}),("host",{"Adapter","Text","template","pack","logits"})):
        file = "lt/"+module+".py"
        check(digest(src/file)==files[file],"source module")
        nodes = {node.name:ast.dump(node) for node in ast.walk(ast.parse((src/file).read_text()))
                 if getattr(node,"name",None) in names}
        check(nodes.keys()==names,"missing core functions")
        stable(locks,module,nodes,"training or host implementation")


def slot(s,route,k):
    idx,m = s["idx"],s["meta"]
    check(set(s)=={"idx","meta","sources","feature_sha256"} and m["name"]==route
          and m["hw"]==[16,16] and m["k"]==len(idx)==k and len(bytes.fromhex(s["feature_sha256"]))==32
          and idx==sorted(set(idx)) and 0<=min(idx)<=max(idx)<256, "layout or feature")
    if route=="pool":
        width = {16:4,64:2}[k]
        sources = [[i*16+j for i in range(y,y+width) for j in range(x,x+width)]
                   for y in range(0,16,width) for x in range(0,16,width)]
    else:
        sources = [[i] for i in idx]
    check(idx==[g[0] for g in sources] and s["sources"]==sources,"source grid")
    return s["feature_sha256"],tuple(idx)


def train_run(path,t,m,panel,tok,plan,locks):
    import torch
    from .host import Adapter
    from .learn import model_hash
    c,ledger,ev = receipt(path,"train")
    label = "A2-"+A2[t,m] if (t,m) in A2 else f"A3-{t}-{m}"
    routes = MIX.get(m,(m,))
    shared(c,locks)
    check(ev["label"]==label and all(c[n]==v for n,v in plan[label].items())
          and c["manifests"]=={str(path.parent.parent/"manifests"/(PANEL+".jsonl")):LOCKS[PANEL]}
          and list(routes)==c["routes"] and c["k"]==t and not {"init","resume","adapter"}&c.keys(),
          "training recipe")
    hashes = {n:digest(path/n) for n in ("step-00000.pt","step-00384.pt","stream.json","updates.jsonl",
                                        "inputs.jsonl.gz","result.json","request.json","exit.json")}
    check(all(ledger[n]["sha256"]==h for n,h in hashes.items())
          and read(path/"request.json")["config_sha256"]==ev["config"],"training receipt")
    r = read(path/"result.json")
    check(r["complete"] and r["stream"]==hashes["stream.json"] and r["initial_step"]==0
          and r["step"]==r["total_steps"]==384 and r["trainable"]==3674112
          and r["teacher_calls"]==r["cache_writes"]==0 and r["cache_hits"]==6144
          and r["training_routes"]=={n:3072//len(routes) for n in routes}, "exposure")
    model = Adapter("m512")
    for step in (0,384):
        state = torch.load(path/f"step-{step:05}.pt",map_location="cpu",weights_only=False)
        model.load_state_dict(state["weights"],strict=True)
        stable(locks,("optimizer",step),state["opt"]["param_groups"],"AdamW settings")
        check(state["step"]==step and state["stream"]==r["stream"] and state["arch"]=="m512"
              and model_hash(model)==(r["model_hash"] if step else INITIAL),"model endpoint")
    ce = []
    lengths = np.empty((len(panel),3),int)
    with gzip.open(path/"inputs.jsonl.gz") as f:
        for i,(row,request,line) in enumerate(zip(panel,read(path/"stream.json"),f,strict=True)):
            n = routes[i%len(routes)]
            qs = [row["questions"][field] for field in FIELDS[:3]]
            expected = dict(i=i,epoch=0,view_id=row["view_id"],route=n,k=t,supports=row["support_view_ids"],
                            qids=[q["question_id"] for q in qs])
            x = json.loads(line,object_pairs_hook=unique_keys)
            check(expected==request and all(x[a]==b for a,b in expected.items()) and x["step"]==i//8
                  and len(x["ce"])==3 and x["lengths"]==[fo.tokens(tok,q["prompt"],1)[-1]+14+t for q in qs],
                  "training order, supervision or packed length")
            ref,query = x["slots"]
            stable(locks,("ref",expected["supports"][0]),slot(ref,"pool",16),"training reference")
            stable(locks,("query",i,t,n),slot(query,n,t),"shared training layout and content")
            lengths[i] = x["lengths"]
            ce.append(x["ce"])
    step_ce = np.asarray(ce).reshape(384,8,3).mean(axis=(1,2))
    for i,(v,line) in enumerate(zip(step_ce,(path/"updates.jsonl").read_bytes().splitlines(),strict=True)):
        u = json.loads(line)
        check(u["step"]==i+1 and u["lr"]==1e-4 and u["grad"]>0 and abs(u["ce"]-v)<1e-6,"updates")
    return dict(**ev,t=t,train=m,hashes=hashes,weights=r["model_hash"],routes=r["training_routes"],
                lengths=np.unique(lengths,axis=0).tolist(),packed_total=int(lengths.sum()),
                optimizer_s=r["optimizer_s"],wall_s=r["wall_s"],source=c["source_hash"])


def observation(row,pred):
    y = metrics(row,pred)
    if row["visibility"]=="visible":
        y.update(joint_strict=y["type_strict"] and y["loc_strict"],
                 joint_fractional=y["type_fractional"]*y["loc_fractional"],
                 joint_actual=y["type_hit"] and y["loc_hit"])
    return y


def load(root,new_runs):
    """An explicit None is reserved for the A2-only integration test."""
    from tokenizers import Tokenizer
    paths, pending, plan = ancestors(root), grid(), jobs()
    if new_runs is not None:
        paths.extend(new_runs)
    files = []
    training,_,_ = load_manifest(root/"manifests"/(PANEL+".jsonl"),FIELDS,files,1)
    check(files[-1]["sha256"]==LOCKS[PANEL] and len(training)==3072,"train manifest")
    panels = fo.load_panels(root/"manifests",("dev1","dev2"),1,files)
    rows = [dict(row,panel=n) for n in panels for row in panels[n]]
    check(len({r["group_id"] for r in training+rows})==3456 and
          {r["support_group_ids"][0] for r in training}.isdisjoint(r["support_group_ids"][0] for r in rows),
          "group separation")
    check(digest(fo.TOKENIZER)==read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],"tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    locks, trained, evals, arms = {}, {}, [], {}
    for path in paths:
        check(path.resolve()==root/"runs"/path.name, "Run path")
        c,_,ev = receipt(path,"eval")
        label = ev["label"]
        check(label==c["label"] and label in pending,"unknown or repeated evaluation")
        t,m,b = pending.pop(label)
        if label.startswith("A2-"):
            check(all(c[n]==v for n,v in plan[label].items()),"A2 evaluation")
        else:
            check(c["adapter"]==f"a3d{b}_{t}_{m.lower()}" and set(c["routes"])==set(ROUTES)
                  and len(c["routes"])==4,"A3 adapter or routes")
        shared(c,locks)
        init = Path(c["init"])
        check(c["panels"]==list(panels) and c["micro_eval"]==4 and c["fields"]==list(FIELDS)
              and c["k"]==b and init.name=="step-00384.pt" and init.parent.parent==root/"runs"
              and init.parent.name in c["parents"],"deployment")
        if (t,m) not in trained:
            trained[t,m] = train_run(init.parent,t,m,training,tok,plan,locks)
        tr = trained[t,m]
        check(tr["run"]==init.parent.name and tr["hashes"][init.name]==c["init_sha256"],"train identity")
        # A2 dev64 includes full at K256. Validate it but never compare it on the K64 grid.
        selected = {c["adapter"]+"/"+n for n in c["routes"]}
        run = run_predictions(path,panels,1,selected,defaultdict(dict),defaultdict(lambda:defaultdict(dict)),files)
        check(run["protocol"]["weights"]==tr["weights"],"deployed weights")
        stable(locks,"template",run["protocol"]["template_sha256"],"template")
        table = {r:[] for r in ROUTES}
        invalid = Counter()
        with gzip.open(path/"layouts.jsonl.gz") as layout, (path/"pred.jsonl").open() as stream:
            for i,r in enumerate(rows):
                for j,n in enumerate(c["routes"]):
                    trace = json.loads(next(layout))
                    ref,slot_q = trace["slots"]
                    k = 256 if n=="full" else b
                    stable(locks,("ref",r["support_view_ids"][0]),slot(ref,"pool",16),"reference")
                    stable(locks,("eval",i,k,n),slot(slot_q,n,k),"selected inputs across weights")
                    pred = {}
                    for field,pos in zip(FIELDS,trace["positions"],strict=True):
                        q = r["questions"][field]
                        p = json.loads(next(stream))
                        expected = fo.positions(fo.tokens(tok,q["prompt"],1),trace["slots"],16)
                        check(expected==(pos,p["length"]) and p["layout_id"]==i*len(c["routes"])+j
                              and p["question_id"]==q["question_id"] and p["adapter"]==c["adapter"]
                              and p["route"]==n and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"],
                              "positions, order, length or first symbol")
                        pred[q["question_id"]] = p
                        invalid[n] += p["pred"] not in q["letters"]
                    if n!="full":
                        table[n].append(observation(r,pred))
            check(not layout.read() and not stream.read(),"unexpected tail")
        for n in ROUTES:
            check(len(table[n])==384,"missing cell")
            arms[t,m,b,n] = table[n]
        evals.append(dict(t=t,train=m,b=b,adapter=c["adapter"],invalid=invalid,receipt=ev,record=run))
    check(len(arms)==(36 if new_runs is None else 96) and (new_runs is None or not pending),"missing runs")
    return rows,arms,dict(files=files,training=list(trained.values()),evals=evals,plans=PLANS,initial=INITIAL)


def contrasts(cells):
    """Each difference is first minus second. Two crossed differences use +,-,-,+."""
    idx = {key:i for i,key in enumerate(cells)}
    plan = {}
    def add(kind,t,m,b,n):
        choices = [a if isinstance(a,tuple) else (a,) for a in (t,m,b,n)]
        from itertools import product
        terms = list(product(*choices))
        if all(i in idx for i in terms):
            key = (kind,*("-".join(map(str,v)) for v in choices))
            plan[key] = [idx[i] for i in terms]
    for t in BUDGETS:
        for b in BUDGETS:
            for alt in ("mixed","wideMix","div"):
                for n in ("wide","div"):
                    add("specialize",t,("wide",alt),b,n)
                add("route_interaction",t,("wide",alt),b,("wide","div"))
            for n in ("wide","div"):
                add("swap_global",t,("wideMix","mixed"),b,n)
            for n in ("div","global","pool"):
                add("other_specialist",t,(n,"mixed"),b,n)
                if n!="global":
                    add("other_specialist",t,(n,"wideMix"),b,n)
            if t==b:
                for n in ("pool","global"):
                    for m in ("mixed","wideMix"):
                        add("transfer",t,("wide",m),b,n)
    for m in TRAIN:
        for n in dict.fromkeys(("wide","div",m) if m in ROUTES else ("wide","div")):
            for b in BUDGETS:
                add("train_budget",BUDGETS,m,b,n)
                add("deploy_budget",b,m,BUDGETS,n)
            add("budget_interaction",BUDGETS,m,BUDGETS,n)
    return plan


def movement(x,joint,actual):
    """On changed three-answer hits, retain both directions and partition by attribute evidence."""
    a,b = x.T.astype(bool)
    stable_joint = joint.all(1)
    out = {}
    for name,mask in (("gain",a&~b),("loss",b&~a)):
        out[name] = int(mask.sum())
        out[name+"_both_unique"] = int(sum(mask & stable_joint))
        out[name+"_unique_switch"] = int(sum(mask & joint[:,int(name=="loss")] & ~stable_joint))
        out[name+"_only_vis"] = int(sum(mask & actual.all(1)))
    return out


def summarize(rows,arms,draws,seed):
    cells = list(arms)
    plan = contrasts(cells)
    specs = list(plan)
    coef = np.zeros((len(plan),len(cells)))
    for i,ids in enumerate(plan.values()):
        coef[i,ids] = [1,-1] if len(ids)==2 else [1,-1,-1,1]
    tables = dict(levels=[],effects=[],singles=[])
    def summarize_one(panel,group,metric,ids,values,auc=False):
        products = [rows[i]["category"] for i in ids]
        positive = [rows[i]["visibility"]=="visible" for i in ids]
        if auc:
            center,reps = auc_replicates(values,positive,products,draws,seed)
        else:
            center,reps = values.mean(0),bootstrap(values,products,draws,seed)
        head = dict(panel=panel,subset=group,metric=metric,n=len(ids),products=len(set(products)),
                    visible=sum(positive),draws=0 if reps is None else len(reps))
        for table,keys,point,dist in (("levels",cells,center,reps),
                                       ("effects",specs,coef@center,None if reps is None else reps@coef.T)):
            bounds = np.percentile(dist,[2.5,97.5],axis=0) if dist is not None else None
            for j,key in enumerate(keys):
                kind,t,m,b,n = ("level",*key) if table=="levels" else key
                up = down = None
                if table=="effects" and not auc:
                    v = values[:,plan[key]]@coef[j,plan[key]]
                    up,down = int(sum(v>0)),int(sum(v<0))
                tables[table].append(dict(**head,kind=kind,train_k=t,train=m,deploy_k=b,route=n,
                                          value=float(point[j]),up=up,down=down,
                                          lo=None if bounds is None else float(bounds[0,j]),
                                          hi=None if bounds is None else float(bounds[1,j])))
    for panel in ("dev1","dev2","pooled"):
        base = [i for i,r in enumerate(rows) if r["panel"]==panel or panel=="pooled"]
        def matrix(ids,metric):
            return np.array([[arms[c][i][metric] for c in cells] for i in ids],float)
        for subset in ("visible","normal","invisible"):
            ids = [i for i in base if rows[i]["visibility"]==subset]
            names = ["vis_alarm","vis_score","type_alarm","loc_alarm"]
            if subset=="visible":
                names += ["type_hit","loc_hit","joint_actual","singles","joint_concrete","joint_strict",
                          "joint_fractional","type_strict","loc_strict","type_margin","loc_margin",
                          "type_score","loc_score"]
                triples = matrix(ids,"singles")
                unique = matrix(ids,"joint_strict").astype(bool)
                actual = matrix(ids,"joint_actual").astype(bool)
                for (kind,t,m,b,n),pair in plan.items():
                    if len(pair)==2:
                        tables["singles"].append(dict(panel=panel,kind=kind,train_k=t,train=m,deploy_k=b,
                            route=n,n=len(ids),**movement(triples[:,pair],unique[:,pair],actual[:,pair])))
            for name in names:
                summarize_one(panel,subset,name,ids,matrix(ids,name))
        for neg in ("normal","invisible","both"):
            ids = [i for i in base if neg=="both" or rows[i]["visibility"] in ("visible",neg)]
            summarize_one(panel,neg,"auroc",ids,matrix(ids,"vis_score"),True)
    return tables


def main():
    from .pixel_audit import save
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",nargs=15,type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=4,"CPU only")
    check(not a.out.exists() and a.out.resolve().parent==root/"scores" and a.bootstrap>0 and a.seed>=0,"output")
    rows,arms,meta = load(root,a.runs)
    tables = summarize(rows,arms,a.bootstrap,a.seed)
    meta.update(argv=sys.argv[1:],seed=a.seed,bootstrap=a.bootstrap,code=digest(Path(__file__)),
                dependencies={n:digest(EXP/"lt"/(n+".py")) for n in ("field_order","control_score","score_io",
                    "score","score_compare","key_access_audit","swap_brief","pixel_audit","exposure_audit")})
    save(a.out,tables,meta)
    print(a.out,digest(a.out/"summary.json"),len(arms))


if __name__=="__main__":
    main()
