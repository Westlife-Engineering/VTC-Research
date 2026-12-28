"""J2 matched-pair supervision and independent B1 responses on the two ordinary development panels."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from . import attribute_response as ar, field_order as fo, matched_objectives as mo
from .control_score import digest, load_panels, read, stable
from .evidence import Comparison
from .host import Adapter, tensor_hash
from .learn import model_hash, stream
from .locks import ROOT, disk
from .matched_train import grouped_pairs
from .score_io import check, NONE, unique_keys
from .swap_brief import EXP, receipt

PLANS = {"j2":"c5df5fb030c04a2521b6a550dd7285b12e48d068f41b6e692bb9a18dec688188",
         "j2-dev":"78f07257a0197eab195d8dd2e18a7671893a8ecc935f0828206156a9845c9342"}
FIELDS = ("vis","type","loc")
KEYS = tuple(f"{arch}-{mode}" for arch in ("map","peak") for mode in mo.MODES)
HISTORY = ROOT/"runs/20261227T215041Z-gpu41-4f869ae0965a488aa2439fa1b922f168"
TUNE = ROOT/"manifests/j2_matched_384.jsonl"


def plans(name):
    path = EXP/"configs"/(name+".json")
    check(digest(path)==PLANS[name],"J2 plan changed")
    c = read(path)
    jobs = {j["label"].removeprefix(c["batch"].replace(".","-")+"-"):dict(c["common"],**j)
            for j in c["jobs"]}
    check(tuple(jobs)==KEYS and len(c["jobs"])==8,"J2 arms")
    return jobs


def verify(c,job,locks):
    check(all(c[k]==v for k,v in job.items()) and c["slots"]==[0] and c["ref_k"]==c["taps"]==[16]
          and (c["side"],c["start"],c["stop"],c["stride"])==(448,0,None,1)
          and Path(c["init"]).parent.name in c["parents"] and not c.get("resume"),"J2 job mismatch")
    stable(locks,"protocol",[c[k] for k in ("model_revision","dataset_revision","precision","attention",
           "env_hash","seed")],"host")
    stable(locks,("source",c["action"]),c["source_hash"],"source")
    src = Path(c["source_dir"])
    check(digest(src/"sha256.json")==c["source_hash"],"source ledger")
    hashes = read(src/"sha256.json")
    for mod in ("host","worker","learn","evidence","matched_objectives","matched_train"):
        key = "lt/"+mod+".py"
        check(digest(src/key)==hashes[key],"code drift")
        if mod.startswith("matched"):
            check(digest(EXP/key)==hashes[key],"objective changed")


def penalty(mode,x,y):
    if mode=="task":
        return 0.
    if mode=="point":
        return .5*(np.logaddexp(0,-x)+np.logaddexp(0,-y))
    if mode=="difference":
        return np.logaddexp(0,-.5*(x+y))
    check(mode=="weak","unknown objective")
    return np.logaddexp(0,np.logaddexp(-x,-y)-np.log(2.))


def coefficient(meta,mode):
    g = meta["gradients"]
    if mode=="task":
        check(not g and meta["weight"]==0,"unexpected scale")
        return 0.
    check([v["batch"] for v in g]==list(range(3)) and meta["beta"]==.3 and
          all(abs(v["cosine"])<=1.000001 for v in g),"probe")
    med = {k:float(np.median([v["norms"][k] for v in g])) for k in ("task",mode)}
    w = min(1.,.3*med["task"]/(med[mode]+1e-8))
    check(med==meta["grad_medians"] and min(med.values())>0 and
          meta["weight"]==meta["all_weights"][mode]==w,"scale mismatch")
    return w


def audit_batch(batch,items,mode,tok,feature,locks):
    total,changed = 0.,0
    for j in range(0,8,2):
        a,b = batch[j:j+2]
        left,right = items[j:j+2]
        varying = {f for f in FIELDS if ar.swap.truth(a,f)!=ar.swap.truth(b,f)}
        margins = left["pair_margins"]
        check(margins.keys()==varying and margins==right["pair_margins"] and
              len(varying)==mo.COUNTS[a["pair_kind"]],"differing fields")
        changed+=len(varying)
        loss = sum(penalty(mode,*v) for v in margins.values())/8
        check(abs(left["contribution"]-loss)<2e-6 and right["contribution"]==0,"pair contribution")
        total+=loss
    check(changed==8,"incorrect supervision")
    for r,it in zip(batch,items,strict=True):
        v = r["view_id"]
        ref,q = it["slots"]
        idx = q["idx"]
        expected = [fo.positions(fo.tokens(tok,r["questions"][f]["prompt"],1),it["slots"],16)[1] for f in FIELDS]
        check(it["lengths"]==expected and it["step"]==r["pair_batch"] and it["contrast"]==mode
              and len(it["ce"])==3 and np.isfinite(it["ce"]).all() and min(it["ce"])>=0 and
              ref["meta"]["name"]=="pool" and len(ref["idx"])==16 and len(idx)==64 and
              q["sources"]==[[x] for x in idx] and q["meta"]["name"]=="wide" and
              q["meta"]["evidence"]==feature and q["meta"]["control"]=="aligned" and
              all(len(bytes.fromhex(q[k]))==32 for k in ("feature_sha256","extra_sha256","adapted_sha256")),
              "training input")
        stable(locks,("raw",v),(ref,idx,q["feature_sha256"],q["meta"]["selected_wide"]),"raw features")
        stable(locks,("extra",feature,v),q["extra_sha256"],"within-feature input")
        if not it["step"]:
            stable(locks,("start",v),(q["adapted_sha256"],it["ce"],it["pair_margins"]),"initial response")
    return float(np.mean([it["ce"] for it in items])),float(total)


def states(d,feature,r,base,locks):
    model = Comparison(Adapter("m512"),feature)
    active = [p for p in model.parameters() if p.requires_grad]
    check(sum(p.numel() for p in active)==r["trainable"],"trainable count")
    hashes = {}
    for step in (0,24,48):
        s = torch.load(d/f"step-{step:05d}.pt",map_location="cpu",weights_only=False)
        check(s["step"]==step and s["stream"]==r["stream"] and s["arch"]==model.name and
              sum(len(p["params"]) for p in s["opt"]["param_groups"])==len(active),"state")
        model.load_state_dict(s["weights"])
        check(all(v.dtype==base[k].dtype and torch.equal(v,base[k]) for k,v in model.base.state_dict().items()),
              "A2 moved")
        hashes[step]=model_hash(model)
        if not step:
            stable(locks,("initial",feature),hashes[step],"initial model")
            stable(locks,"map down",[tensor_hash(v) for v in model.down.parameters()],"initial map")
            check(not any(v.count_nonzero() for v in model.up.parameters()),"nonzero residual")
        if feature=="ctx_peak":
            check(bool(model.content_up.weight.count_nonzero())==bool(step),"content projection")
    check(r["model_hash"]==hashes[48],"trained weights")
    return hashes


def training():
    jobs,dev = plans("j2"),plans("j2-dev")
    path = Path(jobs[KEYS[0]]["init"])
    _,ev,origin = receipt(path.parent,"train")
    sha = digest(path)
    check(origin["label"]=="A2-original" and sha==ev[path.name]["sha256"] and digest(TUNE)==mo.LOCK,
          "training lineage")
    start = torch.load(path,map_location="cpu",weights_only=False)
    check(start["arch"]=="m512" and start["step"]==192,"initial checkpoint")
    rows = [json.loads(x,object_pairs_hook=unique_keys) for x in TUNE.read_text().splitlines()]
    grouped_pairs(rows)
    check(digest(fo.TOKENIZER)==read(ROOT/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],"tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    locks,results = {},{}
    for key,job in jobs.items():
        d = Path(dev[key]["init"]).parent
        c,ledger,info = receipt(d,"train")
        verify(c,job,locks)
        mode,feature = c["contrast"],c["feature"]
        check(c["label"]==info["label"] and c["init_sha256"]==sha and c["manifests"]=={str(TUNE):mo.LOCK},
              "training locks")
        names = ["contrast.json","stream.json","result.json","inputs.jsonl.gz","updates.jsonl"]
        for f in names+[f"step-{i:05d}.pt" for i in (0,24,48)]:
            check(ledger[f]["sha256"]==digest(d/f),"training receipt "+f)
        r,meta = read(d/"result.json"),read(d/"contrast.json")
        w = coefficient(meta,mode)
        check(r["complete"] and r["step"]==r["total_steps"]==48 and
              r["initial_step"]==r["cache_writes"]==r["teacher_calls"]==0 and
              r["training_routes"]=={"wide":384} and r["cache_hits"]==768+16*len(meta["gradients"]) and
              r["contrast"]==mode==meta["mode"] and r["contrast_weight"]==w and
              r["stream"]==digest(d/"contrast.json") and meta["stream"]==digest(d/"stream.json") and
              meta["manifest"]==mo.LOCK and meta["source"]==digest(Path(mo.__file__)) and meta["lr"]==c["lr"],
              "optimizer schedule or provenance")
        hashes = states(d,feature,r,start["weights"],locks)
        check(hashes[0]==meta["initial"],"initial weights")
        order = stream(rows,c)
        stable(locks,"stream",meta["stream"],"training order")
        with gzip.open(d/"inputs.jsonl.gz") as fp:
            items = [json.loads(x,object_pairs_hook=unique_keys) for x in fp]
        updates = [json.loads(x,object_pairs_hook=unique_keys) for x in (d/"updates.jsonl").read_text().splitlines()]
        check(len(updates)==48 and order==read(d/"stream.json")==[{k:i[k] for k in order[0]} for i in items],
              "stream replay")
        for i,u in enumerate(updates):
            sl = slice(i*8,i*8+8)
            ce,p = audit_batch(rows[sl],items[sl],mode,tok,feature,locks)
            check(u["step"]==i+1 and u["lr"]==.001 and u["contrast_weight"]==w and
                  u["grad"]>=u["up"]>0 and abs(u["ce"]-ce)<2e-6 and abs(u["penalty"]-p)<2e-6
                  and abs(u["objective"]-ce-w*p)<3e-6,"objective")
        check(abs(r["mean_ce"]-np.mean([u["ce"] for u in updates]))<1e-7,"mean CE")
        results[key]=dict(**info,models=hashes,trainable=r["trainable"],scale=w,mean_ce=r["mean_ce"],
                          source=c["source_hash"],contrast=r["stream"],final=ledger["step-00048.pt"]["sha256"])
    return dict(base=origin,init=sha,manifest=mo.LOCK,stream=locks["stream"],runs=results),locks,rows


def load():
    train,locks,tune = training()
    dev = plans("j2-dev")
    cards = defaultdict(list)
    for path in (EXP/"results/runs").glob("*.json"):
        c = read(path)
        if c["status"]=="passed":
            cards[c["label"]].append(ROOT/"runs"/path.stem)
    dirs = []
    for key,job in dev.items():
        d, = cards[job["label"]]
        c,_,info = receipt(d,"eval")
        verify(c,job,locks)
        parent = train["runs"][key]
        check(info["label"]==c["label"] and c["init_sha256"]==parent["final"] and
              read(d/"result.json")["weights"]==parent["models"][48],"deployment parent")
        dirs.append(d)
    check(cards["E2-B1-map"]==[HISTORY] and receipt(HISTORY,"eval")[0]["adapter"]=="e1_map","E1 reference")
    visible,rev,pred,meta = ar.collect(ROOT,dirs+[HISTORY])
    check(not any(r["missing_adapted"] for r in meta["runs"][:-1]),"missing adapter hashes")
    panels = load_panels(ROOT/"manifests",ar.DEV,1,[])
    rows = [r for p in ar.DEV for r in panels[p]]
    check(len(rows)==len({r["group_id"] for r in rows})==len(rev)==384 and
          [r["view_id"] for r in visible]==[r["view_id"] for r in rows if r["visibility"]=="visible"] and
          all({r[k] for r in rows}.isdisjoint(r[k] for r in tune) for k in ("group_id","image_sha256")),
          "panel isolation")
    records = {k:pred[1,job["adapter"]] for k,job in dev.items()}
    records["E1-map"] = pred[1,"e1_map"]
    return rows,rev,records,dict(training=train,evaluations=meta)


def decoded(rows,rev,pred,field):
    menu = ar.swap.MENUS[field]
    target = np.array([menu.index(ar.swap.truth(r,field)) for r in rows])
    z = np.empty((len(rows),2,len(menu)))
    answer = np.full((len(rows),2),-1)
    for i,row in enumerate(rows):
        for j,r in enumerate((row,rev[row["view_id"]])):
            q = r["questions"][field]
            p = pred[q["question_id"]]
            scores = dict(zip(p["option_order"],p["logits"],strict=True))
            check(scores.keys()==set(menu),"inconsistent candidates")
            z[i,j] = [scores[a] for a in menu]
            if p["pred"] in q["letters"]:
                answer[i,j] = menu.index(q["option_ids"][p["pred"]])
    actual = answer==target[:,None]
    alarms = (answer!=-1)&(answer!=menu.index("No" if field=="vis" else NONE))
    metrics = dict(actual=actual.mean(1),actual_both=actual.all(1),invalid=(answer<0).mean(1),
                   alarm=alarms.mean(1),alarm_both=alarms.all(1))
    if field!="vis":
        concrete = z.copy()
        concrete[:,:,menu.index(NONE)] = -np.inf
        def correct(x):
            own = x[np.arange(len(x)),target]
            rival = x.copy()
            rival[np.arange(len(x)),target] = -np.inf
            return own>rival.max(1)
        metrics["unique_mean"]=correct(concrete.mean(1))
        metrics["unique_both"]=correct(concrete[:,0])&correct(concrete[:,1])
    return target,z,metrics


def joint(fields):
    p = {k:v[2] for k,v in fields.items()}
    return dict(singles=p["vis"]["actual_both"]&p["type"]["actual_both"]&p["loc"]["actual_both"],
                attributes=p["type"]["actual_both"]&p["loc"]["actual_both"],
                unique_mean=p["type"]["unique_mean"]&p["loc"]["unique_mean"],
                unique_both=p["type"]["unique_both"]&p["loc"]["unique_both"])


def edges(rows,rev,field):
    from itertools import combinations
    pairs = defaultdict(list)
    for i,j in combinations(range(len(rows)),2):
        a,b = rows[i],rows[j]
        if any(a[k]!=b[k] for k in ("category","camera")) or a["support_view_ids"][0]!=b["support_view_ids"][0]:
            continue
        if ar.swap.truth(a,field)==ar.swap.truth(b,field):
            continue
        if a["visibility"]!="visible":
            a,b,i,j = b,a,j,i
        check(a["visibility"]=="visible","unexpected category")
        kind = {"visible":"VV","normal":"VN","invisible":"VI"}[b["visibility"]]
        pairs[kind].append((i,j))
        if kind=="VV":
            other = "loc" if field=="type" else "type"
            if ar.swap.truth(a,other)==ar.swap.truth(b,other):
                pairs["same_"+other].append((i,j))
    for kind,items in pairs.items():
        idx = np.array(items,int)
        yield kind,"common",idx,np.ones((len(idx),2,2),bool)
        if kind.startswith("same_"):
            continue
        same,exact = [],[]
        for i,j in items:
            def qs(r):
                return [v["questions"][field] for v in (r,rev[r["view_id"]])]
            a,b = qs(rows[i]),qs(rows[j])
            truths = [a[0]["semantic_answer"],b[0]["semantic_answer"]]
            def slots(q):
                return tuple(next(k for k,v in q["option_ids"].items() if v==s) for s in truths)
            same.append([[slots(p)==slots(q) for q in b] for p in a])
            exact.append([[p["prompt"]==q["prompt"] for q in b] for p in a])
        for tag,match in (("same_letters",same),("same_prompt",exact)):
            mask = np.asarray(match)
            keep = mask.any((1,2))
            yield kind,tag,idx[keep],mask[keep]


def paired(x,y,mask):
    n = mask.sum((1,2))
    check(np.all(n>0),"empty alignment")
    a = (x[:,:,None]*mask).sum((1,2))/n
    b = (y[:,None,:]*mask).sum((1,2))/n
    metrics = ar.pair_stats(a,b)
    metrics["weakest"]=np.minimum(a,b)
    return a,b,metrics


def measurements(rows,rev,pred):
    data = {f:decoded(rows,rev,pred,f) for f in FIELDS}
    combined = joint(data)
    for kind in ("visible","normal","invisible"):
        idx = np.asarray([i for i,r in enumerate(rows) if r["visibility"]==kind])
        for field,p in [(f,data[f][2]) for f in FIELDS]+[("joint",combined)]:
            stats = {k:v[idx] for k,v in p.items() if kind=="visible" or not k.startswith("unique")}
            yield (kind,field,"image"),idx[:,None],stats,None
    for field,(t,z,p) in data.items():
        for kind,control,idx,mask in edges(rows,rev,field):
            i,j = idx.T
            x = z[i,:,t[i]]-z[i,:,t[j]]
            y = z[j,:,t[j]]-z[j,:,t[i]]
            a,b,metrics = paired(x,y,mask)
            metrics["actual_four"] = p["actual_both"][i]&p["actual_both"][j]
            metrics["relative_only"] = metrics["win"]&~metrics["actual_four"]
            if control=="common":
                metrics["win_both"] = ((x+y)>0).all(1)
                if kind=="VV" or kind.startswith("same_"):
                    for k in ("unique_mean","unique_both"):
                        metrics[k] = p[k][i]&p[k][j]
                        metrics["joint_"+k] = combined[k][i]&combined[k][j]
                    metrics["joint_actual"] = combined["attributes"][i]&combined["attributes"][j]
            yield (kind,field,control),idx,metrics,(a,b,mask.sum((1,2)))


def contrasts(key):
    if key=="E1-map":
        return [""]
    arch,mode = key.split("-")
    return [""]+([arch+"-task"] if mode!="task" else [])+(
           [arch+"-point"] if mode in ("weak","difference") else [])


def tables(rows,rev,records,draws,seed):
    metrics,groups = defaultdict(dict),{}
    tables = defaultdict(list)
    for key,pred in records.items():
        for label,idx,vals,detail in measurements(rows,rev,pred):
            check(np.array_equal(groups.setdefault(label,idx),idx),"mismatched units")
            metrics[label][key] = vals
            if detail is not None:
                for (i,j),x,y,n,ok in zip(idx,*detail,vals["actual_four"],strict=True):
                    tables["edges"].append(dict(arm=key,subset=label[0],field=label[1],control=label[2],
                        left=rows[i]["group_id"],right=rows[j]["group_id"],category=rows[i]["category"],
                        camera=rows[i]["camera"],orders=n,x=x,y=y,actual_four=int(ok)))
    for label,idx in groups.items():
        info = dict(subset=label[0],field=label[1],control=label[2])
        tables["coverage"].append(dict(**info,n=len(idx),images=len(np.unique(idx)),
            products=len({rows[i]["category"] for i in idx[:,0]})))
        if not len(idx):
            continue
        for arm,v in metrics[label].items():
            for ref in contrasts(arm):
                delta = {k:a.astype(float)-metrics[label][ref][k] for k,a in v.items()} if ref else v
                for t in ar.estimates(rows,idx,delta,draws,seed):
                    tables["estimates"].append(dict(**info,arm=arm,base=ref,**t))
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--seed",type=int,default=20261228)
    a = p.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.sched_getaffinity(0)<=set(range(24,28))
          and a.bootstrap>=0 and a.seed>=0,"CPU-only audit")
    check(a.out.parent.resolve()==ROOT/"scores" and a.out.name.startswith("matched-train-audit-")
          and not a.out.exists(),"new audit directory required")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    disk(1<<27)
    rows,rev,records,meta = load()
    data = tables(rows,rev,records,a.bootstrap,a.seed)
    a.out.mkdir()
    outputs = {}
    for name,values in data.items():
        path = a.out/(name+".csv")
        with path.open("x",newline="") as fp:
            writer = csv.DictWriter(fp,fieldnames=list(values[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
        outputs[path.name] = digest(path)
    source = {m:digest(EXP/"lt"/(m+".py")) for m in ("matched_train_audit","matched_train",
              "matched_objectives","attribute_response","score_io","control_score","field_order",
              "score","swap_score","swap_brief","learn","host","evidence")}
    summary = dict(**meta,command=[sys.executable,"-B","-m","lt.matched_train_audit",*sys.argv[1:]],
                   configs=PLANS,python=sys.version,torch=torch.__version__,numpy=np.__version__,
                   source=source,outputs=outputs,bootstrap=a.bootstrap,seed=a.seed)
    path = a.out/"summary.json"
    path.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(a.out,digest(path))


if __name__=="__main__":
    main()

