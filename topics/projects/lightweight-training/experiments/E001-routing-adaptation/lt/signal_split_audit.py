"""N3. Check the fitted channels and paired B4 responses, with W2 as a historical control."""
import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from . import reliability_audit as w, signal_split as s, reliability_gate
from .control_score import digest, read, stable
from .evidence import Comparison, add_evidence
from .host import Adapter, tensor_hash
from .key_access_audit import metrics, bootstrap, save
from .score_io import check
from .swap_brief import EXP, receipt

PLAN = EXP/"configs/n3-64.json"
OLD = "w2_map_local"
MODES = s.MODES


def protocol(c, mode, locks):
    if mode == OLD:
        reliability_gate.validate(c,"wide",64)
        check(c["w2"]["mode"]=="unit" and not c.get("split_signal"),"W2 unit")
    else:
        s.validate(c)
        check(c["split_signal"]==s.config(mode),"N3 mode")
    check(c["k"]==64 and c["arch"]=="m512" and c["deterministic"] and c["taps"]==[16]
          and (c["start"],c["stop"],c["stride"])==(0,None,1)
          and not any(c.get(x) for x in ("n3_control","pixel_mirror","content_control","budgets",
                      "repeat4","exchange_labels","prefix_distance","scan_order")),"protocol")
    stable(locks,"shared",[c[key] for key in ("seed","model_revision","dataset_revision",
           "precision","attention","env_hash","readout")],"protocol drift")
    src = Path(c["source_dir"])
    check(digest(src/"sha256.json")==c["source_hash"],"source index")
    files = read(src/"sha256.json")
    result = {}
    for name in ("learn","worker","host","evidence","spatial_readout","quadrant_signal","routes","routes_map",
                 *(("reliability_gate",) if mode==OLD else ("signal_split","visibility_readout"))):
        f = f"lt/{name}.py"
        result[name] = digest(src/f)
        check(result[name]==files[f],"source snapshot")
        if name not in ("host","learn","worker"):
            check(result[name]==digest(EXP/f),f"implementation drift {f}")
    stable(locks,(mode==OLD,c["action"]),result,"mixed sources within batch")
    return result


def training(root,d,job,mode,tune,tok,base,locks):
    c,ledger,info = receipt(d,"train")
    source = protocol(c,mode,locks)
    check(c["label"]==info["label"] and all(c[n]==v for n,v in job.items() if n!="parents")
          and set(job.get("parents",[]))<=set(c["parents"]) and Path(c["init"]).parent.name in c["parents"]
          and c["init_sha256"]==w.A2 and c["lr"]==.001 and not c.get("resume")
          and c["manifests"]=={str(root/"manifests/tune.jsonl"):w.TUNE},"train contract")
    names = ["result.json","updates.jsonl","stream.json","inputs.jsonl.gz"]
    names += [f"step-{i:05d}.pt" for i in (0,24,48)]
    hashes = {n:digest(d/n) for n in names}
    check(all(ledger[n]["sha256"]==v for n,v in hashes.items()),"training evidence")
    r = read(d/"result.json")
    u = [json.loads(x) for x in (d/"updates.jsonl").read_text().splitlines()]
    model = Comparison(Adapter("m512"),s.FEATURE)
    if mode!=OLD:
        s.configure(model,c)
    check(r["complete"] and r["arch"]==model.name and r["initial_step"]==0 and r["step"]==r["total_steps"]==48
          and r["training_routes"]=={"wide":384} and r["teacher_calls"]==r["cache_writes"]==0
          and r["trainable"]==693120 and r["stream"]==hashes["stream.json"]
          and [(a["step"],a["lr"]) for a in u]==[(i,.001) for i in range(1,49)],"training steps")
    models = {}
    for i in (0,24,48):
        state = torch.load(d/f"step-{i:05d}.pt",map_location="cpu",weights_only=False)
        check(state["step"]==i and state["stream"]==r["stream"] and state["arch"]==model.name,"checkpoint")
        models[i] = w.weights(state,base)
        if mode.endswith("_off"):
            check(not state["weights"]["content_up.weight"].count_nonzero(),"disabled direction learned")
        if i==48:
            model.load_state_dict(state["weights"])
        del state
    stable(locks,"init",models[0],"initial model")
    check(models[48]==r["model_hash"],"final model")
    slots = []
    key = "w2" if mode==OLD else "split_signal"
    with gzip.open(d/"inputs.jsonl.gz") as src:
        for i,(row,req,line) in enumerate(zip(tune,read(d/"stream.json"),src,strict=True)):
            a = json.loads(line,object_pairs_hook=w.unique_keys)
            qs = [row["questions"][f] for f in w.FIELDS]
            target = dict(i=i,epoch=0,view_id=row["view_id"],route="wide",k=64,
                          supports=row["support_view_ids"][:1],qids=[q["question_id"] for q in qs],
                          feature=s.FEATURE,readout=c["readout"],**{key:c[key]})
            check(req==target and a["step"]==i//8 and all(a[k]==v for k,v in target.items())
                  and len(a["ce"])==3 and np.isfinite(a["ce"]).all(),"training prompt or loss")
            ref,q = a["slots"]
            stable(locks,("ref",target["supports"][0]),ref,"reference changed")
            check(len(ref["idx"])==16 and [w.fo.positions(w.fo.tokens(tok,x["prompt"],1),a["slots"],16)
                  for x in qs]==list(zip(a["positions"],a["lengths"],strict=True)),"positions")
            if i<8:
                stable(locks,("start",i),(q["adapted_sha256"],a["ce"]),"first batch")
            slots.append(q)
    return model.eval(),slots,dict(**info,source=source,snapshot=c["source_hash"],hashes=hashes,models=models)


def direction(slot,mode):
    if mode.endswith("_off"):
        return torch.zeros(64,5)
    quad = torch.tensor(w.follow.quadrant(slot["idx"]))
    vector = F.one_hot(quad,4)*torch.tensor(slot["meta"]["preference"],dtype=torch.float32)
    return torch.cat((torch.ones(64,1),vector),dim=1)


def audit_slot(q,mode,common):
    m = q["meta"]
    idx = q["idx"]
    pref = np.asarray(m["preference"])
    check(m["name"]=="wide" and m["hw"]==[16,16] and m["k"]==len(idx)==64
          and idx==sorted(set(idx)) and 0<=idx[0]<=idx[-1]<256 and q["sources"]==[[i] for i in idx]
          and m["quadrant_signal"]==s.quad.config(s.FEATURE) and m["flip"] is None
          and m["control"]=="aligned" and m["evidence"]==s.FEATURE and len(m["selected_wide"])==64
          and pref.shape==(4,) and abs(pref.sum())<1e-6 and (not pref.any() or abs(np.linalg.norm(pref)-2)<1e-6),
          "direction or layout")
    stable(common,"inputs",(idx,q["feature_sha256"],m["preference"],m["selected_wide"]),"inputs differ")
    sig = direction(q,mode)
    check(tensor_hash(sig)==q["signal_sha256"],"direction payload")
    if mode in ("map_center",OLD):
        stable(common,"map",(q["map_sha256"],q["extra_sha256"]),"W2 vs map payload")
    if mode==OLD:
        return
    image = mode.split("_")[0]
    spec = m["split_signal"]
    score,p = spec["score"],spec["probability"]
    check(spec==dict(**s.config(mode),score=score,probability=p,applied=p,intervention=None),"intervention")
    if image in ("peak","shape"):
        check(np.isfinite(score) and p==float(s.vis.sigmoid(score)),"probability")
        if image=="peak":
            value = np.mean(sorted(m["selected_wide"])[-2:])
            check(abs(score-float(s.vis.logits([value],s.head(image))))<1e-10,"peak head")
            stable(common,"peak",score,"peak changed")
    else:
        check(score is p is None,"unexpected scalar")
    if image not in ("level","map"):
        x = torch.full((64,8),0. if p is None else 2*p-1)
        check(tensor_hash(x)==q["map_sha256"] and tensor_hash(torch.cat((x,sig),1))==q["extra_sha256"],
              "actual image payload")


@torch.no_grad()
def components(model,z,x,quadrants,centered):
    """Recompute both projected updates and check the hooked model including its final rounding."""
    base = model.base(z).float()
    image = model.up(F.gelu(model.down(x[:,:8])))
    raw = F.linear(F.gelu(model.content_down(x[:,9:])),model.content_up.weight)
    signal = (raw-raw.mean(0) if centered else raw)*x[:,8:9]
    output = (base+(image+signal)).bfloat16()
    check(torch.equal(output,model(z,x)),"projection order, hook or rounding")
    rounded = output.float()-(base+image).bfloat16().float()
    def rms(y):
        return float(y.square().mean().sqrt())
    def spread(y):
        return rms(y-y.mean(0))
    # Four occupied-quadrant means, then expand to the observed counts.
    ids = torch.as_tensor(quadrants)
    occupied,inverse = ids.unique(return_inverse=True)
    mean = torch.stack([rounded[ids==i].mean(0) for i in occupied])
    # Count-weighted spatial covariance has at most three nonzero axes.
    space = torch.stack([(signal[ids==i]-signal.mean(0)).mean(0)*(ids==i).sum().sqrt() for i in occupied])
    gram = space @ space.T
    rank = float(gram.trace().square()/gram.square().sum()) if gram.count_nonzero() else 0.
    return dict(spatial_rank=rank,occupied=len(occupied),max_keys=int(ids.bincount().max()),
                image=rms(image),image_spread=spread(image),raw=rms(raw),raw_mean=rms(raw.mean(0)),
                signal=rms(signal),signal_mean=rms(signal.mean(0)),spatial=spread(signal),
                rounded=rms(rounded),rounded_mean=rms(rounded.mean(0)),
                rounded_between=spread(mean[inverse]),rounded_within=rms(rounded-mean[inverse]),
                changed=float((rounded!=0).float().mean()))


@torch.no_grad()
def sample(rows,slots,models):
    from .routes_map_extract import load
    from .routes import Routes
    seen = set()
    for i,row in enumerate(rows):
        key = (row["category"],row["visibility"]=="visible")
        if key in seen:
            continue
        seen.add(key)
        query,qid,qsha = load(row["view_id"],row["image_sha256"])
        ref,rid,rsha = load(row["support_view_ids"][0],row["support_sha256s"][0])
        pair = Routes(query,[ref])
        first = next(iter(slots.values()))[i]
        idx = torch.tensor(first["idx"])
        z = pair.z[idx]
        check(tensor_hash(z)==first["feature_sha256"],"initial visual features")
        orig = dict(pair.route("wide",64),idx=idx,z=z)
        add_evidence(pair,orig,s.FEATURE)
        delta = np.max(np.abs(np.subtract(orig["meta"]["preference"],first["meta"]["preference"])))
        for mode,queries in slots.items():
            q = queries[i]
            x = orig["extra"].clone()
            err = None
            if mode!=OLD:
                spec = q["meta"]["split_signal"]
                if spec["probability"] is not None:
                    err = abs(s.vis.readout(pair,s.head(spec["image"]))[0]-spec["score"])
                x = s.exposure(x,spec["image"],spec["direction"],spec["probability"])
            x[:,8:] = direction(q,mode)
            yield dict(view=row["view_id"],product=row["category"],visibility=row["visibility"],mode=mode,
                       query=qid,qsha=qsha,reference=rid,rsha=rsha,preference_error=delta,logit_error=err,
                       exact_extra=tensor_hash(x)==q["extra_sha256"],
                       **components(models[mode],z,x,w.follow.quadrant(q["idx"]),mode.endswith("_center")))


def inputs(root,dirs):
    plan = read(PLAN)
    jobs = {j["split_signal"]["mode"]:dict(plan["common"],**j) for j in plan["jobs"]}
    wp = read(w.PLAN)
    jobs[OLD] = next(dict(wp["common"],**j) for j in wp["jobs"] if j["label"]=="W2-64-unit")
    origin = Path(jobs[OLD]["init"])
    _,ledger,info = receipt(origin.parent,"train")
    check(origin.parent.parent==root/"runs" and info["label"]=="A2-original"
          and digest(origin)==ledger[origin.name]["sha256"]==w.A2,"A2")
    base = torch.load(origin,map_location="cpu",weights_only=False)["weights"]
    files = []
    tune,_,_ = w.load_manifest(root/"manifests/tune.jsonl",w.FIELDS,files)
    check(files[-1]["sha256"]==w.TUNE and len(tune)==384,"tune")
    panels = w.load_panels(root/"manifests",("dev1","dev2"),1,files)
    rows = [r for panel in panels.values() for r in panel]
    check(len(rows)==384 and len({r["group_id"] for r in tune+rows})==768,"panel separation")
    check(digest(w.fo.TOKENIZER)==read(root/"provenance/model.json")["files"][str(w.fo.TOKENIZER)][0],"tokenizer")
    tok = Tokenizer.from_file(str(w.fo.TOKENIZER))
    labels = {"N3-dev-64-"+m:m for m in MODES}
    registered = [json.loads(line) for line in (EXP/"results/runs.jsonl").read_text().splitlines()
                  if "W2-dev-64-unit" in line]
    old = [root/"runs"/x["run_id"] for x in registered if x["label"]=="W2-dev-64-unit" and x["status"]=="passed"]
    check(len(old)<=1 and len(dirs)==8,"unique evaluation set")
    todo = {}
    for d in list(dirs)+old:
        check(d.resolve()==root/"runs"/d.name,"evaluation path")
        c,ledger,ev = receipt(d,"eval")
        mode = OLD if d in old else labels[ev["label"]]
        check(mode not in todo and c["label"]==ev["label"] and c["adapter"]==(
              "w2_64_unit" if mode==OLD else "n3_64_"+mode) and c["panels"]==list(panels)
              and list(c["manifests"])==[str(root/"manifests"/(n+".jsonl")) for n in panels]
              and c.get("micro_eval",4)==4,"invalid B4")
        todo[mode] = (d,c,ledger,ev)
    locks,shared,pred = {},defaultdict(dict),defaultdict(dict)
    train,dev,arms,models,runs = {},{},{},{},{}
    for mode in (*MODES,OLD):
        parent = (root/"runs"/jobs[MODES[0]]["parents"][0] if mode==OLD
                  else Path(todo[mode][1]["init"]).parent)
        check(parent.resolve()==root/"runs"/parent.name,"fit path")
        models[mode],train[mode],tr = training(root,parent,jobs[mode],mode,tune,tok,base,locks)
        runs[mode] = dict(training=tr)
        if mode not in todo:
            continue
        d,c,ledger,ev = todo[mode]
        check(Path(c["init"])==parent/"step-00048.pt" and parent.name in c["parents"],"parent")
        source = protocol(c,mode,locks)
        run = w.fo.collect(d,panels,1,tok,shared,pred,files)
        check(all(ledger[n]["sha256"]==v for n,v in run["hashes"].items())
              and tr["models"][48]==run["protocol"]["weights"]
              and tr["hashes"]["step-00048.pt"]==c["init_sha256"],"train to eval")
        arm = c["adapter"]+"/wide"
        dev[mode] = [shared["image"][arm,r["view_id"]][0] for r in rows]
        arms[mode] = pred[arm]
        runs[mode].update(eval=dict(**ev,source=source,snapshot=c["source_hash"]),record=run)
    for slots in (train,dev):
        if OLD in slots:
            w.verify_signals(slots[OLD],"unit",64,slots is train)
        for group in zip(*slots.values(),strict=True):
            common = {}
            for mode,q in zip(slots,group,strict=True):
                audit_slot(q,mode,common)
    return rows,dev,arms,models,dict(runs=runs,origin=info,files=files,plan=digest(PLAN),
                                      old_plan=digest(w.PLAN),w2_dev=bool(old),initial=locks["init"])


def effects(x,modes):
    """Last axis follows the actual ordered arm names."""
    y = dict(zip(modes,np.moveaxis(x,-1,0),strict=True))
    a,b,c,d = (y[m] for m in MODES[:4])
    out = dict(y,image_at_off=c-a,image_at_center=d-b,direction_at_constant=b-a,direction_at_peak=d-c,
               image=(c+d-a-b)/2,direction=(b+d-a-c)/2,interaction=(d-c)-(b-a),
               center_minus_local=d-y["peak_local"],shape_minus_peak=y["shape_center"]-d,
               level_minus_peak=y["level_center"]-d,map_minus_level=y["map_center"]-y["level_center"])
    if OLD in y:
        out["map_minus_historical"] = y["map_center"]-y[OLD]
    return out


def estimates(rows,slots,arms,draws,seed):
    check(tuple(arms) in (MODES,(*MODES,OLD)),"arm order")
    obs = defaultdict(list)
    vis,products,scores = [],[],[]
    for r,q in zip(rows,slots,strict=True):
        label = r["visibility"]
        pref = q["meta"]["preference"]
        cue = w.follow.Q[int(np.argmax(pref))]
        tied = pref.count(max(pref))>1
        groups = [label]
        if label=="visible":
            correct = r["questions"]["loc"]["semantic_answer"]==cue
            groups.append("cue_tie" if tied else "cue_right" if correct else "cue_wrong")
        items = []
        for predictions in arms.values():
            m = metrics(r,predictions)
            loc = r["questions"]["loc"]
            a = predictions[loc["question_id"]]
            logits = dict(zip(a["option_order"],a["logits"],strict=True))
            if not tied:
                m["cue_margin"] = logits[cue]-max(logits[x] for x in w.follow.Q if x!=cue)
                m["cue_actual"] = loc["option_ids"].get(a["pred"])==cue
            items.append(m)
        vis.append(label)
        products.append(r["category"])
        scores.append([m["vis_score"] for m in items])
        for group in groups:
            for name in items[0]:
                if name in ("loc_truth_vs_none","type_truth_vs_none","type_fractional","loc_fractional"):
                    continue
                if group.startswith("cue_") and name not in ("vis_alarm","cue_margin","cue_actual",
                                                        "loc_hit","loc_margin","loc_strict","singles"):
                    continue
                obs[group,name].append((r["category"],[m[name] for m in items]))

    pairs = dict(image_at_off=(0,2),image_at_center=(1,3),direction_at_constant=(0,1),
                 direction_at_peak=(2,3),center_minus_local=(4,3),shape_minus_peak=(3,5),
                 level_minus_peak=(3,6),map_minus_level=(6,7),map_minus_historical=(8,7))
    def report(group,metric,p,avg,reps,items=None):
        intervals = {} if reps is None else effects(reps,arms)
        for key,x in effects(avg,arms).items():
            ci = np.percentile(intervals[key],[2.5,97.5]) if intervals else (None,None)
            gain = loss = None
            if key in pairs and items is not None and metric not in ("cue_margin","loc_margin","type_margin",
                                                                  "loc_score","type_score","vis_score"):
                left,right = pairs[key]
                gain = int((items[:,right]>items[:,left]).sum())
                loss = int((items[:,right]<items[:,left]).sum())
            yield dict(group=group,metric=metric,term=key,n=len(p),products=len(set(p)),up=gain,down=loss,
                       estimate=x,lo=ci[0],hi=ci[1])
    for (group,name),obs_rows in obs.items():
        p,x = zip(*obs_rows)
        x = np.asarray(x,float)
        yield from report(group,name,p,x.mean(0),bootstrap(x,p,draws,seed),x)
    for negative in ("normal","invisible","both"):
        take = np.array([negative=="both" or v in ("visible",negative) for v in vis])
        p = np.asarray(products)[take]
        avg,reps = w.auc_replicates(np.asarray(scores)[take],np.asarray(vis)[take]=="visible",p,draws,seed)
        yield from report("visible_vs_"+negative,"vis_auroc",p,avg,reps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,nargs=8,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--seed",type=int,default=20261228)
    a = p.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="" and set(os.sched_getaffinity(0))<={16,17,18}
          and a.bootstrap>0 and a.seed>=0 and not a.out.exists()
          and a.out.resolve().parent==root/"scores" and a.out.name.startswith("signal-split-audit-"),"scope")
    rows,slots,arms,models,meta = inputs(root,a.runs)
    tables = dict(projection=list(sample(rows,slots,models)),
                  effects=list(estimates(rows,slots[MODES[0]],arms,a.bootstrap,a.seed)))
    save(a.out,tables,dict(**meta,command=sys.argv,script=digest(Path(__file__)),seed=a.seed,
                           draws=a.bootstrap,panel=dict(groups=len(rows),shot=1,k=64,ref_k=16),
                           heads=[s.SHA,s.quad.SHA],arms=list(arms)))


if __name__=="__main__":
    main()
