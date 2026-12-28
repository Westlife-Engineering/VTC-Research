"""N3c. Same-checkpoint interventions on the local directional gate and image logit."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import signal_split_audit as old
from .control_score import digest,read,stable
from .score_io import FIELDS,NONE,check
from .swap_brief import EXP,receipt

s,follow,fo = old.s,old.w.follow,old.w.fo
PLAN = EXP/"configs/n3c.json"
PLAN_SHA = "bdb1011d9a2fb05b368d8a4bb5b9b60b923b5cfe65091035ef50ff2126a7ba22"
HISTORY = "signal-split-audit-20261228T045934Z-gpu41-03af206f-bc3e-4004-b00f-b52c7e56b74e"
RECEIPT = "6c335d543a25423bf69a0ae0ded069e1debb90bd4af66d75c76271d6061120f2"
CONTROLS = {"peak_center":("x","y","xy","off","neutral","reflect"),"peak_local":("off","xy")}
BITS = {"x":1,"y":2,"xy":3}
Q = follow.Q


def jobs():
    check(digest(PLAN)==PLAN_SHA,"N3c plan")
    cfg = read(PLAN)
    expected = {f"N3c-{mode}-{control}":(mode,control)
                for mode,controls in CONTROLS.items() for control in controls}
    out = {}
    for r in cfg["jobs"]:
        mode,key = expected.pop(r["label"])
        check(r["adapter"]==f"n3c_{mode}_{key}" and r["split_signal"]==s.config(mode) and
              r["n3_control"]==key,"control labels")
        out[mode,key] = dict(cfg["common"],**r)
    check(not expected,"incomplete matrix")
    return out


def evidence(root):
    d = root/"scores"/HISTORY
    check(digest(d/"summary.json")==RECEIPT,"N3 summary")
    prior = read(d/"summary.json")
    check(all(digest(d/k)==v for k,v in prior["outputs"].items()) and
          prior["script"]==digest(Path(old.__file__)) and prior["heads"]==[s.SHA,s.quad.SHA]
          and prior["panel"]==dict(groups=384,shot=1,k=64,ref_k=16),"N3 archive")
    check(digest(s.PATH)==s.SHA and digest(s.quad.PATH)==s.quad.SHA,"frozen readouts")
    keep = {m:prior["runs"][m] for m in CONTROLS}
    for mode,r in keep.items():
        tr = r["training"]
        td = root/"runs"/tr["run"]
        c,ledger,info = receipt(td,"train")
        ckpt = "step-00048.pt"
        check(c["label"]==info["label"]=="N3-64-"+mode and c["split_signal"]==s.config(mode)
              and all(tr[k]==v for k,v in info.items()) and digest(td/ckpt)==tr["hashes"][ckpt]
              ==ledger[ckpt]["sha256"] and tr["models"]["48"]==r["record"]["protocol"]["weights"],
              "N3 trained endpoint")
    return keep


def payload(original,control):
    """Build FP32 bytes independently; the off gate masks a still-populated local vector."""
    spec = original["meta"]["split_signal"]
    mode = spec["mode"]
    check(control in CONTROLS[mode],"unknown intervention")
    flip = control if control in (*BITS,"off") else None
    p = spec["probability"]
    applied = {"neutral":.5,"reflect":1.-p}.get(control,p)
    bits = BITS.get(control,0)
    pref = [original["meta"]["preference"][i^bits] for i in range(4)]
    meta = dict(original["meta"],flip=flip,preference=pref,
                split_signal=dict(spec,intervention=control,applied=applied))
    ids = follow.quadrant(original["idx"])
    out = np.empty((64,13),dtype="<f4")
    out[:,:8] = 2*applied-1
    out[:,8] = int(control!="off")
    out[:,9:] = np.eye(4,dtype="<f4")[ids]*np.array(pref,dtype="<f4")
    return meta,out


def verify(original,slot,control):
    meta,x = payload(original,control)
    check(slot["meta"]==meta and set(slot)==set(original) and
          all(slot[k]==original[k] for k in ("idx","sources","feature_sha256")),"slot or signal mutation")
    for name,arr in (("map",x[:,:8]),("signal",x[:,8:]),("extra",x)):
        check(sha256(arr.tobytes()).hexdigest()==slot[name+"_sha256"],"actual "+name)
    check(len(bytes.fromhex(slot["adapted_sha256"]))==32,"adapted output")
    same = slot["extra_sha256"]==original["extra_sha256"]
    unchanged = slot["adapted_sha256"]==original["adapted_sha256"]
    check(not same or unchanged,"equal input produced unequal output")
    return dict(same_extra=same,same_adapted=unchanged)


def collect(root,dirs,*,history_only=False):
    prior = evidence(root)
    panel_names = ("dev1","dev2")
    expected = jobs()
    pending = {} if history_only else {j["label"]:key for key,j in expected.items()}
    check(len(dirs)==len(pending),"need all eight N3c runs")
    files,locks,pred = [],defaultdict(dict),defaultdict(dict)
    panels = old.w.load_panels(root/"manifests",panel_names,1,files)
    rows = panels["dev1"]+panels["dev2"]
    check(len(rows)==len({r["group_id"] for r in rows})==384 and
          Counter(r["visibility"] for r in rows)==dict(visible=192,normal=96,invisible=96),"dev coverage")
    check(digest(fo.TOKENIZER)==read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],"tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    paths = [root/"runs"/r["eval"]["run"] for r in prior.values()]
    records,slots,answers,checks = [],{},{},[]
    original = {r["eval"]["run"]:m for m,r in prior.items()}
    for d in paths+list(dirs):
        check(d.resolve()==root/"runs"/d.name,"run path")
        c,ledger,ev = receipt(d,"eval")
        if d in paths:
            mode,ctrl = original[d.name],None
            check(c["label"]=="N3-dev-64-"+mode and c["adapter"]=="n3_64_"+mode and
                  not c.get("n3_control") and all(prior[mode]["eval"][k]==v for k,v in ev.items()),
                  "original endpoint")
        else:
            check(ev["label"] in pending,"duplicate or unknown control")
            mode,ctrl = pending.pop(ev["label"])
            spec = expected[mode,ctrl]
            check(all(c[k]==v for k,v in spec.items() if k!="parents") and
                  c["parents"]==[prior[mode]["eval"]["run"],prior[mode]["training"]["run"]],
                  "N3c request or lineage")
        tr = prior[mode]["training"]
        idx = mode,ctrl
        s.validate(c)
        check(idx not in slots and c["label"]==ev["label"] and c["split_signal"]==s.config(mode)
              and c["panels"]==list(panel_names) and list(c["manifests"])==[
                  str(root/"manifests"/(n+".jsonl")) for n in panel_names]
              and (c["k"],c["start"],c["stop"],c["stride"],c["micro_eval"])==(64,0,None,1,4)
              and Path(c["init"])==root/"runs"/tr["run"]/"step-00048.pt"
              and c["init_sha256"]==tr["hashes"]["step-00048.pt"],"N3 protocol")
        # All non-intervention settings must still pass the original protocol.
        source = old.protocol(dict(c,n3_control=None),mode,locks["archive" if ctrl is None else "controls"])
        check(all(v==source[k] for k,v in prior[mode]["eval"]["source"].items()
                  if k not in ("learn","worker")),"changed inference definitions")
        if ctrl:
            src = Path(c["source_dir"])
            check(read(src/"sha256.json")["configs/n3c.json"]==digest(src/"configs/n3c.json")==PLAN_SHA,
                  "control snapshot")
        run = fo.collect(d,panels,1,tok,locks,pred,files)
        check(run["protocol"]==prior[mode]["record"]["protocol"] and
              all(ledger[n]["sha256"]==v for n,v in run["hashes"].items()) and
              (ctrl or run==prior[mode]["record"]),"weights or original result drift")
        arm = c["adapter"]+"/wide"
        slots[idx] = [locks["image"][arm,r["view_id"]][0] for r in rows]
        answers[idx] = pred[arm]
        for ix,(row,q) in enumerate(zip(rows,slots[idx],strict=True)):
            if ctrl is None:
                old.audit_slot(q,mode,locks[("input",row["view_id"])])
                continue
            base = slots[mode,None][ix]
            result = verify(base,q,ctrl)
            same = all(answers[idx][v["question_id"]]["logits"]==answers[mode,None][v["question_id"]]["logits"]
                       and answers[idx][v["question_id"]]["first_id"]==answers[mode,None][v["question_id"]]["first_id"]
                       for v in row["questions"].values())
            check(not result["same_adapted"] or same,"same adapted input but changed response")
            checks.append(dict(mode=mode,control=ctrl,group=row["group_id"],same_output=same,**result))
        records.append(dict(**ev,mode=mode,control=ctrl,source=source,record=run))
    for mode,ctrl in expected if not history_only else ():
        matched = [v for v in checks if (v["mode"],v["control"])==(mode,ctrl)]
        check(len(matched)==len(rows) and any(not v["same_adapted"] for v in matched),"inactive edit")
    check(not pending and len(slots)==len(dirs)+2,"coverage")
    return rows,slots,answers,checks,dict(runs=records,files=files,history=HISTORY,prior=RECEIPT)

def observations(row,slot,left,right,control):
    """Both endpoints are scored against the same truth, old cue and destination cue."""
    state = row["visibility"]
    bits = BITS.get(control,0)
    pref = slot["meta"]["preference"]
    p = int(np.argmax(pref))
    h = p^bits
    tied = pref.count(pref[p])>1
    truth = Q.index(row["questions"]["loc"]["semantic_answer"]) if state=="visible" else -1
    counts = np.bincount(follow.quadrant(slot["idx"]),minlength=4)
    labels = [state]
    if control in ("neutral","reflect"):
        prob = slot["meta"]["split_signal"]["probability"]
        labels.append(state+("_high" if prob>.5 else "_low" if prob<.5 else "_half"))
    if tied:
        labels.append(state+"_tie")
    elif truth>=0:
        labels.append("cue_right" if p==truth else "cue_wrong")
        if bits and p!=truth:
            labels.append("now_right" if h==truth else "both_wrong")
        if bits:
            labels.append("new_more_keys" if counts[h]>counts[p] else "new_not_more_keys")
    metrics = []
    for arm in (left,right):
        m = old.metrics(row,arm)
        out = {k:m[k] for k in ("vis_alarm","vis_score","loc_alarm","type_alarm","binding_hit","singles")}
        v = follow.answer(row,arm)
        vals = np.asarray(v["logits"])
        out["loc_blank"] = v["actual"]==-1
        out["loc_tie"] = (vals==vals.max()).sum()>1
        if truth>=0:
            for k in ("loc_hit","loc_margin","loc_strict","type_hit","type_strict","type_margin"):
                out[k] = m[k]
            out["joint_strict"] = m["loc_strict"] and m["type_strict"]
            out["loc_unique_blank"] = m["loc_strict"] and out["loc_blank"]
        if not tied:
            out["cue_actual"] = v["actual"]==p
            out["cue_strict"] = vals[p]>np.delete(vals,p).max()
            out["cue_margin"] = vals[p]-np.delete(vals,p).max()
            if bits:
                out["swing"] = vals[h]-vals[p]
                out["destination_actual"] = v["actual"]==h
                out["destination_strict"] = vals[h]>np.delete(vals,h).max()
                if bits in (1,2):
                    out["vs_other_axis"] = vals[h]-vals[p^(3-bits)]
            if truth>=0 and p!=truth:
                out["cue_vs_true"] = vals[p]-vals[truth]
        metrics.append(out)
    a,b = metrics
    moves = {}
    if not tied and bits:
        for key in ("actual","strict"):
            moves[key+"_follow"] = a["cue_"+key] and b["destination_"+key]
            moves[key+"_reverse"] = b["cue_"+key] and a["destination_"+key]
    return labels,a,b,moves


def summarize(rows,slots,pred,draws,seed):
    table,swaps = [],[]
    responses = defaultdict(list)
    continuous = {"swing","vs_other_axis","cue_vs_true","cue_margin","loc_margin","type_margin","vis_score"}
    for mode,controls in CONTROLS.items():
        for control in controls:
            original,new = pred[mode,None],pred[mode,control]
            obs = defaultdict(list)
            moves = defaultdict(list)
            scores = []
            for row,slot in zip(rows,slots[mode,None],strict=True):
                labels,a,b,change = observations(row,slot,original,new,control)
                responses[mode,control].append((row["category"],labels,{k:float(b[k])-float(v) for k,v in a.items()}))
                scores.append([a["vis_score"],b["vis_score"]])
                for group in labels:
                    for name in a:
                        # Keep the full denominator for correctness; cue measures exclude tied cues.
                        obs[group,name].append((row["category"],a[name],b[name]))
                    if change:
                        moves[group].append((row["category"],change))
            def record(group,metric,products,point,reps,x=None):
                ci = [None,None] if reps is None else np.percentile(reps[:,1]-reps[:,0],[2.5,97.5])
                up = down = None
                if x is not None and metric not in continuous:
                    up = int((x[:,1]>x[:,0]).sum())
                    down = int((x[:,1]<x[:,0]).sum())
                table.append(dict(mode=mode,control=control,group=group,metric=metric,n=len(products),
                                  products=len(set(products)),original=point[0],edited=point[1],
                                  delta=point[1]-point[0],lo=ci[0],hi=ci[1],up=up,down=down))
            for (g,k),data in obs.items():
                products,first,second = zip(*data)
                x = np.column_stack((first,second)).astype(float)
                record(g,k,products,x.mean(0),old.bootstrap(x,products,draws,seed),x)
            for g,data in moves.items():
                products,flags = zip(*data)
                for name in ("actual","strict"):
                    x = np.array([[r[name+"_follow"],r[name+"_reverse"]] for r in flags],float)
                    net = x[:,0]-x[:,1]
                    reps = old.bootstrap(net[:,None],products,draws,seed)
                    ci = [None,None] if reps is None else np.percentile(reps,[2.5,97.5])
                    swaps.append(dict(mode=mode,control=control,group=g,decision=name,n=len(data),
                                      products=len(set(products)),forward=int(x[:,0].sum()),
                                      reverse=int(x[:,1].sum()),net=net.mean(),lo=ci[0],hi=ci[1]))
            vis = np.array([r["visibility"] for r in rows])
            for negative in ("both","normal","invisible"):
                keep = np.array([negative=="both" or v in ("visible",negative) for v in vis])
                products = np.asarray([r["category"] for r in rows])[keep]
                point,reps = old.w.auc_replicates(np.asarray(scores)[keep],vis[keep]=="visible",products,draws,seed)
                record("visible_vs_"+negative,"vis_auroc",products,point,reps)
    return dict(effects=table,swaps=swaps,interactions=interactions(responses,draws,seed))


def interactions(responses,draws,seed):
    """Use the same workpiece for both differences before resampling products."""
    grouped = defaultdict(list)
    for ctrl in ("off","xy","axis"):
        left,right = ((("peak_center","x"),("peak_center","y")) if ctrl=="axis"
                      else (("peak_center",ctrl),("peak_local",ctrl)))
        for (p,labels,a),(q,_,b) in zip(responses[left],responses[right],strict=True):
            check(p==q,"unaligned products")
            for group in labels:
                if group not in ("visible","normal","invisible","cue_right","cue_wrong"):
                    continue
                if ctrl=="axis":
                    if "vs_other_axis" in a:
                        grouped[ctrl,group,"axis_specific"].append((p,(a["vs_other_axis"]+b["vs_other_axis"])/2))
                else:
                    for name in ("swing","cue_margin","vis_alarm","loc_hit","loc_strict","type_strict","loc_margin"):
                        if name in a:
                            grouped[ctrl,group,name].append((p,a[name]-b[name]))
    results = []
    for (ctrl,group,name),values in grouped.items():
        products,delta = zip(*values)
        reps = old.bootstrap(np.array(delta)[:,None],products,draws,seed)
        lo,hi = (None,None) if reps is None else np.percentile(reps,[2.5,97.5])
        results.append(dict(control=ctrl,group=group,metric=name,n=len(values),products=len(set(products)),
                            estimate=np.mean(delta),lo=lo,hi=hi))
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",type=Path,nargs=8,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    args = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(24,28))
          and args.out.parent.resolve()==root/"scores" and not args.out.exists() and not args.out.is_symlink()
          and args.out.name.startswith("signal-control-audit-") and args.bootstrap>0 and args.seed>=0,
          "CPU or output scope")
    rows,slots,pred,checks,meta = collect(root,args.runs)
    tables = summarize(rows,slots,pred,args.bootstrap,args.seed)
    old.save(args.out,dict(inputs=checks,**tables),dict(**meta,script=digest(Path(__file__)),plan=PLAN_SHA,
             command=sys.argv,panel=dict(groups=384,shot=1,k=64,ref_k=16),arms=list(pred),
             draws=args.bootstrap,seed=args.seed))
    print(args.out,digest(args.out/"summary.json"))


if __name__=="__main__":
    main()
