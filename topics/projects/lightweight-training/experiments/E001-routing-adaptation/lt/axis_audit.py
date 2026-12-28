"""X1. Paired axis-specific answer changes under independent position and order interventions."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import reference_score as rs
from .control_score import digest, load_panels, read, run_predictions, stable
from .field_order import TOKENIZER
from .paired_reference_audit import DEVS, EXP, G1
from .score import bootstrap, interval, slices, specific
from .score_io import FIELDS, NONE, check

CONFIG = EXP/"configs/x1.json"
QUADS = ("upper-left", "upper-right", "lower-left", "lower-right")
MODES = ("rope", "order", "both")
POLICIES = ["identity", *(m+"_"+a for a in "hv" for m in MODES)]


def transform(idx, policy):
    check(policy in POLICIES and idx == sorted(set(idx)) and idx[0]>=0 and idx[-1]<256, "policy or grid")
    mode, _, axis = policy.partition("_")
    xor = 15 if axis=="h" else 240
    order = list(range(len(idx)))
    if mode in ("order","both"):
        order.sort(key=lambda i: idx[i]^xor)
    source = [idx[i] for i in order]
    pos = [i^xor for i in source] if mode in ("rope","both") else source
    return dict(policy=policy, axis=axis or "none", permutation=order, source_idx=source, rope_idx=pos)


def spatial(meta, policy, seq, ref, q, sig, length):
    plan = transform(q["idx"],policy)
    old = rs.position(seq,[ref,q])
    end = rs.position(seq,[ref,{"idx":plan["rope_idx"]}])
    start = seq[0][1]+15
    check(end==(sig,length) and old[1]==length, "final M-RoPE or length")
    rs.expect(meta,policy, **plan, origin=start, query_span=[start,start+len(q["idx"])],
              reference_sha256=ref["feature_sha256"], positions_before_sha256=old[0],
              positions_after_sha256=sig, restored_sha256=meta["before_sha256"])
    before, after = meta["before_sha256"], meta["after_sha256"]
    check(len(bytes.fromhex(before))==len(bytes.fromhex(after))==32, "query tensor digest")
    if "adapted_sha256" in q:
        check(q["adapted_sha256"]==before, "map output mismatch")
    if plan["permutation"] == list(range(len(q["idx"]))):
        check(after==before, "permutation-free tensor changed")
    return plan


def answer(row, pred):
    def semantic(field):
        return row["questions"][field]["option_ids"].get(pred[field]["pred"], "invalid")
    vis, loc = [dict(zip(pred[f]["option_order"], pred[f]["logits"], strict=True)) for f in ("vis","loc")]
    none = loc.pop(NONE)
    top = max(loc.values())
    out = dict(raw=semantic("loc"), forced=max(loc,key=loc.get), scores=loc,
               tie=sum(v==top for v in loc.values())>1, loc_gap=top-none, vis_gap=vis["Yes"]-vis["No"],
               alarm=semantic("vis")=="Yes", vis=pred["vis"]["pred"]==row["questions"]["vis"]["answer"],
               type=pred["type"]["pred"]==row["questions"]["type"]["answer"])
    if row["visibility"]=="visible":
        out["forced_type"] = specific(row["questions"]["type"], pred["type"]["logits"])["specific_top1"]
    return out


def mirror(label, axis):
    return QUADS[QUADS.index(label) ^ (1 if axis=="h" else 2)]


def metrics(a, origin, truth, axis):
    out = {k:a[k] for k in ("vis","type","alarm","vis_gap","loc_gap")}
    out.update(no_defect=a["raw"]==NONE, invalid=a["raw"]=="invalid")
    if truth is None:
        return out
    along, across = mirror(truth,axis), mirror(truth,"v" if axis=="h" else "h")
    s = a["scores"]
    out.update(forced_type=a["forced_type"], forced_tie=a["tie"],
               true_minus_mirror=s[truth]-s[along], true_minus_orth=s[truth]-s[across],
               mirror_minus_orth=s[along]-s[across])
    for key in ("raw","forced"):
        out[key+"_true"] = a[key]==truth
        out[key+"_mirror"] = a[key]==along
        out[key+"_orth"] = a[key]==across
    prev = origin["forced"]
    out.update(keep_prior=a["forced"]==prev,
               mirror_prior=a["forced"]==mirror(prev,axis),
               orth_prior=a["forced"]==mirror(prev,"v" if axis=="h" else "h"))
    return out


def category(label, truth, axis):
    if label not in QUADS:
        return "none" if label==NONE else "invalid"
    return ("truth", "mirror" if axis=="h" else "orth", "orth" if axis=="h" else "mirror", "diagonal")[
        QUADS.index(label)^QUADS.index(truth)]


def contrasts(tab, info, rows, arms, axis, draws, seed):
    products = [r["category"] for r in rows]
    positive = rows[0]["visibility"]=="visible"
    matrix, keys = [], None
    for r in rows:
        values = [items[r["view_id"]] for items in arms]
        stats = [metrics(x, values[0], r["loc"] if positive else None, axis) for x in values]
        keys = list(stats[0])
        matrix.append([list(s.values()) for s in stats])
    # The four samples are identity, position only, order only, both.
    z,p,o,b = np.asarray(matrix,float).transpose(1,0,2)
    pairs = {"rope":(z,p), "order":(z,o), "both":(z,b), "rope_after_order":(o,b),
             "order_after_rope":(p,b), "interaction":(p-z,b-o)}
    diff = np.column_stack([y-x for x,y in pairs.values()])
    reps = bootstrap(diff,products,draws,seed)
    for j,(effect,(x,y)) in enumerate(pairs.items()):
        for i,key in enumerate(keys):
            col = j*len(keys)+i
            tab["effects"].append(dict(**info, effect=effect, metric=key, n=len(rows), products=len(set(products)),
                before=x[:,i].mean(), after=y[:,i].mean(), delta=diff[:,col].mean(),
                up=int((diff[:,col]>0).sum()), down=int((diff[:,col]<0).sum()),
                **interval(None if reps is None else reps[:,col])))
    if not positive:
        return
    for j,mode in enumerate(MODES,1):
        for key in ("raw","forced"):
            counts = Counter()
            events = []
            for r in rows:
                old, new = [a[r["view_id"]][key] for a in (arms[0],arms[j])]
                u,v = [category(q,r["loc"],axis) for q in (old,new)]
                counts[u,v] += 1
                if old in QUADS:
                    events.append((r["category"], old!=r["loc"], new==old, new==mirror(old,axis),
                                   new==mirror(old,"v" if axis=="h" else "h"), new==NONE, old, new))
            for (u,v),n in sorted(counts.items()):
                tab["moves"].append(dict(**info,mode=mode,readout=key,source=u,target=v,n=n,
                    source_n=sum(w for (x,_),w in counts.items() if x==u),total=len(rows)))
            for origin in ("concrete","wrong"):
                group = [s for s in events if origin=="concrete" or s[1]]
                if not group:
                    continue
                unchanged, along, orth, abstain = np.array([s[2:6] for s in group],float).T
                delta = (along-orth)[:,None]
                rep = bootstrap(delta,[s[0] for s in group],draws,seed)
                # Within each product, average over all permutations of post-treatment answers.
                marginals = defaultdict(Counter)
                for event in group:
                    marginals[event[0]][event[-1]] += 1
                expected = np.asarray([(marginals[s[0]][mirror(s[-2],axis)] -
                    marginals[s[0]][mirror(s[-2],"v" if axis=="h" else "h")])/sum(marginals[s[0]].values())
                    for s in group])
                adjusted = delta[:,0]-expected
                adj = interval(bootstrap(adjusted[:,None],[s[0] for s in group],draws,seed))
                tab["follow"].append(dict(**info,mode=mode,readout=key,origin=origin,n=len(group),
                    same=int(unchanged.sum()),mirror=int(along.sum()),orth=int(orth.sum()),
                    to_none=int(abstain.sum()),mirror_minus_orth=delta.mean(),**interval(rep),
                    random_pair=expected.mean(),adjusted=adjusted.mean(),adjusted_lo=adj["lo"],adjusted_hi=adj["hi"]))


def order_stats(idx,axis):
    permutation = np.asarray(transform(idx,"order_"+axis)["permutation"])
    distance = np.abs(permutation-np.arange(len(idx)))
    inversions = int(np.triu(permutation[:,None]>permutation,1).sum())
    return dict(moved=int((distance>0).sum()), mean_shift=distance.mean(),
                inversions=inversions, inversion_fraction=2*inversions/(len(idx)*(len(idx)-1)))


def jobs(root, paths):
    check(digest(CONFIG)=="8ac6d22e4900342c538e2632fc0d649f45e213dd83009e2f0e55f8bb3d901e17","grid drift")
    spec = read(CONFIG)
    plan = {j["label"]: {**spec["common"], **j} for j in spec["jobs"]}
    todo = {}
    for d in [*(root/"runs"/name for name in G1.values()), *paths]:
        rec = read(EXP/"results"/"runs"/(d.name+".json"))
        check(rec["status"] == read(d/"exit.json")["status"] == "passed"
              and rec["config_hash"] == digest(d/"config.json")
              and rec["evidence"][0]["sha256"] == digest(d/"evidence.json"), "unregistered output")
        c = read(d/"config.json")
        label = c["label"]
        check(label not in todo and (label in plan or label in G1), "unexpected job")
        if label in G1:
            check(G1[label] == d.name and "wide" in c["routes"], "wrong G1")
        else:
            check(all(c[key]==v for key,v in plan[label].items() if key!="parents"), "job changed")
            src = Path(c["source_dir"])
            manifest = read(src/"sha256.json")
            check(digest(src/"configs/x1.json") == digest(CONFIG), "configuration changed")
            for module in ("learn","host","spatial_intervention","routes","evidence"):
                f = f"lt/{module}.py"
                check(digest(src/f)==manifest[f] and (module!="spatial_intervention" or
                      manifest[f]=="61f0b083cc3c23d3bb8a802eb364bdc65d21bd0a8bb09bce6e103fc0c12222f4"),
                      "worker module drift")
        check(c["side"]==448 and c["slots"]==[0] and c["ref_k"]==[16] and c["taps"]==[16]
              and c["fields"]==list(FIELDS) and c.get("micro_eval",4)==4 and c["k"] in (16,64)
              and list(c["manifests"])==[str(root/"manifests"/(n+".jsonl")) for n in DEVS]
              and (c["start"], c["stop"], c["stride"])==(0,None,1), "input controls")
        todo[label] = d,c
    check(todo.keys()==(G1.keys()|plan.keys()), "missing run")
    return todo


def compare(old, new):
    check(len(old)==len(new)==1536 and old.keys()==new.keys(), "replay IDs")
    return dict(n=len(old), first_changed=sum(x[0]!=new[q][0] for q,x in old.items()),
        logits_changed=sum(x[1]!=new[q][1] for q,x in old.items()),
        max_abs=max(abs(u-v) for q,x in old.items() for u,v in zip(x[1],new[q][1],strict=True)))


def collect(root,todo):
    files = []
    panels = load_panels(root/"manifests",DEVS,1,files)
    rows = [r for p in DEVS for r in panels[p]]
    check(len(rows)==len({r["group_id"] for r in rows})==384, "development coverage")
    check(digest(TOKENIZER)==rs.TOKENIZER,"tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    runs, locks, values, saved = [], defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for label,(d,c) in todo.items():
        k, ad = c["k"], "e1_map" if c.get("feature") else "m512"
        old = label in G1
        # Reuse coverage, prediction, source, evidence and object-level identity checks.
        run = run_predictions(d,panels,1,set(),defaultdict(dict),{},files)
        stable(locks["model"],(k,ad),run["protocol"],"G1 weight or protocol drift")
        stable(locks["weights"],ad,run["protocol"]["weights"],"cross-budget weights")
        runs.append(dict(label=label,**run))
        with gzip.open(d/"layouts.jsonl.gz") as traces, (d/"pred.jsonl").open("rb") as preds:
            for row in rows:
                vid = row["view_id"]
                for route in c["routes"]:
                    t = rs.parse(next(traces))
                    pred = {f:rs.parse(next(preds)) for f in FIELDS}
                    if old and route!="wide":
                        continue
                    policy = "g1" if old else route.removeprefix("wide__")
                    check(old or (route=="wide__"+policy and policy in POLICIES), "unknown strategy")
                    check(t["route"]==route and t["view_id"]==vid and len(t["positions"])==4, "order")
                    ref,q = t["slots"]
                    check(q["meta"]["name"]=="wide" and q["meta"]["k"]==k and
                          q["sources"]==[[i] for i in q["idx"]], "not a wide point layout")
                    if ad=="e1_map":
                        check(q["meta"]["evidence"]=="map" and q["meta"]["control"]=="aligned"
                              and len(q["meta"]["selected_wide"])==k and len(q["extra_sha256"])==64
                              and len(q["adapted_sha256"])==64, "map input")
                    else:
                        check("extra_sha256" not in q and "adapted_sha256" not in q, "unexpected map")
                    stable(locks["ref"],row["support_view_ids"][0],ref,"support")
                    stable(locks["raw"],(vid,k),(q["idx"],q["feature_sha256"]),"raw input")
                    stable(locks["project"],(vid,k,ad),q,"adapter input and output")
                    check(old or len(t["spatial"])==4,"spatial metadata count")
                    for i,f in enumerate(FIELDS):
                        p,question = pred[f],row["questions"][f]
                        qid = question["question_id"]
                        check(p["question_id"]==qid and p["layout_id"]==t["id"] and p["route"]==route
                              and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"],"prediction order")
                        seq = rs.sequence(tok,question["prompt"],1)
                        sig = t["positions"][i]
                        if old:
                            check(rs.position(seq,t["slots"])==(sig,p["length"]), "G1 position")
                        else:
                            m = t["spatial"][i]
                            plan = spatial(m,policy,seq,ref,q,sig,p["length"])
                            stable(locks["before"],(vid,k,ad),m["before_sha256"],"packed source")
                            key = vid,k,ad,tuple(plan["permutation"])
                            stable(locks["after"],key,m["after_sha256"],"permutation-dependent output")
                        saved[k,ad,policy][qid] = p["first_id"],p["logits"]
                    check(vid not in values[k,ad,policy], "duplicate view")
                    values[k,ad,policy][vid] = answer(row,pred)
    grid = [(k,a) for k in (16,64) for a in ("m512","e1_map")]
    check(set(values)=={(k,a,p) for k,a in grid for p in ["g1",*POLICIES]}, "missing arm")
    replay = [dict(k=k,adapter=ad,**compare(saved[k,ad,"g1"],saved[k,ad,"identity"])) for k,ad in grid]
    return panels,values,locks,saved,replay,dict(files=files,runs=runs,tokenizer=rs.TOKENIZER)


def specificity(tab, info, rows, values):
    """Average same-axis minus orthogonal response; identity cancels algebraically."""
    samples, group = [], []
    for r in rows:
        h, v = (mirror(r["loc"],axis) for axis in "hv")
        result = []
        for mode in MODES:
            a,b = [values[mode+"_"+axis][r["view_id"]] for axis in "hv"]
            for key in ("scores","raw","forced"):
                def contrast(x):
                    return (x[key][h]-x[key][v] if key=="scores" else
                            int(x[key]==h)-int(x[key]==v))
                result.append((contrast(a)-contrast(b))/2)
        samples.append(result)
        group.append(r["category"])
    x = np.asarray(samples)
    table = np.column_stack((x, x[:,6:]-x[:,3:6]-x[:,:3]))
    reps = bootstrap(table, group, info["draws"], info["seed"])
    for i,mode in enumerate((*MODES,"interaction")):
        for j,key in enumerate(("logit","raw","forced")):
            col = i*3+j
            tab["specificity"].append(dict(**{k:v for k,v in info.items() if k not in ("seed","draws")},
                mode=mode,metric=key,n=len(rows),products=len(set(group)),value=table[:,col].mean(),
                **interval(None if reps is None else reps[:,col])))


def verify_cache(panels,locks,saved):
    from .host import tensor_hash
    from .routes_map_extract import load
    report = []
    for panel, rows in panels.items():
        for row in rows:
            vid = row["view_id"]
            q,qid,sha = load(vid,row["image_sha256"])
            for k in (16,64):
                idx, ref = locks["raw"][vid,k]
                check(tensor_hash(q["z"][idx])==ref, "cached original")
                n = 0
                for axis in "hv":
                    stats = order_stats(idx,axis)
                    n += stats["inversions"]
                    report.append(dict(panel=panel,group=row["group_id"],k=k,axis=axis,**stats,
                                       cache=qid,sha256=sha))
                    if not stats["moved"]:
                        for old,new in (("identity","order_"+axis),("rope_"+axis,"both_"+axis)):
                            for ad in ("m512","e1_map"):
                                for question in row["questions"].values():
                                    key = question["question_id"]
                                    check(saved[k,ad,old][key]==saved[k,ad,new][key],"no-op changed output")
                check(n==k*(k-1)//2, "inversion partition")
    return report


def summarize(panels,values,locks,draws,seed):
    tables = defaultdict(list)
    pooled = [r for rows in panels.values() for r in rows]
    for k in (16,64):
        for ad in ("m512","e1_map"):
            by = {p:values[k,ad,p] for p in POLICIES}
            for panel,part in [*panels.items(), ("pooled",pooled)]:
                for subset in ("visible","tiny","normal","invisible","both_active"):
                    if panel!="pooled" and subset in ("tiny","both_active"):
                        continue
                    if subset=="both_active":
                        rows = [r for r in part if r["visibility"]=="visible" and all(
                            order_stats(locks["raw"][r["view_id"],k][0],a)["moved"] for a in "hv")]
                    else:
                        rows = [r for r in part if subset in slices(r)]
                    if not rows:
                        continue
                    info = dict(k=k,adapter=ad,panel=panel,subset=subset)
                    for axis in "hv":
                        arms = [by["identity"], *(by[m+"_"+axis] for m in MODES)]
                        contrasts(tables,dict(**info,axis=axis),rows,arms,axis,draws,seed)
                    if rows[0]["visibility"]=="visible":
                        specificity(tables,dict(**info,draws=draws,seed=seed),rows,by)
    return tables


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(a.out.parent.resolve()==(root/"scores").resolve() and a.out.name.startswith("axis-audit-")
          and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and a.bootstrap>0 and a.seed>=0, "CPU audit")
    panels,values,locks,saved,replay,meta = collect(root,jobs(root,a.runs))
    order = verify_cache(panels,locks,saved)
    tables = summarize(panels,values,locks,a.bootstrap,a.seed)
    tables["replay"], tables["order"] = replay,order
    a.out.mkdir(exist_ok=True)
    hashes = {}
    for name,rows in tables.items():
        path = a.out/(name+".csv")
        with path.open("x",newline="",encoding="utf-8") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        hashes[path.name] = digest(path)
    exact = all(r["first_changed"]==r["logits_changed"]==0 for r in replay)
    sources = {n:digest(Path(__file__).with_name(n+".py")) for n in ("axis_audit","reference_score",
        "paired_reference_audit","control_score","field_order","score","score_io","score_compare",
        "host","routes_map_extract")}
    summary = dict(**meta,config=digest(CONFIG),outputs=hashes,command=sys.argv,source=sources,
                   groups=384,replay_exact=exact,seed=a.seed,bootstrap=a.bootstrap)
    with (a.out/"summary.json").open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print(replay)
    check(exact,"identity vs G1: see replay.csv")


if __name__=="__main__":
    main()
