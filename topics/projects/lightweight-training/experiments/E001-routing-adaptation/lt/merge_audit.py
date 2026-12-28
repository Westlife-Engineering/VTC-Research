"""M1: separate the effect of a salient site, its visual content and the auxiliary map."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from math import isqrt
import os
from pathlib import Path
import sys

import numpy as np

from .control_score import digest, load_panels, read, run_predictions, stable
from .field_order import TOKENIZER, tokens, positions
from .score import bootstrap, slices
from .score_io import FIELDS, NONE, check

CONFIG = Path(__file__).resolve().parents[1]/"configs/m1.json"
SHA = "778351b22ee497ef0a7af116cc926e7c7ad110ecc5c525312330d433dada246b"
PAIRS = [
    ("merge_mix","merge_anchor"), ("merge_mix","merge_peak"), ("merge_mix","wide"),
    ("merge_mix","merge_half"), ("merge_mix","merge_roll"), ("merge_mix","merge_single"),
    ("merge_peak","merge_anchor"), ("merge_single","merge_anchor"), ("merge_anchor","merge_mean"),
    ("merge_mean","merge_avg"), ("reserve_mix","reserve_mean"), ("reserve_mix","reserve_peak"),
]
QUADS = ("upper-left","upper-right","lower-left","lower-right")


def quadrant(idx):
    return QUADS[2*int(idx//16>=8)+int(idx%16>=8)]


def fixed_groups(k):
    side = 16//isqrt(k)
    return [[(y+a)*16+x+b for a in range(side) for b in range(side)]
            for y in range(0,16,side) for x in range(0,16,side)]


def mix_controls(peak, mix):
    # The full field median is absent from layouts. Infer its implied value from one active cell.
    v, alpha = np.asarray(peak), np.asarray(mix)
    active = np.flatnonzero((alpha>0)&(alpha<1))
    check(active.size>0, "no interior mix")
    i = active[0]
    med = (v[i]-alpha[i]*max(v))/(1-alpha[i])
    check(np.allclose(alpha,np.clip((v-med)/max(max(v)-med,1e-6),0,1),rtol=0,atol=1e-9),
          "inconsistent peak weighting")
    return med


def layout(slots, k):
    """One input, all observed routes. Check exact output metadata, never infer a peak from truth."""
    anchor = slots["merge_anchor"]
    peak = anchor["meta"]["peaks"]
    v = anchor["meta"]["selected_wide"]
    top = min(zip(peak,v),key=lambda p:(-p[1],p[0]))[0]
    check(sorted(anchor["sources"])==fixed_groups(k), "wrong coverage")
    by_group = {tuple(g):(i,s) for g,i,s in zip(anchor["sources"],peak,v,strict=True)}
    fixed_alpha = slots["merge_mix"]["meta"]["peak_mix"]
    med = mix_controls(v, fixed_alpha)
    check(np.isclose(med,mix_controls(slots["reserve_mix"]["meta"]["selected_wide"],
                                     slots["reserve_mix"]["meta"]["peak_mix"]),rtol=0,atol=1e-8),
          "inconsistent median")
    check(slots["merge_roll"]["meta"]["peak_mix"]==fixed_alpha[k//2:]+fixed_alpha[:k//2], "roll mismatch")
    for route, slot in slots.items():
        idx, groups, m = slot["idx"], slot["sources"], slot["meta"]
        check(m["name"]==route and len(idx)==k and idx==sorted(set(idx)) and len(groups)==k, "indices")
        if route in ("wide","global"):
            check(groups==[[i] for i in idx], "unexpected sources")
            if route=="wide":
                check(top in idx, "wide dropped maximum")
                if "selected_wide" in m:
                    vals = dict(zip(idx,m["selected_wide"],strict=True))
                    check(max(vals,key=vals.get)==top and vals[top]==max(v), "max drift")
                    for g,(p,s) in by_group.items():
                        hits = [i for i in g if i in vals]
                        if hits:
                            check(max(hits,key=vals.get)==p and vals[p]==s, "top-k inconsistency")
            continue
        check(sorted(i for g in groups for i in g)==list(range(256)), "overlap or gap")
        peaks = m["peaks"]
        check(all(i in g and p in g for i,p,g in zip(idx,peaks,groups,strict=True)), "anchor outside group")
        check(top in peaks and m["selected_wide"][peaks.index(top)]==max(v) or route=="merge_avg", "top drift")
        first = route in ("merge_mean","merge_avg")
        check(idx==([g[0] for g in groups] if first else peaks), "wrong anchor")
        if route.startswith("merge_"):
            check(all((p==by_group[tuple(g)][0] and
                       (s<=by_group[tuple(g)][1] if route=="merge_avg" else s==by_group[tuple(g)][1]))
                      for g,p,s in zip(groups,peaks,m["selected_wide"],strict=True)), "groups or scalar drift")
        else:
            ref = slots["reserve_mix"]
            check(groups==ref["sources"] and idx==ref["idx"] and
                  m["selected_wide"]==ref["meta"]["selected_wide"], "reserve drift")
        if route.endswith("_peak"):
            expected = [1]*k
        elif route=="merge_single":
            expected = [int(i==top) for i in idx]
        elif route=="merge_half":
            expected = [.5]*k
        elif route.endswith("_mix") or route=="merge_roll":
            continue
        else:
            expected = [0]*k
        check(m["peak_mix"]==expected, "wrong mixture")
    if "merge_avg" in slots:
        avg, mean = slots["merge_avg"], slots["merge_mean"]
        check(avg["feature_sha256"]==mean["feature_sha256"] and avg["extra_sha256"]!=mean["extra_sha256"],
              "scalar contrast")
        for group in (("merge_anchor","merge_peak","merge_mix","merge_roll","merge_single","merge_half"),
                      ("reserve_mean","reserve_peak","reserve_mix")):
            check(len({slots[f]["extra_sha256"] for f in group})==1, "map drift")
    return top


def collect(d, job, panels, tok, locks, files, layouts, answers):
    c = read(d/"config.json")
    check(read(d/"exit.json")["status"]=="passed", "worker incomplete")
    check(all(c[k]==v for k,v in job.items() if k!="parents") and c["fields"]==list(FIELDS)
          and c.get("micro_eval",4)==4 and c["ref_k"]==[16] and c["side"]==448, "protocol drift")
    a, k = c["adapter"].split("_")[1], c["k"]
    arms = {c["adapter"]+"/"+r for r in c["routes"]}
    run = run_predictions(d, panels, 1, arms, locks, defaultdict(lambda:defaultdict(dict)), files)
    stable(locks["compare"],"snapshot",run["source_sha256"],"source drift")
    stable(locks["compare"],a,run["protocol"]["weights"],"weight drift")
    check(run["batches"]==[4], "different microbatch")
    for module in ("routes", "routes_merge", "evidence", "learn"):
        f = f"lt/{module}.py"
        src = Path(c["source_dir"])
        check(digest(src/f)==read(src/"sha256.json")[f], "changed worker source")
    rows = [r for name in c["manifests"] for r in panels[Path(name).stem]]
    with gzip.open(d/"layouts.jsonl.gz") as trace, (d/"pred.jsonl").open() as data:
        for row in rows:
            vid = row["view_id"]
            for route in c["routes"]:
                item = json.loads(next(trace))
                ref,s = item["slots"]
                stable(locks["refs"],row["support_view_ids"][0],ref,"reference")
                signature = [s["idx"],s["sources"],s["feature_sha256"],item["positions"]]
                stable(locks["same"],(k,route,vid),signature,"adapter inputs")
                if a=="map":
                    check(s["meta"]["control"]=="aligned" and s["meta"]["evidence"]=="map" and
                          len(s["extra_sha256"])==64, "map")
                else:
                    check("extra_sha256" not in s, "unexpected scalar")
                layouts[k,a,vid][route] = s
                pred = {}
                for f,sig in zip(FIELDS,item["positions"],strict=True):
                    p = json.loads(next(data))
                    q = row["questions"][f]
                    check(p["layout_id"]==item["id"] and p["question_id"]==q["question_id"]
                          and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"], "request or token")
                    check(positions(tokens(tok,q["prompt"],1),item["slots"],16)==(sig,p["length"]), "m-rope")
                    pred[f] = p
                answers[k,a,route][vid] = pred
    return dict(**run, label=c["label"], k=k, adapter=a, routes=c["routes"])


def specific(p, truth):
    scores = {s:v for s,v in zip(p["option_order"],p["logits"],strict=True) if s!=NONE}
    v = scores[truth]
    rank = 1+sum(x>v for x in scores.values())+(sum(x==v for x in scores.values())-1)*.5
    return max(scores,key=scores.get),rank


def observation(row, pred, peak):
    q = row["questions"]
    answers = {f:q[f]["option_ids"].get(p["pred"]) for f,p in pred.items()}
    vis = dict(zip(pred["vis"]["option_order"],pred["vis"]["logits"]))
    flags = dict(alarm=answers["vis"]=="Yes", margin=vis["Yes"]-vis["No"],
                 loc_alarm=answers["loc"] not in (None,NONE), type_alarm=answers["type"] not in (None,NONE))
    if row["visibility"]=="visible":
        loc, lr = specific(pred["loc"],row["loc"])
        typ, tr = specific(pred["type"],row["code"])
        flags.update(loc=answers["loc"]==row["loc"], type=answers["type"]==row["code"],
                     forced_loc=loc==row["loc"], forced_type=typ==row["code"],
                     forced_both=loc==row["loc"] and typ==row["code"], loc_rank=lr, type_rank=tr,
                     follow=loc==quadrant(peak), raw_follow=answers["loc"]==quadrant(peak))
        flags["singles"] = flags["alarm"] and flags["type"] and flags["loc"]
    return flags


def groups(rows, peaks):
    subsets = defaultdict(list)
    for i,r in enumerate(rows):
        state = r["visibility"]
        subsets[state].append(i)
        if state=="visible":
            match = "peak_right" if r["loc"]==quadrant(peaks[r["view_id"]]) else "peak_wrong"
            subsets[match].append(i)
            if "tiny" in slices(r):
                subsets["tiny"].append(i)
                subsets["tiny_"+match].append(i)
            if r["mask_pixels"]<=1048:
                subsets["area_le_1048"].append(i)
    return subsets


def summarize(name, rows, peaks, answers, draws, seed, tables):
    for a in ("m512","map"):
        routes = [r for k,b,r in answers if k==16 and b==a]
        readings = {(k,r):[observation(x,answers[k,a,r][x["view_id"]],peaks[x["view_id"]]) for x in rows]
                    for k in (16,64) for r in routes}
        for tag,ix in groups(rows,peaks).items():
            ids = [rows[i]["group_id"] for i in ix]
            metrics = list(next(iter(readings.values()))[ix[0]])
            data = np.array([[[list(v[i].values()) for i in ix] for v in readings.values()]])[0].transpose(1,0,2)
            pairs = [(x,y) for x,y in PAIRS if y in routes]
            left = np.array([routes.index(x) for x,_ in pairs])
            right = np.array([routes.index(y) for _,y in pairs])
            reps = bootstrap(data.reshape(len(ix),-1),ids,draws,seed)
            obs = data.reshape(len(ix),2,len(routes),-1)
            delta = obs[:,:,left]-obs[:,:,right]
            if reps is not None:
                reps = reps.reshape(draws,2,len(routes),-1)
                diffs = reps[:,:,left]-reps[:,:,right]
                ci = np.percentile(diffs,[2.5,97.5],axis=0)
                interaction = np.percentile(diffs[:,0]-diffs[:,1],[2.5,97.5],axis=0)
            for j,(x,y) in enumerate(pairs):
                for m,metric in enumerate(metrics):
                    meta = dict(panel=name,adapter=a,subset=tag,n=len(ix),left=x,right=y,metric=metric)
                    for h,k in enumerate((16,64)):
                        d = delta[:,h,j,m]
                        lo,hi = (None,None) if reps is None else ci[:,h,j,m]
                        tables["contrast"].append(dict(**meta,k=k,lhs=obs[:,h,left[j],m].mean(),
                            rhs=obs[:,h,right[j],m].mean(),delta=d.mean(),lo=lo,hi=hi,
                            up=int((d>0).sum()),down=int((d<0).sum())))
                    lo,hi = (None,None) if reps is None else interaction[:,j,m]
                    tables["budget"].append(dict(**meta,delta=(delta[:,0,j,m]-delta[:,1,j,m]).mean(),lo=lo,hi=hi))


def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--runs",type=Path,nargs="+",required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    args = parser.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(args.out.parent.resolve()==(root/"scores").resolve() and args.out.name.startswith("merge-audit-")
          and args.bootstrap>0 and digest(CONFIG)==SHA, "configuration")
    files, locks, layouts, answers = [],defaultdict(dict),defaultdict(dict),defaultdict(dict)
    panels = load_panels(root/"manifests",["dev1","dev2"],1,files)
    token_hash = digest(TOKENIZER)
    check(token_hash==read(root/"provenance/model.json")["files"][str(TOKENIZER)][0],"tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    jobs = {j["label"]:j for j in read(CONFIG)["jobs"]}
    paths = {read(d/"config.json")["label"]:d for d in args.runs}
    check(len(paths)==len(args.runs) and paths.keys()==jobs.keys(), "missing run")
    runs = []
    for label,job in jobs.items():
        d = paths[label]
        check((d/"evidence.json").exists(), "unregistered run")
        runs.append(collect(d,job,panels,tok,locks,files,layouts,answers))
        print(label,d.name,runs[-1]["hashes"]["pred.jsonl"],flush=True)
    tables, peaks = defaultdict(list), {}
    for (k,a,vid),slots in layouts.items():
        check(len(slots)==12,"incomplete layout")
        stable(peaks,vid,layout(slots,k),"highest cell")
    for name,rows in panels.items():
        for r in rows:
            vid = r["view_id"]
            peak = peaks[vid]
            tables["peaks"].append(dict(panel=name,group_id=r["group_id"],peak=peak,quadrant=quadrant(peak),
                                       truth=r["loc"],mask_pixels=r["mask_pixels"]))
        print(name,{k:len(v) for k,v in groups(rows,peaks).items()},flush=True)
        summarize(name,rows,peaks,answers,args.bootstrap,args.seed,tables)
    args.out.mkdir(exist_ok=True)
    outputs = {}
    for name,records in tables.items():
        path = args.out/(name+".csv")
        with path.open("x",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        outputs[path.name] = digest(path)
    source = {k:digest(Path(__file__).with_name(k+".py")) for k in
              ("merge_audit","field_order","control_score","score","score_io","score_compare")}
    summary = dict(command=[sys.executable,"-B","-m","lt.merge_audit",*sys.argv[1:]],python=sys.version,
                   numpy=np.__version__,bootstrap=args.bootstrap,seed=args.seed,source=source,config=SHA,
                   tokenizer=token_hash,files=files,runs=runs,outputs=outputs)
    with (args.out/"summary.json").open("x") as stream:
        json.dump(summary,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(outputs)


if __name__=="__main__":
    main()
