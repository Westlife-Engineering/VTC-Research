"""R69 branch audit. Workpiece-level, fixed-size gate permutations, no inference."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys

import numpy as np

from .control_score import digest, load_panels, read, stable
from .field_order import TOKENIZER, collect
from .score import bootstrap, slices
from .score_io import FIELDS, check, read_jsonl

TRAIN = "0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a"
IDS = {
    (1,"none"): "20261227T221746Z-gpu41-c5229e5804f74f199880d76eef4cdcd7",
    (1,"m512"): "20261227T221747Z-gpu41-36b5ce81886d454db1986e51c08cdf13",
    (2,"none"): "20261227T221747Z-gpu41-3ec49c1ded7a4477b6cd2378a105023a",
    (2,"m512"): "20261227T221747Z-gpu41-be0f964324a04c51b1b4eb41e7418df9",
}
METRICS = (*FIELDS, "mean4", "all4")


def signature(d):
    return sha256(json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def threshold(scores):
    # Every product has exactly eight training normals, so the pooled median has equal product weights.
    check(len({len(v) for v in scores.values()})==1,"unequal product counts")
    values = [v for sample in scores.values() for v in sample]
    center = median(values)
    mad = median(abs(x-center) for x in values)
    check(mad>0,"zero MAD")
    return center,mad,center+1.255*1.4826*mad


def verify_gate(root, d, shot, panels, files):
    check(read(d/"exit.json")["status"]=="passed","gate fit incomplete")
    c, fit, gate = [read(d/f) for f in ("config.json","fit.json","gate.json")]
    check(c["fit_gate"] and c["taps"]==[8,16,24] and c["slots"]==list(range(shot))==fit["slots"]
          and c["side"]==448 and fit["usable"] and fit["complete"] and gate["shot"]==shot
          and gate["hw"]==[16,16] and fit["gate_sha256"]==digest(d/"gate.json"),"fit protocol")
    hashes = {p:digest(d/p) for p in ("scores.jsonl","example.json","config.json","fit.json","gate.json","exit.json")}
    receipt = read(d/"evidence.json")
    check(all(receipt[k]["sha256"]==h for k,h in hashes.items()) and fit["scores_file_sha256"]==hashes["scores.jsonl"]
          and fit["example_sha256"]==hashes["example.json"],"fit evidence")
    route = root/"manifests/route.jsonl"
    check(digest(route)==TRAIN==fit["manifest_sha256"] and c["manifests"]=={str(route):TRAIN},"training panel")
    rows = list(read_jsonl(route,files))
    normals = [(i,r) for i,r in enumerate(rows) if r["visibility"]=="normal"]
    check(len(rows)==768 and len(normals)==192==fit["processed"],"fit population")
    for k,s in (("group_id","support_group_ids"),("view_id","support_view_ids"),("image_sha256","support_sha256s")):
        query = {r[k] for r in rows}
        refs = {v for _,r in normals for v in r[s][:shot]}
        dev = {v for rs in panels.values() for r in rs for v in (r[k],*r[s][:shot])}
        check(len(query)==768 and query.isdisjoint(refs) and dev.isdisjoint(query|refs),"train/dev overlap")
    scores = defaultdict(list)
    example = read(d/"example.json")
    taps = np.asarray([example["maps"][k] for k in ("z","h8","h16","h24")])
    total = taps.sum(axis=0)
    top = np.argsort(-total,kind="stable")[:2]
    samples = list(read_jsonl(d/"scores.jsonl",files))
    check(taps.shape==(4,256) and samples[0]==example["record"] and top.tolist()==samples[0]["top2"]
          and total[top].tolist()==samples[0]["values"],"fit example")
    for j,((i,r),x) in enumerate(zip(normals,samples,strict=True)):
        check(r["role"]==r["support_role"]=="train" and x["ordinal"]==j and x["route_index"]==i
              and x["product"]==r["category"] and x["camera"]==r["camera"],"normal identity")
        for k,s in (("group_id","support_group_ids"),("view_id","support_view_ids"),("image_sha256","support_sha256s")):
            check(r[k]==x["query"][k] and r[s][:shot]==[z[k] for z in x["supports"]],"fit query/support")
        check(len(set(x["top2"]))==2 and max(x["top2"])<256 and min(x["top2"])>=0
              and 8>=x["values"][0]>=x["values"][1]>=0 and sum(x["values"])==x["F"],"F fit")
        scores[r["category"]].append(x["F"])
    counts = {k:len(v) for k,v in scores.items()}
    check(counts==gate["counts"] and len(counts)==24 and set(counts.values())=={8},"product coverage")
    for k,v in zip(("median","mad","cut"),threshold(scores),strict=True):
        check(gate[k]==fit[k]==v,"threshold mismatch")
    check(gate["scores_sha256"]==signature({k:sorted(v) for k,v in scores.items()})
          and gate["sha256"]==fit["gate_content_sha256"]==signature({k:v for k,v in gate.items() if k!="sha256"}),
          "content digest")
    return dict(run_id=d.name,hashes=hashes,gate=gate,training_ub=sum(x["F"]>=gate["cut"] for x in samples))


def branch(score, gate):
    check(0<=score<=16,"invalid F")
    return "ub" if score>=gate["cut"] else "lf"


def verify_decision(items, gate, shot):
    name = f"r69-{shot}s"
    chosen = items[name]
    meta = chosen["slots"][-1]["meta"]
    arm = branch(meta["F"],gate)
    check(meta["gate_sha256"]==gate["sha256"] and meta["cut"]==gate["cut"] and meta["shot"]==shot
          and meta["branch"]==arm and items[arm]["slots"][-1]["meta"]["branch"]==arm,"gate decision")
    other = items[arm]
    check(chosen["positions"]==other["positions"] and chosen["slots"][:-1]==other["slots"][:-1],
          "position or support drift")
    left,right = (x["slots"][-1] for x in (chosen,other))
    check({k:v for k,v in left.items() if k!="meta"}=={k:v for k,v in right.items() if k!="meta"},
          "branch content drift")
    return arm,meta["F"]


def hits(qs, preds):
    detail = [preds[qs[f]["question_id"]]["pred"]==qs[f]["answer"] for f in FIELDS]
    return [*detail,sum(detail)/4,all(detail)]


def permutation(n, m, draws, seed):
    # Exactly m UB slots per permutation, with all four questions moved as one.
    rng = np.random.default_rng(seed)
    mask = np.zeros((draws,n),dtype=bool)
    if m:
        order = rng.random(mask.shape).argpartition(m-1,axis=1)[:,:m]
        mask[np.arange(draws)[:,None],order] = True
    return mask


def compare(lf, ub, high, ids, draws, seed, permutations):
    check(len(set(ids))==len(ids)>0 and lf.shape==ub.shape==(len(ids),len(METRICS)), "group coverage")
    n,m = len(ids),int(high.sum())
    rate = m/n
    selected = np.where(high[:,None],ub,lf)
    d = ub-lf
    fixed_l,fixed_u,actual = [x.mean(0) for x in (lf,ub,selected)]
    fixed = np.maximum(fixed_l,fixed_u)
    random = fixed_l+rate*d.mean(0)
    best = np.maximum(lf,ub).mean(0)
    best_m = fixed_l + np.sort(d,axis=0)[n-m:].sum(0)/n
    perm = fixed_l + permutation(n,m,permutations,seed) @ d / n
    lower,upper = np.percentile(perm,[2.5,97.5],axis=0)
    # Keep the same dispatch ratio as the observed subset for the random benchmark.
    cols = np.stack([lf,ub,selected,np.maximum(lf,ub)],axis=1)
    reps = bootstrap(cols.reshape(n,-1),ids,draws,seed)
    if reps is not None:
        a,b,x,y = reps.reshape(draws,4,-1).transpose(1,0,2)
        diffs = dict(lf=x-a,ub=x-b,fixed=x-np.maximum(a,b),random=x-(a+rate*(b-a)),room=y-x)
        ci = {k:np.percentile(v,[2.5,97.5],axis=0) for k,v in diffs.items()}
    for j, metric in enumerate(METRICS):
        gain = d[:,j]>0
        loss = d[:,j]<0
        result = dict(metric=metric,n=n,high=m,lf=fixed_l[j],ub=fixed_u[j],gate=actual[j],
                      fixed=fixed[j],fixed_arm="tie" if fixed_l[j]==fixed_u[j] else "lf" if fixed_l[j]>fixed_u[j] else "ub",
                      random=random[j],perm_lo=lower[j],perm_hi=upper[j],oracle=best[j],oracle_ratio=best_m[j],
                      gate_minus_fixed=actual[j]-fixed[j],gate_minus_random=actual[j]-random[j],
                      ub_better=int(gain.sum()),lf_better=int(loss.sum()),
                      routed_ub_better=int((high&gain).sum()),routed_ub_worse=int((high&loss).sum()),
                      high_adv=d[high,j].mean() if m else None,low_adv=d[~high,j].mean() if m<n else None)
        for key in ("lf","ub","fixed","random","room"):
            result[key+"_lo"],result[key+"_hi"] = (None,None) if reps is None else ci[key][:,j]
        yield result


def analyze(rows, route, predictions, meta, args, tables):
    values, selected = [], []
    subsets = defaultdict(list)
    for i,r in enumerate(rows):
        gid,qs = r["group_id"],r["questions"]
        arm,score,common = route[r["view_id"]]
        for q in qs.values():
            p,qref = (predictions[k][q["question_id"]] for k in ("gate",arm))
            check(all(p[k]==qref[k] for k in p if k not in ("layout_id","route")),"branch prediction mismatch")
        pair = [hits(qs,predictions[k]) for k in ("lf","ub")]
        values.append(pair)
        selected.append(arm=="ub")
        for tag in slices(r):
            subsets[tag].append(i)
        identical = [predictions["lf"][q["question_id"]]["pred"]==predictions["ub"][q["question_id"]]["pred"]
                     for q in qs.values()]
        tables["items"].append(dict(**meta,group_id=gid,visibility=r["visibility"],F=score,branch=arm,
                                   overlap=common,same_answers=sum(identical),lf=pair[0][4],ub=pair[1][4],
                                   oracle_by_question=sum(max(pair[0][j],pair[1][j]) for j in range(4))/4))
    values = np.asarray(values,dtype=float)
    high = np.asarray(selected)
    for subset,idx in subsets.items():
        lf,ub = values[idx].transpose(1,0,2)
        ids = [rows[i]["group_id"] for i in idx]
        for result in compare(lf,ub,high[idx],ids,args.bootstrap,args.seed,args.permutations):
            tables["scores"].append(dict(**meta,subset=subset,**result))
        for above in (False,True):
            group = [i for i in idx if high[i]==above]
            if not group:
                continue
            for branch_name in ("lf","ub"):
                answers = [predictions[branch_name][question["question_id"]]["pred"]
                           for i in group for question in [rows[i]["questions"]["vis"]]]
                alarms = [rows[i]["questions"]["vis"]["option_ids"].get(x)=="Yes" for i,x in zip(group,answers)]
                tables["risk"].append(dict(**meta,subset=subset,high=above,route=branch_name,n=len(group),
                                          deployed=(branch_name=="ub")==above,alarms=sum(alarms),
                                          invalid=sum(x not in ("A","B") for x in answers)))


def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--permutations",type=int,default=10000)
    parser.add_argument("--seed",type=int,default=20261228)
    args = parser.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(args.out.parent.resolve()==(root/"scores").resolve() and args.out.name.startswith("r69-audit-")
          and min(args.bootstrap,args.permutations)>0,"output or draws")
    runs, fits, tables, files = [],[],defaultdict(list),[]
    token_hash = digest(TOKENIZER)
    check(token_hash==read(root/"provenance/model.json")["files"][str(TOKENIZER)][0],"tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    for shot in (1,2):
        locks, arms, routes = defaultdict(dict), defaultdict(dict), {}
        panels = load_panels(root/"manifests",["dev1","dev2"],shot,files)
        name = f"r69-{shot}s"
        for adapter in ("none","m512"):
            d = root/"runs"/IDS[shot,adapter]
            check(read(d/"exit.json")["status"]=="passed","incomplete evaluation")
            c = read(d/"config.json")
            path = Path(c["gate"])
            check(c["label"]==f"R69-dev-{shot}-{adapter}" and c["adapter"]==adapter and path.parent.name in c["parents"]
                  and c["gate_sha256"]==digest(path) and c["k"]==64 and c["ref_k"]==[16//shot]*shot
                  and c["taps"]==[8,16,24] and c["side"]==448 and c["routes"]==[name,"lf","ub","wide","global"]
                  and c["panels"]==["dev1","dev2"] and c["start"]==0 and c["stop"] is None and c["stride"]==1,
                  "gate protocol")
            stable(locks["shared"],"gate",str(path),"gate file")
            if adapter=="none":
                fits.append(verify_gate(root,path.parent,shot,panels,files))
            gate = fits[-1]["gate"]
            run = collect(d,panels,shot,tok,locks,arms,files)
            check(run["batches"]==[4],"mixed batches")
            source = Path(c["source_dir"])
            for f in ("lt/routes_r69.py","lt/routes.py","lt/learn.py"):
                check(read(source/"sha256.json")[f]==digest(source/f),"source drift")
            runs.append(dict(**run,shot=shot,adapter=adapter))
            with gzip.open(d/"layouts.jsonl.gz") as stream:
                for file in c["manifests"]:
                    for r in panels[Path(file).stem]:
                        items = {k:json.loads(next(stream)) for k in c["routes"]}
                        chosen,score = verify_decision(items,gate,shot)
                        lf,ub = (items[b]["slots"][-1]["idx"] for b in ("lf","ub"))
                        stable(routes,r["view_id"],(chosen,score,len(set(lf)&set(ub))),"dispatch drift")
            pred = {k:arms[adapter+"/"+(name if k=="gate" else k)] for k in ("lf","ub","gate")}
            for panel,rows in panels.items():
                analyze(rows,routes,pred,dict(panel=panel,shot=shot,adapter=adapter),args,tables)
            print(d.name,shot,adapter,run["hashes"]["pred.jsonl"],flush=True)
    args.out.mkdir(exist_ok=True)
    outputs = {}
    for key, records in tables.items():
        path = args.out/(key+".csv")
        with path.open("x",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        outputs[path.name] = digest(path)
    source = {k:digest(Path(__file__).with_name(k+".py")) for k in
              ("r69_audit","field_order","control_score","score","score_io","score_compare")}
    summary = dict(command=[sys.executable,"-B","-m","lt.r69_audit",*sys.argv[1:]],python=sys.version,
                   numpy=np.__version__,bootstrap=args.bootstrap,permutations=args.permutations,seed=args.seed,
                   source=source,fits=fits,tokenizer=token_hash,files=files,runs=runs,outputs=outputs)
    with (args.out/"summary.json").open("x") as stream:
        json.dump(summary,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(outputs)


if __name__=="__main__":
    main()
