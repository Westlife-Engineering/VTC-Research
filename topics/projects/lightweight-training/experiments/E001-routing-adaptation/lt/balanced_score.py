"""B1 binding-only E001 scoring with paired block bootstrap and support identity controls."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from .control_score import digest, model_lock, read, stable
from .field_order import TOKENIZER, positions, tokens
from .score import bootstrap
from .score_io import NONE, STEMS_V1, check, load_manifest, load_predictions, unique_keys

LOCK = {
    "bind_warm": "6a77aca06f5118f3e568eadb5c70c873669c7269fcdab7e2d05117b577a3f606",
    "bind_tune": "d8b08b1b011914207171bccc8feacc778c5b6c52ba5863975cd4e87355feac04",
    "bind_dev1": "b85c0d44d7eabdb55ea7fc37f04f923250590390ae91cadfa7a8b37fb0f88b0d",
    "bind_dev2": "bdb970e7758f38127212beaa5ed1b793530d64b3c8c406f0eb00edfde065a107",
}


def question(r):
    return r["questions"]["binding"]


def validate(rows):
    pairs, blocks = defaultdict(list), defaultdict(list)
    prompts = {}
    for r in rows:
        pairs[r["pair_id"]].append(r)
        blocks[r["block_id"]].append(r)
        stable(prompts, question(r)["prompt"], r["block_id"], "duplicate prompt")
    for b, items in blocks.items():
        n = len(items)
        check(n in (4, 8) and all(r["block_size"] == n for r in items)
              and Counter(r["visibility"] for r in items)==dict(visible=n//2, normal=n//4, invisible=n//4),
              "incomplete block")
        check(len({question(r)["prompt"] for r in items}) == 1, "mixed menus")
        truth = [(p["code"], p["loc"]) for p in items if p["visibility"]=="visible"]
        check(len(set(truth))==n//2 and all(sorted(Counter(axis).values())==[n//4]*2 for axis in zip(*truth)),
              "unbalanced cells")
    result = []
    for items in pairs.values():
        check(len(items)==2, "incomplete pair")
        p, n = sorted(items, key=lambda r: r["visibility"]!="visible")
        check(p["visibility"]=="visible" and n["visibility"]!="visible" and p["block_id"]==n["block_id"]
              and p["mate_view_id"]==n["view_id"] and n["mate_view_id"]==p["view_id"], "wrong mate")
        result.append((p,n))
    return result


def panel(path, files):
    rows, qs, meta = load_manifest(path, ["binding"], files, 2)  # retain both IDs even for 1-shot
    name = path.stem
    check(files[-1]["sha256"] == LOCK[name] and len(rows)==len(qs)==meta["groups"], "manifest coverage")
    role = "design" if name.startswith("bind_dev") else "train"
    for r in rows:
        q = question(r)
        lines = q["prompt"].splitlines()
        check(r["version"]=="lt-balanced-binding-v1" and r["control"]==name and r["role"]==role
              and q["semantic_answer"]==(r["code"]+"@"+r["loc"] if r["visibility"]=="visible" else NONE)
              and q["parent_question_id"]!=q["question_id"] and len(lines)==7
              and lines[0]==STEMS_V1[role]["binding"] and lines[-1]=="Answer with one option letter only.",
              "template or semantic drift")
    validate(rows)
    return rows


def collect(path, name, panels, shot, tok, locks, files, arms):
    d = path.parent
    check(path.name in ("pred.jsonl", f"panel-{name}.jsonl") and read(d/"exit.json")["status"]=="passed",
          "expected completed worker predictions")
    c, result = read(d/"config.json"), read(d/"result.json")
    check(read(d/"request.json")["config_sha256"]==digest(d/"config.json") and result["complete"]
          and c["action"]=="eval" and c["fields"]==["binding"] and c["slots"]==list(range(shot))
          and c["start"]==0 and c["stride"]==1 and c["stop"] is None, "config or partial run")
    protocol = model_lock(c, result)
    if c.get("project"):
        check(digest(Path(c["project"])) == c["project_hash"], "projection mismatch")
    for k in ("model_revision", "dataset_revision", "side", "precision", "attention", "template_sha256"):
        stable(locks["shared"], k, protocol[k], k)
    stable(locks["weights"], c["adapter"], (protocol["weights"], c.get("init_sha256")), "weights")
    indexed = []
    for f, h in c["manifests"].items():
        tag = Path(f).stem
        check(tag in LOCK and digest(Path(f))==h==LOCK[tag], "unlocked manifest")
        if tag not in panels:
            panels[tag] = panel(Path(f), files)
        indexed.extend((tag,r) for r in panels[tag])
    check(name in c["panels"] and len(indexed)==result["processed"], "panel missing")
    expected = {question(r)["question_id"]: (dict(r, supports=r["supports"][:shot],
                support_view_ids=r["support_view_ids"][:shot]), "binding", question(r)) for _,r in indexed}
    raw = d/"pred.jsonl"
    preds = load_predictions([raw], expected, files)
    routes = [(c["adapter"],route) for route in c["routes"]]
    check(len(expected)==len(indexed) and set(routes)==preds.keys() and len(routes)==len(preds)
          and len(routes)*len(indexed)==result["predictions"]==result["layouts"], "arm coverage")
    projection = sha256()
    with gzip.open(d/"layouts.jsonl.gz") as stream, raw.open("rb") as log:
        for i, (tag, r) in enumerate(indexed):
            q = question(r)
            for j, key in enumerate(routes):
                line, trace = next(log), json.loads(next(stream), object_pairs_hook=unique_keys)
                p = preds[key][q["question_id"]]
                slots = trace["slots"]
                check(json.loads(line)==p and p["object_id"]==r["object_id"] and p["run_id"]==d.name
                      and trace["view_id"]==r["view_id"] and p["layout_id"]==trace["id"]==i*len(routes)+j
                      and trace["route"]==key[1] and p["option_order"]==[q["option_ids"][l] for l in q["letters"]],
                      "request order, option order or identity")
                check(tok.decode([p["first_id"]], skip_special_tokens=False)==p["pred"], "token decoding")
                if p["pred"] in q["letters"]:
                    check(p["logits"][q["letters"].index(p["pred"])]==max(p["logits"]), "greedy conflict")
                width = c["side"]//28
                lengths = [len(s["idx"]) for s in slots]
                ref = [width**2 if x=="full" else x for x in c["ref_k"]]
                check(lengths==p["kr"]+[p["kq"]]==ref+[width**2 if key[1]=="full" else c["k"]]
                      and p["kextra"]==0, "actual budget")
                stable(locks["shared"], "references", ref, "mixed reference budget")
                stable(locks["shared"], "full" if key[1]=="full" else "compressed", lengths, "mixed budget")
                stable(locks["lengths"], "/".join(key), lengths, "arm budget")
                for slot, vid in zip(slots[:-1], r["support_view_ids"][:shot], strict=True):
                    stable(locks["support"], vid, slot, "reference mismatch")
                check(all(len(bytes.fromhex(s["feature_sha256"]))==32 for s in slots), "feature hash")
                pos, length = positions(tokens(tok, q["prompt"], shot), slots, width)
                check(trace["positions"]==[pos] and length==p["length"], "position or length mismatch")
                if tag==name:
                    projection.update(line)
                    arm = "/".join(key)
                    check(q["question_id"] not in arms[arm], "duplicate arm")
                    arms[arm][q["question_id"]] = p
        check(not stream.read() and not log.read(), "unexpected tail")
    check(path==raw or digest(path)==projection.hexdigest(), "panel projection drift")
    hashes = {f:digest(d/f) for f in ("config.json","result.json","exit.json","request.json",
                                      "layouts.jsonl.gz","pred.jsonl",path.name)}
    if (d/"evidence.json").exists():
        frozen = read(d/"evidence.json")
        check(all(frozen[k]["sha256"]==v for k,v in hashes.items()), "evidence drift")
    return dict(run_id=d.name, adapter=c["adapter"], routes=c["routes"], hashes=hashes,
                projection_sha256=projection.hexdigest(), source=c["source_hash"], protocol=protocol)


def decision(r, p):
    q = question(r)
    raw = q["option_ids"].get(p["pred"])
    vals = dict(zip(p["option_order"], p["logits"], strict=True))
    null = vals.pop(NONE)
    chosen = max(vals, key=vals.get)
    winners = [k for k,v in vals.items() if v==vals[chosen]]
    actual = dict(accuracy=raw==q["semantic_answer"], alarm=raw not in (None,NONE), invalid=raw is None)
    if r["visibility"]=="visible":
        t, l = chosen.split("@")
        actual.update(forced=chosen==q["semantic_answer"], forced_type=t==r["code"], forced_loc=l==r["loc"],
                      tie=len(winners)>1, tie_credit=int(q["semantic_answer"] in winners)/len(winners))
    return actual, chosen, vals[chosen]-null


def strata(p, n):
    yield "all"
    ids, other = p["support_view_ids"], n["support_view_ids"]
    yield "same_first" if ids[0]==other[0] else "different_first"
    if ids==other:
        yield "same_both"


def observations(matches, records):
    events, blocks, detail = {}, defaultdict(list), []
    for p, n in matches:
        bid, pair = p["block_id"], p["pair_id"]
        (pos, chosen, pm), (neg, other, nm) = [decision(r,records[question(r)["question_id"]]) for r in (p,n)]
        pair_obs = dict(both_correct=pos["accuracy"] and neg["accuracy"],
                        both_classified=pos["alarm"] and neg["accuracy"],
                        positive_margin_higher=pm>nm, same_forced=chosen==other,
                        negative_forced_target=other==question(p)["semantic_answer"],
                        forced_gain=int(pos["forced"])-int(other==question(p)["semantic_answer"]))
        for scope in ("all", "full" if p["block_size"]==8 else "residual"):
            for match in strata(p,n):
                groups = {"visible":pos, "negative":neg, "pair":pair_obs}
                for r, raw in ((p,pos),(n,neg)):
                    events[scope,match,"all",bid,r["view_id"]] = {k:raw[k] for k in neg}
                if match=="all":
                    groups[n["visibility"]] = neg
                    if p["mask_pixels"]*400 < 1024**2:
                        groups["tiny"] = pos
                for group, stats in groups.items():
                    events[scope,match,group,bid,pair] = stats
        blocks[bid].append((pos,neg,chosen,pair_obs))
    for bid, group in blocks.items():
        k = len(group)
        pos,neg,chosen,paired = zip(*group)
        count = lambda items,key: sum(s[key] for s in items)
        correct, forced = count(pos,"accuracy"), count(pos,"forced")
        negative, both = count(neg,"accuracy"), count(paired,"both_correct")
        stats = dict(balanced_accuracy=(correct+negative)/(2*k), mean_visible=correct/k,
                     mean_forced=forced/k, mean_both=both/k, all_direct=correct==k, all_forced=forced==k,
                     all_pairs=both==k, multiple_forced=len(set(chosen))>1)
        scope = "full" if k==4 else "residual"
        if k==4:
            events["full","all","block",bid,bid] = dict(**stats, three_forced=forced>=3, three_direct=correct>=3)
        else:
            events[scope,"all","block",bid,bid] = stats
        events["all","all","block",bid,bid] = stats
        detail.append(dict(block_id=bid, scope=scope, pairs=k, direct=correct, forced=forced,
                           forced_type=count(pos,"forced_type"), forced_loc=count(pos,"forced_loc"),
                           negative=negative, both_correct=both, unique_forced=len(set(chosen))))
    return events, detail


def ceilings(matches):
    """In-panel majority ceilings. A singleton can always be memorized."""
    for scope, size in (("all",0),("full",8),("residual",4)):
        for match in ("all","same_first","same_both","different_first"):
            pairs = [(p,n) for p,n in matches if (not size or p["block_size"]==size) and match in strata(p,n)]
            if not pairs:
                continue
            for target in ("all", "visible", "type", "loc"):
                rows = [r for pair in pairs for r in (pair if target=="all" else pair[:1])]
                for side in ("prompt","category","first","both"):
                    cells = defaultdict(Counter)
                    for r in rows:
                        q = question(r)
                        key = dict(prompt=None, category=r["category"], first=r["support_view_ids"][0],
                                   both=tuple(r["support_view_ids"]))[side]
                        value = {"type":r["code"], "loc":r["loc"]}.get(target,q["semantic_answer"])
                        cells[q["prompt"],key][value] += 1
                    yield dict(scope=scope, match=match, target=target, side=side, n=len(rows),
                               cells=len(cells), singletons=sum(sum(c.values())==1 for c in cells.values()),
                               max_hits=sum(max(c.values()) for c in cells.values()))


def tables(rows, arms, base, draws, seed):
    matches = validate(rows)
    names = list(arms)
    check(base in names, f"missing baseline {base}")
    ref = names.index(base)
    output = dict(arm=[], paired=[], blocks=[], ceilings=list(ceilings(matches)))
    groups = defaultdict(list)
    for arm, records in arms.items():
        events, detail = observations(matches, records)
        output["blocks"].extend(dict(arm=arm, **r) for r in detail)
        for key, stats in events.items():
            groups[key[:3]].append((key[3:],stats))
    for (scope,match,group), flat in groups.items():
        n = len(flat)//len(names)
        ids = [k for k,_ in flat[:n]]
        check(all(k==ids[i%n] for i,(k,_) in enumerate(flat)), "unaligned units")
        bids = [b for b,_ in ids]
        data = np.asarray([list(stats.values()) for _,stats in flat], dtype=float)
        data = data.reshape(len(names),n,-1).transpose(1,0,2)
        reps = bootstrap(data.reshape(n,-1), bids, draws, seed)
        if reps is not None:
            reps = reps.reshape(draws,len(names),-1)
            ci = np.percentile(reps,[2.5,97.5],axis=0)
            diff_ci = np.percentile(reps-reps[:,[ref],:],[2.5,97.5],axis=0)
        for i,arm in enumerate(names):
            for j,metric in enumerate(flat[0][1]):
                meta = dict(scope=scope,match=match,group=group,metric=metric,arm=arm,n=n,blocks=len(set(bids)))
                x = data[:,i,j]
                binary = metric not in ("tie_credit","forced_gain","balanced_accuracy",
                                        "mean_visible","mean_forced","mean_both")
                lo,hi = (None,None) if reps is None else ci[:,i,j]
                output["arm"].append(dict(**meta,count=int(x.sum()) if binary else None,value=x.mean(),lo=lo,hi=hi))
                if i==ref:
                    continue
                delta = x-data[:,ref,j]
                lo,hi = (None,None) if reps is None else diff_ci[:,i,j]
                up,down = int((delta>0).sum()),int((delta<0).sum())
                success = binary and metric not in ("alarm","invalid","tie","negative_forced_target",
                                                    "same_forced","multiple_forced")
                output["paired"].append(dict(**meta,base_arm=base,delta=delta.mean(),lo=lo,hi=hi,up=up,down=down,
                                             rescued=up if success else None,lost=down if success else None))
    return output


def add_costs(scores, lengths):
    common, costs = {}, {}
    for arm, counts in lengths.items():
        full = arm.endswith("/full")
        stable(common, "references", counts[:-1], "mixed reference budget")
        stable(common, "full" if full else "compressed", counts, "mixed budget")
        costs[arm] = dict(kq=counts[-1], kr=sum(counts[:-1]), total=sum(counts), full_reference=full)
    for table in ("arm","paired","blocks"):
        for row in scores[table]:
            row.update(costs[row["arm"]])
            if table=="paired":
                left, right = row["arm"], row["base_arm"]
                row.update({"base_"+k:v for k,v in costs[right].items()})
                row["same_budget"] = lengths[left]==lengths[right]
                row["comparison"] = ("unequal_budget_reference" if not row["same_budget"] else
                                     "full_reference" if row["full_reference"] or row["base_full_reference"]
                                     else "matched")
    return costs


def main(argv=None):
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pred", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shot", type=int, choices=(1,2), default=1)
    parser.add_argument("--base", default="wide")
    parser.add_argument("--adapter", default="m512")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args(argv)
    check(args.seed>=0 and args.bootstrap>=0, "bootstrap")
    files, locks, arms = [], defaultdict(dict), defaultdict(dict)
    name = args.manifest.stem
    rows = panel(args.manifest, files)
    panels = {name:rows}
    token_hash = digest(TOKENIZER)
    receipt = read(Path(os.environ["LT_ROOT"])/"provenance/model.json")
    check(token_hash==receipt["files"][str(TOKENIZER)][0], "tokenizer drift")
    tok = Tokenizer.from_file(str(TOKENIZER))
    runs = [collect(p,name,panels,args.shot,tok,locks,files,arms) for p in args.pred]
    check(locks["shared"]["model_revision"]==receipt["revision"], "host revision drift")
    base = args.adapter+"/"+args.base
    scores = tables(rows, arms, base, args.bootstrap, args.seed)
    costs = add_costs(scores, locks["lengths"])
    outputs = {}
    args.out.mkdir(parents=True,exist_ok=True)
    for key,records in scores.items():
        if not records:
            continue
        path = args.out/(key+".csv")
        with path.open("x",newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        outputs[path.name] = digest(path)
    details = [dict(arm=arm,adapter=arm.split("/")[0],route=arm.split("/")[1],greedy_conflicts=0,
                    lengths=locks["lengths"][arm],questions=len(records),**costs[arm]) for arm,records in arms.items()]
    source = {k:digest(Path(__file__).with_name(k+".py")) for k in
              ("balanced_score","field_order","control_score","score","score_io","score_compare")}
    blocks = Counter(r["block_size"] for r in rows)
    meta = dict(name=name,groups=len(rows),pairs=len(rows)//2,shot=args.shot,
                full_blocks=blocks[8]//8,residual_blocks=blocks[4]//4)
    summary = dict(panel=meta,arms=details,base=base,bootstrap=args.bootstrap,seed=args.seed,
                   files=files,runs=runs,outputs=outputs,scorer=source,micro_eval=1,tokenizer=token_hash,
                   python=sys.version,numpy=np.__version__,command=[sys.executable,"-B","-m","lt.balanced_score",
                   *(sys.argv[1:] if argv is None else argv)])
    with (args.out/"summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(panel=meta,arms=list(arms),outputs=outputs)))


if __name__ == "__main__":
    main()
