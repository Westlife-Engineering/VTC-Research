"""Paired B4 binding diagnostics from frozen predictions. No inference or fitting."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from .control_score import digest, load_panels, read
from .field_order import TOKENIZER, collect
from .score import bootstrap, interval, slices
from .score_io import FIELDS, NONE, check, load_manifest

RUNS = {
    "E1-dev-map": "20261227T213946Z-gpu41-5cacfb1162474f14a65bb32db8550804",
    "E1-dev-level": "20261227T213946Z-gpu41-60df404418754a1fb20a9518bd863a4d",
    "E2-shift": "20261227T214730Z-gpu41-55f0e65028d643409ac3d04cd5135bf0",
    "R1-fit": "20261227T215513Z-gpu41-66b455b24c214d5d899b49867b928eaa",
    "B1-m512": "20261227T212737Z-gpu41-7d8bcd2e5e174828acdb0ca14c208d80",
    "D2-m512": "20261227T213154Z-gpu41-5943ca42cc6e445fa6a4bf53ca8383bc",
    "W1-m512": "20261227T213155Z-gpu41-c69bab2354cd4f288f73cbc7e7a96c47",
}
TRAIN = dict(warm="4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632",
             tune="05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d")
BAD = "invalid"


def paired(rows):
    # data_build.sample shuffles only inside each draw of four. A prompt may recur across draws.
    check(len(rows) % 4 == 0 and len({r["group_id"] for r in rows}) == len(rows), "pair IDs")
    for i in range(0, len(rows), 4):
        block = rows[i:i+4]
        check(Counter(r["visibility"] for r in block) == dict(visible=2, normal=1, invisible=1), "block")
        used = set()
        for pos in block:
            if pos["visibility"] != "visible":
                continue
            prompt = pos["questions"]["binding"]["prompt"]
            neg = [r for r in block if r["visibility"] != "visible" and r["questions"]["binding"]["prompt"] == prompt]
            check(len(neg) == 1 and neg[0]["group_id"] not in used, "ambiguous binding pair")
            used.add(neg[0]["group_id"])
            yield pos, neg[0]


def prior(rows):
    positive = [r["questions"] for r in rows if r["visibility"] == "visible"]
    return dict(type=Counter(q["type"]["semantic_answer"] for q in positive),
                loc=Counter(q["loc"]["semantic_answer"] for q in positive),
                slot=Counter(q["binding"]["answer"] for q in positive))


def responses(row, records):
    raw, scores = {}, {}
    for f in FIELDS:
        q = row["questions"][f]
        p = records[q["question_id"]]
        raw[f] = q["option_ids"].get(p["pred"], BAD)
        if f != "vis":
            scores[f] = {k: v for k, v in zip(p["option_order"], p["logits"], strict=True) if k != NONE}
    return raw, scores


def choice(scores, allowed):
    # max preserves the single-question letter order, including exact logit ties.
    valid = [k for k in scores if k in allowed]
    k = max(valid, key=scores.get)
    return k, sum(scores[s] == scores[k] for s in valid) > 1


def rank(scores, k):
    return 1 + sum(v > scores[k] for v in scores.values()) + (sum(v == scores[k] for v in scores.values())-1)/2


def state(t, l, truth):
    if BAD in (t, l):
        return BAD
    if t == l == NONE:
        return "none"
    if NONE in (t, l):
        return "type_only" if l == NONE else "loc_only"
    return {(True, True): "correct", (True, False): "loc_wrong",
            (False, True): "type_wrong", (False, False): "both_wrong"}[t == truth[0], l == truth[1]]


def observation(pos, neg, records, freq):
    raw, scores = responses(pos, records)
    other, control = responses(neg, records)
    q = pos["questions"]["binding"]
    truth = q["semantic_answer"]
    t, l = truth.split("@")
    b = raw["binding"]
    nb = other["binding"]
    rt, rl = raw["type"], raw["loc"]
    yes = raw["vis"] == "Yes"
    alarm = b not in (NONE, BAD)
    attr = all(k not in (NONE, BAD) for k in (rt, rl))
    menu = scores["binding"]
    ts, ls = map(set, zip(*(k.split("@") for k in menu)))
    check(len(ts) == len(ls) == 2 and set(menu) == set(control["binding"]) and truth in menu, "2x2")
    ut, ul = (max(scores[f], key=scores[f].get) for f in ("type", "loc"))
    mt, tt = choice(scores["type"], ts)
    ml, tl = choice(scores["loc"], ls)
    mf = mt+"@"+ml
    forced, tb = choice(menu, menu)
    ft, fl = forced.split("@")
    placebo = max(control["binding"], key=control["binding"].get)
    pt, pl = max(ts, key=freq["type"].get), max(ls, key=freq["loc"].get)
    check(len({freq["type"][k] for k in ts}) == len({freq["loc"][k] for k in ls}) == 2, "prior tie")
    letters = [k for k in q["letters"] if q["option_ids"][k] != NONE]
    slot = max(letters, key=lambda k: freq["slot"][k])
    astate = state(rt, rl, (t,l))
    bstate = state(*b.split("@"), (t,l)) if alarm else ("none" if b == NONE else BAD)
    info = dict(group_id=pos["group_id"], negative_id=neg["group_id"], negative=neg["visibility"],
                same_product=pos["category"] == neg["category"], same_camera=pos["camera"] == neg["camera"],
                same_reference=pos["support_view_ids"][0] == neg["support_view_ids"][0],
                question_id=q["question_id"], truth=truth, vis=raw["vis"], type=rt, loc=rl, binding=b,
                attr_state=astate, binding_state=bstate, in_menu=attr and rt+"@"+rl in menu,
                neg_binding=nb, neg_forced=placebo, prior=pt+"@"+pl, unrestricted=ut+"@"+ul,
                restricted=mf, forced=forced, rare=t != pt, tiny="tiny" in slices(pos))
    metrics = dict(vis_yes=yes, binding_alarm=alarm, attr_alarm=attr, type_raw=rt==t, loc_raw=rl==l,
                   attr_raw=astate=="correct", singles=yes and astate=="correct", direct=b==truth,
                   all_fields=yes and astate=="correct" and b==truth,
                   type_full=ut==t, loc_full=ul==l, full=ut==t and ul==l,
                   type_menu=mt==t, loc_menu=ml==l, menu=mf==truth, vis_menu=yes and mf==truth,
                   binding_gate_menu=alarm and mf==truth, forced=forced==truth,
                   forced_type=ft==t, forced_loc=fl==l, agree=forced==mf,
                   type_agree=ft==mt, loc_agree=fl==ml, tie_menu=tt or tl, tie_forced=tb,
                   forced_prior_type=ft==pt, menu_prior_type=mt==pt,
                   prior_type=pt==t, prior_loc=pl==l, prior=pt==t and pl==l,
                   type_prior_loc_menu=pt==t and ml==l, type_menu_loc_prior=mt==t and pl==l,
                   slot=slot==q["answer"], negative_forced=placebo==truth,
                   negative_forced_same=placebo==forced, negative_direct=nb==NONE,
                   negative_alarm=nb not in (BAD, NONE), both_correct=b==truth and nb==NONE,
                   same_answer=b==nb and b!=BAD, nonanswer=BAD in (b,nb),
                   concrete_mismatch=alarm and attr and b!=rt+"@"+rl,
                   concrete_outside=attr and not info["in_menu"],
                   type_truth_rank=rank(scores["type"],t), loc_truth_rank=rank(scores["loc"],l),
                   type_forced_rank=rank(scores["type"],ft), loc_forced_rank=rank(scores["loc"],fl),
                   type_menu_rank=rank(scores["type"],mt), loc_menu_rank=rank(scores["loc"],ml))
    tags = ["visible", "rare" if info["rare"] else "frequent", "neg_"+neg["visibility"],
            "same_product" if info["same_product"] else "cross_product"]
    for key, flag in dict(tiny=info["tiny"], vis_yes=yes, vis_no=raw["vis"]=="No", binding_alarm=alarm,
                          attr_alarm=attr, all_concrete=attr and alarm, in_menu_concrete=info["in_menu"] and alarm,
                          no_tie=not (tt or tl or tb)).items():
        if flag:
            tags.append(key)
    return info, metrics, tags


PAIRS = [("direct", "singles"), ("direct", "attr_raw"), ("direct", "vis_menu"),
         ("direct", "binding_gate_menu"), ("forced", "menu"), ("forced", "full"),
         ("forced", "prior"), ("forced", "negative_forced"), ("forced", "type_prior_loc_menu"),
         ("forced_type", "type_menu"), ("forced_loc", "loc_menu"), ("menu", "full"), ("menu", "prior")]


def tabulate(obs, arm, panel, draws, seed, tables):
    common = dict(panel=panel, arm=arm)
    states = Counter()
    groups = defaultdict(list)
    for info, metrics, tags in obs:
        tables["items"].append(dict(**common, **info, **{k: v for k, v in metrics.items() if k.endswith("_rank")}))
        for tag in tags:
            states[tag, info["attr_state"], info["binding_state"]] += 1
            groups[tag].append((info["group_id"], metrics))
    for (tag, attr, bind), n in states.items():
        tables["states"].append(dict(**common, subset=tag, attr=attr, binding=bind, n=n))
    for tag, rows in groups.items():
        ids, values = zip(*rows)
        meta = dict(**common, subset=tag, n=len(ids))
        keys = list(values[0])
        data = np.array([[r[k] for k in keys] for r in values], dtype=float)
        reps = bootstrap(data, ids, draws, seed)
        for j, k in enumerate(keys):
            ci = interval(None if reps is None else reps[:,j])
            tables["arm"].append(dict(**meta, metric=k, value=data[:,j].mean(),
                                      count=None if k.endswith("_rank") else int(data[:,j].sum()), **ci))
        for left, right in PAIRS:
            a, b = keys.index(left), keys.index(right)
            diff = data[:,a]-data[:,b]
            ci = interval(None if reps is None else reps[:,a]-reps[:,b])
            tables["paired"].append(dict(**meta, left=left, right=right, delta=diff.mean(),
                                         rescued=int((diff>0).sum()), lost=int((diff<0).sum()), **ci))


def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(args.out.parent.resolve() == (root/"scores").resolve() and args.out.name.startswith("binding-")
          and args.bootstrap >= 0, "output or bootstrap")
    args.out.mkdir(exist_ok=True)
    files, locks, arms = [], defaultdict(dict), defaultdict(dict)
    panels = load_panels(root/"manifests", ["dev1","dev2"], 1, files)
    train = []
    for name, sha in TRAIN.items():
        rows, _, _ = load_manifest(root/"manifests"/(name+".jsonl"), FIELDS, files, 1)
        check(files[-1]["sha256"] == sha, name)
        train.extend(rows)
    ids = [r["group_id"] for r in train+panels["dev1"]+panels["dev2"]]
    check(len(ids)==len(set(ids)), "split overlap")
    freq = prior(train)
    tok_hash = digest(TOKENIZER)
    check(tok_hash == read(root/"provenance/model.json")["files"][str(TOKENIZER)][0], "tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    runs = []
    for label, run_id in RUNS.items():
        d = root/"runs"/run_id
        c = read(d/"config.json")
        check(c["label"] == label and (d/"evidence.json").exists() and c.get("micro_eval", 4)==4,
              "unregistered or non-B4 run")
        if c.get("project"):
            check(digest(Path(c["project"])) == c["project_hash"], "changed projection")
        run = collect(d, panels, 1, tok, locks, arms, files)
        check(run["batches"] == [4] and locks["shared"]["budget"] == [16,64], "budget or batch")
        runs.append(dict(**run, label=label, projection=c.get("project_hash"), adapter=c["adapter"], routes=c["routes"]))
    tables = defaultdict(list)
    coverage = defaultdict(list)
    for panel, rows in panels.items():
        matches = list(paired(rows))
        expected = {q["question_id"] for r in rows for q in r["questions"].values()}
        for arm, records in arms.items():
            if expected.isdisjoint(records):
                continue
            check(expected <= records.keys(), "partial panel")
            coverage[panel].append(arm)
            obs = [observation(p,n,records,freq) for p,n in matches]
            tabulate(obs, arm, panel, args.bootstrap, args.seed, tables)
    outputs = {}
    for name, table in tables.items():
        path = args.out/(name+".csv")
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        outputs[path.name] = digest(path)
    source = {name: digest(Path(__file__).with_name(name+".py")) for name in
              ("binding_audit", "field_order", "control_score", "score", "score_io", "score_compare")}
    summary = dict(command=[sys.executable,"-B","-m","lt.binding_audit",*sys.argv[1:]], python=sys.version,
                   numpy=np.__version__, bootstrap=args.bootstrap, seed=args.seed, source=source,
                   runs=runs, files=files, outputs=outputs, prior=freq, coverage=coverage,
                   tokenizer=tok_hash, micro_eval=4, shot=1, lengths=locks["shared"]["budget"])
    with (args.out/"summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(coverage=coverage, outputs=outputs)))


if __name__ == "__main__":
    main()
