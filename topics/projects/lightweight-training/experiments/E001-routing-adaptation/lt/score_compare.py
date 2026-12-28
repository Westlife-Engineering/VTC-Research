"""Explicit paired contrasts and differences of contrasts on one E001 panel."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from .score import bootstrap, budgets, interval, observations, slices, specific
from .score_io import FIELDS, NONE, check, identifier, load_manifest, load_predictions


def comparisons(keys, pairs, interactions):
    cells = {f"{a}/{r}": i for i, (a, r) in enumerate(keys)}
    check(len(cells) == len(keys), "ambiguous adapter/route names")
    selected, diffs = {}, {}
    for name, left, right in pairs:
        check(identifier(name) and name not in selected, f"duplicate or empty pair name {name}")
        check(left != right and left in cells and right in cells, f"invalid pair {name}: {left}, {right}")
        selected[name] = cells[left], cells[right]
    for name, old, new in interactions:
        check(identifier(name) and name not in diffs, f"duplicate or empty interaction name {name}")
        check(old != new and old in selected and new in selected, f"invalid interaction {name}: {old}, {new}")
        diffs[name] = old, new
    return selected, diffs


def alarm_agreement(items, arms, visible):
    """Do all three valid greedy answers assert the same visibility state?"""
    margins, decisions, ce = [], [], []
    for f in ('vis', 'loc', 'type'):
        q=items[f]
        records=[predictions[q['question_id']] for predictions in arms.values()]
        null='No' if f=='vis' else NONE
        opts=[q['option_ids'][l] for l in q['letters']]
        idx=opts.index(null)
        x=np.asarray([p['logits'] for p in records],dtype=np.float64)
        keep=np.arange(len(opts))!=idx
        margins.append(x[:,keep].max(1)-x[:,idx])
        decisions.append([int(q['option_ids'][p['pred']]!=null) if p['pred'] in q['option_ids']
                          else -1 for p in records])
        if f!='vis' and visible:
            check(keep[q['target']], 'visible item with no concrete answer')
            ce.append(np.logaddexp.reduce(x[:,keep],axis=1)-x[:,q['target']])
    s=np.asarray(margins)
    logp=np.stack((-np.logaddexp(0,s),-np.logaddexp(0,-s)),axis=-1)
    middle=np.logaddexp.reduce(logp,axis=0)-np.log(3.)
    js=(np.exp(logp)*(logp-middle)).sum(-1).mean(0)
    pos=(np.asarray(decisions)==1).all(0)
    neg=(np.asarray(decisions)==0).all(0)
    out=dict(unanimous=pos|neg,correct_gate=pos if visible else neg,
             wrong_gate=neg if visible else pos,js=js)
    if visible:
        out['conditional_ce']=np.mean(ce,axis=0)
    return out


def tie_sensitivity(q, logits):
    """Concrete answers only. Re-score tied maxima without using their letter order."""
    choices = [i for i,x in enumerate(q["letters"]) if q["option_ids"][x] != NONE]
    target = q["target"]
    check(target in choices and len(choices)>=2, "insufficient concrete candidates")
    scores = np.asarray(logits,dtype=float)
    other = scores[:,[i for i in choices if i!=target]].max(1)
    truth = scores[:,target]
    best = scores[:,choices].max(1)
    ties = (scores[:,choices]==best[:,None]).sum(1)
    return dict(strict_top1=truth>other, fractional_top1=(truth==best)/ties,
                truth_margin=truth-other, tied_top1=ties>1)


def extra_observations(rows, qs, arms, values):
    """On visible views, force concrete answers, then cross them with the actual vis response."""
    margins = []
    for row in rows:
        gid = row["group_id"]
        items = {f: q for f, q in row["questions"].items() if q["question_id"] in qs}
        alarms = []
        if "vis" in items:
            q = items["vis"]
            scores = []
            for arm in arms.values():
                p = arm[q["question_id"]]
                logits = {q["option_ids"][letter]: v for letter, v in zip(q["letters"], p["logits"])}
                scores.append(logits["Yes"] - logits["No"])
                alarms.append(q["option_ids"].get(p["pred"], "Invalid"))
            margins.append((gid, row["visibility"], scores))
            for subset in slices(row):
                values["margin", subset, "vis", "mean_margin"].append((gid, scores))
        if {"vis","type","loc"} <= items.keys():
            stats=alarm_agreement(items, arms, row["visibility"]=="visible")
            for subset in slices(row):
                for key,obs in stats.items():
                    if key=='conditional_ce' and subset=='all':
                        continue
                    values["agreement",subset,"singles",key].append((gid,obs))
        if row["visibility"] != "visible":
            continue
        forced = {}
        tie = {}
        for field in ("type", "loc"):
            if field in items:
                q = items[field]
                tie[field] = tie_sensitivity(q, [a[q["question_id"]]["logits"] for a in arms.values()])
                forced[field] = [specific(q, a[q["question_id"]]["logits"])["specific_top1"]
                                 for a in arms.values()]
        if len(forced) == 2:
            # Independent uniform tie breaking across the two separate requests.
            tie["type_loc"]={m:tie["type"][m]*tie["loc"][m] for m in ("strict_top1","fractional_top1")}
            tie["type_loc"]["truth_margin"]=np.minimum(tie["type"]["truth_margin"],tie["loc"]["truth_margin"])
            tie["type_loc"]["tied_top1"]=tie["type"]["tied_top1"] | tie["loc"]["tied_top1"]
            forced["type_loc"] = [t and l for t, l in zip(forced["type"], forced["loc"])]
        for subset in list(slices(row))[1:]:
            for field, hits in forced.items():
                for metric, score in tie[field].items():
                    values["tie_sensitivity", subset, field, metric].append((gid, score))
                if field == "type_loc":
                    values["constrained", subset, field, "specific_top1"].append((gid, hits))
                if alarms:
                    for success, state in ((True, "recognized"), (False, "missed")):
                        for ans in ("Yes", "No", "Invalid"):
                            mask = [hit == success and a == ans for hit, a in zip(hits, alarms)]
                            values["decomposition", subset, field, f"{state}_{ans.lower()}"].append((gid, mask))
    return margins


def auc_replicates(scores, positive, groups, draws, seed):
    """Weighted Mann-Whitney probability. Count positive-negative ties with weight 1/2."""
    scores, positive = np.asarray(scores), np.asarray(positive, dtype=bool)
    check(np.isfinite(scores).all() and positive.any() and (~positive).any(), "invalid AUROC panel")
    labels, which = np.unique(groups, return_inverse=True)
    n = len(labels)
    sorted_bins = []
    for column in scores.T:
        order = np.argsort(column)
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(column[order]))]
        sorted_bins.append((order, starts))

    def estimate(weights):
        pos_n = weights[:, positive].sum(1)
        neg_n = weights[:, ~positive].sum(1)
        denom = pos_n * neg_n
        eligible = denom > 0
        areas = []
        for order, starts in sorted_bins:
            w = weights[:, order]
            pos = np.add.reduceat(w * positive[order], starts, axis=1)
            neg = np.add.reduceat(w * (~positive[order]), starts, axis=1)
            wins = (pos * (np.cumsum(neg, axis=1) - .5 * neg)).sum(1)
            areas.append(wins[eligible] / denom[eligible])
        return np.stack(areas, axis=1)

    means = estimate(np.ones((1, len(groups))))[0]
    reps = []
    if draws and n >= 2:
        rng = np.random.default_rng(seed)
        for start in range(0, draws, 128):
            weights = rng.multinomial(n, np.full(n, 1 / n), min(draws - start, 128))
            reps.append(estimate(weights[:, which]))
    return means, np.concatenate(reps) if reps and any(map(len, reps)) else None


def summaries(values, margins, draws, seed):
    for (mode, subset, field, metric), obs in values.items():
        groups, data = zip(*obs)
        data = np.asarray(data, dtype=float)
        reps = bootstrap(data, groups, draws, seed)
        meta = dict(mode=mode, subset=subset, field=field, metric=metric,
                    n=len(obs), groups=len(set(groups)), n_pos=None, n_neg=None)
        yield meta, data, data.mean(0), reps
    for negative in ("normal", "invisible", "both"):
        subset = [item for item in margins if negative == "both" or item[1] in ("visible", negative)]
        n_pos = sum(state == "visible" for _, state, _ in subset)
        if not 0 < n_pos < len(subset):
            continue
        groups, states, scores = zip(*subset)
        means, reps = auc_replicates(scores, np.array(states) == "visible", groups, draws, seed)
        meta = dict(mode="margin", subset="visible_vs_" + negative, field="vis", metric="auroc",
                    n=len(subset), groups=len(set(groups)), n_pos=n_pos, n_neg=len(subset)-n_pos)
        yield meta, None, means, reps


def compare(rows, qs, arms, pairs, interactions, draws, seed):
    keys = list(arms)
    selected, diffs = comparisons(keys, pairs, interactions)
    meta = []
    lengths = []
    for (a, r), arm in arms.items():
        conflicts = 0
        for qid, p in arm.items():
            q = qs[qid][2]
            if "option_order" in p:
                check(p["option_order"] == [q["option_ids"][l] for l in q["letters"]],
                      f"option order mismatch {a}/{r} {qid}")
            if p["pred"] in q["letters"]:
                conflicts += int(p["logits"][q["letters"].index(p["pred"])] < max(p["logits"]))
        lengths.append(tuple((arm[q]["kq"], *arm[q]["kr"], arm[q].get("kextra", 0)) for q in qs))
        meta.append(dict(adapter=a, route=r, greedy_conflicts=conflicts, ordered=list(arm) == list(qs),
                         **budgets(arm, qs)))
    header = {name: dict(pair=name, base_adapter=keys[i][0], base_route=keys[i][1],
                         adapter=keys[j][0], route=keys[j][1], same_budget=lengths[i] == lengths[j])
              for name, (i, j) in selected.items()}
    joint = {}
    for name, (old, new) in diffs.items():
        i, j = selected[old]
        k, l = selected[new]
        joint[name] = dict(contrast=name, old_pair=old, new_pair=new,
                           same_budget=lengths[i] == lengths[j] == lengths[k] == lengths[l],
                           same_side_budget=lengths[i] == lengths[k] and lengths[j] == lengths[l])
    result = dict(arm=[], paired=[], interaction=[], transitions=[])
    values, states = observations(rows, qs, arms)
    margins = extra_observations(rows, qs, arms, values)
    for info, data, means, reps in summaries(values, margins, draws, seed):
        info["valid_draws"] = len(reps) if reps is not None else 0
        for i, (a, r) in enumerate(keys):
            ci = interval(None if reps is None else reps[:, i])
            result["arm"].append(dict(**info, adapter=a, route=r, value=means[i], **ci))
        for name, (i, j) in selected.items():
            up = down = None
            if data is not None:
                up = int((data[:, j] > data[:, i]).sum())
                down = int((data[:, j] < data[:, i]).sum())
            rescue = info["metric"] in ("accuracy", "specific_top1", "recognized_yes")
            ci = interval(None if reps is None else reps[:, j] - reps[:, i])
            result["paired"].append(dict(**info, **header[name], base=means[i], value=means[j],
                                         delta=means[j]-means[i], up=up, down=down,
                                         rescued=up if rescue else None, lost=down if rescue else None, **ci))
        for name, (old, new) in diffs.items():
            i, j = selected[old]
            k, l = selected[new]
            before, after = means[j]-means[i], means[l]-means[k]
            ci = interval(None if reps is None else (reps[:, l]-reps[:, k]) - (reps[:, j]-reps[:, i]))
            result["interaction"].append(dict(**info, **joint[name], base_gap=before, gap=after,
                                               interaction=after-before, flipped=before*after < 0, **ci))
    for (mode, subset, field), labels in states.items():
        for name, (i, j) in selected.items():
            changes = Counter((state[i], state[j]) for state in labels)
            for (before, after), n in sorted(changes.items()):
                result["transitions"].append(dict(mode=mode, subset=subset, field=field, **header[name],
                                                  before=before, after=after, count=n, n=len(labels)))
    return result, dict(arms=meta, pairs=list(header.values()), interactions=list(joint.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pred", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fields", nargs="+", choices=FIELDS, default=FIELDS)
    parser.add_argument("--shot", type=int, choices=(1, 2), default=1)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--pair", action="append", nargs=3, default=[], metavar=("NAME", "BASE", "ARM"))
    parser.add_argument("--interaction", action="append", nargs=3, default=[], metavar=("NAME", "OLD", "NEW"))
    args = parser.parse_args(argv)
    check(args.bootstrap >= 0 and args.seed >= 0, "invalid bootstrap settings")
    check(len(set(args.fields)) == len(args.fields), "duplicate fields")
    files = []
    rows, qs, panel = load_manifest(args.manifest, args.fields, files, args.shot)
    arms = load_predictions(args.pred, qs, files)
    result, meta = compare(rows, qs, arms, args.pair, args.interaction, args.bootstrap, args.seed)
    hashes = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in result.items():
        if table:
            path = args.out / (name + ".csv")
            with path.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)
            hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    scorer = {f: sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
              for f in ("score.py", "score_io.py", "score_compare.py")}
    summary = dict(panel=panel, files=files, **meta, scorer=scorer, outputs=hashes, seed=args.seed,
                   bootstrap=args.bootstrap, python=sys.version, numpy=np.__version__,
                   command=[sys.executable, "-m", "lt.score_compare", *(sys.argv[1:] if argv is None else argv)])
    with (args.out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(arms=len(arms), pairs=len(args.pair), interactions=len(args.interaction),
                          out=str(args.out), greedy_conflicts=sum(a["greedy_conflicts"] for a in meta["arms"]))))


if __name__ == "__main__":
    main()
