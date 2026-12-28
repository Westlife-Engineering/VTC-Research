"""Score paired E001 development arms against one immutable Real-IAD panel."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from .score_io import FIELDS, NONE, check, load_manifest, load_predictions

JOINT = {"type_loc": ("type", "loc"), "singles": FIELDS[:3], "all_fields": FIELDS}


def classify(q, answer):
    semantic = q["option_ids"].get(answer)
    if semantic is None:
        return "invalid"
    if semantic in ("No", NONE):
        return "negative"
    return "specific_correct" if answer == q["answer"] else "specific_wrong"


def specific(q, logits):
    """Drop the no-defect choice on all eligible positives. Midrank handles tied logits."""
    choices = [i for i, letter in enumerate(q["letters"]) if q["option_ids"][letter] != NONE]
    score = logits[q["target"]]
    rank = 1 + sum(logits[i] > score for i in choices)
    rank += 0.5 * (sum(logits[i] == score for i in choices) - 1)
    return dict(specific_top1=max(choices, key=logits.__getitem__) == q["target"],
                specific_rank=rank)


def slices(row):
    yield "all"
    yield row["visibility"]
    if row["visibility"] == "visible" and row["mask_pixels"] * 400 < 1024**2:
        yield "tiny"


def observations(rows, questions, arms):
    """Each observation corresponds to one view, and uses the same denominator in all arms."""
    values = defaultdict(list)
    states = defaultdict(list)
    for row in rows:
        gid = row["group_id"]
        for mode in ("first", "constrained"):
            correct = {}
            for field, q in row["questions"].items():
                qid = q["question_id"]
                if qid not in questions:
                    continue
                results, labels = [], []
                for arm in arms.values():
                    p = arm[qid]
                    logits = p["logits"]
                    pred = (p["pred"] if mode == "first" else
                            q["letters"][max(range(len(logits)), key=logits.__getitem__)])
                    state = classify(q, pred)
                    labels.append(state)
                    result = dict(accuracy=pred == q["answer"], alarm=state.startswith("specific"),
                                  invalid=state == "invalid")
                    if mode == "constrained" and row["visibility"] == "visible" and field != "vis":
                        result.update(specific(q, logits))
                    results.append(result)
                correct[field] = [r["accuracy"] for r in results]
                for subset in slices(row):
                    if subset != "all":
                        states[mode, subset, field].append(labels)
                    for metric in results[0]:
                        if metric.startswith("specific") and subset == "all":
                            continue
                        values[mode, subset, field, metric].append((gid, [r[metric] for r in results]))
            for name, fields in JOINT.items():
                if all(f in correct for f in fields):
                    hits = [all(item) for item in zip(*(correct[f] for f in fields))]
                    for subset in slices(row):
                        values[mode, subset, name, "accuracy"].append((gid, hits))
    return values, states


def contrasts(keys, adapter, route):
    """Compare each arm to the corresponding baseline along either axis if it exists."""
    check(adapter in {a for a, _ in keys}, f"missing base adapter {adapter}")
    check(route in {r for _, r in keys}, f"missing base route {route}")
    index = {key: i for i, key in enumerate(keys)}
    base = adapter, route
    check(base in index, f"missing base cell {base}")
    pairs, interactions, missing = [], [], []
    for i, (a, r) in enumerate(keys):
        for axis, other in (("adapter", (adapter, r)), ("route", (a, route))):
            if other not in index:
                missing.append(dict(arm=(a, r), missing=other))
            elif index[other] != i:
                pairs.append((axis, index[other], i))
        if a != adapter and r != route and (adapter, r) in index and (a, route) in index:
            interactions.append((index[base], index[adapter, r], index[a, route], i))
    return pairs, interactions, missing


def bootstrap(data, groups, draws, seed):
    """Resample the eligible clusters with replacement, retaining all their observations."""
    labels, which, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    n = len(labels)
    if n < 2 or draws == 0:
        return None
    totals = np.zeros((n, data.shape[1]))
    np.add.at(totals, which, data)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, draws, 128):
        counts = rng.multinomial(n, np.full(n, 1 / n), min(draws - start, 128))
        means.append((counts @ totals) / (counts @ sizes)[:, None])
    return np.concatenate(means)


def interval(replicates):
    if replicates is None:
        return dict(lo=None, hi=None)
    lo, hi = np.percentile(replicates, [2.5, 97.5])
    return dict(lo=lo, hi=hi)


def budgets(arm, questions):
    counts = [(arm[q]["kq"], *arm[q]["kr"], arm[q].get("kextra", 0)) for q in questions]
    rows = np.asarray(counts)
    return dict(kq_min=int(rows[:, 0].min()), kq_mean=float(rows[:, 0].mean()),
                kq_max=int(rows[:, 0].max()), kr_mean=float(rows[:, 1:-1].sum(1).mean()),
                kextra_mean=float(rows[:, -1].mean()), total_mean=float(rows.sum(1).mean()),
                histogram=[dict(kq=kq, kr=kr, kextra=extra, n=n)
                           for (kq, *kr, extra), n in sorted(Counter(counts).items())])


def tables(rows, questions, arms, adapter, route, draws, seed):
    keys = list(arms)
    pairs, interactions, missing = contrasts(keys, adapter, route)
    budget = {key: budgets(arm, questions) for key, arm in arms.items()}
    actual = [np.asarray([(arm[q]["kq"], *arm[q]["kr"], arm[q].get("kextra", 0))
                          for q in questions]) for arm in arms.values()]
    same = {(i, j): np.array_equal(actual[i], actual[j]) for _, i, j in pairs}
    values, states = observations(rows, questions, arms)
    result = dict(arm=[], paired=[], interaction=[], transitions=[])
    for (mode, subset, field, metric), obs in values.items():
        groups, data = zip(*obs)
        data = np.asarray(data, dtype=float)
        means = data.mean(0)
        reps = bootstrap(data, groups, draws, seed)
        meta = dict(mode=mode, subset=subset, field=field, metric=metric,
                    n=len(data), groups=len(set(groups)))
        for i, (a, r) in enumerate(keys):
            lengths = {k: v for k, v in budget[a, r].items() if k != "histogram"}
            ci = interval(None if reps is None else reps[:, i])
            result["arm"].append(dict(**meta, adapter=a, route=r, value=means[i],
                                      **ci, **lengths))
        for axis, i, j in pairs:
            delta = data[:, j] - data[:, i]
            up, down = int((delta > 0).sum()), int((delta < 0).sum())
            rescue = metric in ("accuracy", "specific_top1")
            ci = interval(None if reps is None else reps[:, j] - reps[:, i])
            result["paired"].append(dict(**meta, axis=axis, base_adapter=keys[i][0],
                                         base_route=keys[i][1], adapter=keys[j][0], route=keys[j][1],
                                         same_budget=same[i, j], base=means[i], value=means[j],
                                         delta=delta.mean(), up=up, down=down,
                                         rescued=up if rescue else None, lost=down if rescue else None, **ci))
        for i, j, k, l in interactions:
            base_gap = (data[:, j] - data[:, i]).mean()
            gap = (data[:, l] - data[:, k]).mean()
            ci = interval(None if reps is None else (reps[:, l] - reps[:, k]) - (reps[:, j] - reps[:, i]))
            result["interaction"].append(dict(**meta, base_adapter=adapter, base_route=route,
                                              adapter=keys[l][0], route=keys[l][1],
                                              same_route_budget=same[i, k] and same[j, l],
                                              same_budget=same[i, j] and same[k, l] and same[i, k],
                                              base_gap=base_gap, gap=gap, interaction=gap - base_gap,
                                              flipped=base_gap * gap < 0, **ci))
    for (mode, subset, field), states_for_field in states.items():
        for axis, i, j in pairs:
            changes = Counter((state[i], state[j]) for state in states_for_field)
            for (before, after), count in sorted(changes.items()):
                result["transitions"].append(dict(mode=mode, subset=subset, field=field,
                                                  axis=axis, base_adapter=keys[i][0], base_route=keys[i][1],
                                                  adapter=keys[j][0], route=keys[j][1], before=before,
                                                  after=after, count=count, n=len(states_for_field)))
    # A valid full-vocabulary greedy winner should never score below another option.
    def conflicts(arm):
        count = 0
        for qid, pred in arm.items():
            letters = questions[qid][2]["letters"]
            text, logits = pred["pred"], pred["logits"]
            if text in letters and logits[letters.index(text)] < max(logits):
                count += 1
        return count

    meta = dict(missing_comparators=missing, arms=[
        dict(adapter=a, route=r, ordered=list(arm) == list(questions),
             greedy_conflicts=conflicts(arm), **budget[a, r])
        for (a, r), arm in arms.items()])
    return result, meta


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--pred", nargs="+", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--fields", nargs="+", choices=FIELDS, default=FIELDS)
    cli.add_argument("--shot", type=int, choices=(1, 2), default=1)
    cli.add_argument("--base-route")
    cli.add_argument("--base-adapter")
    cli.add_argument("--bootstrap", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=20261228)
    args = cli.parse_args(argv)
    check(args.bootstrap >= 0 and args.seed >= 0, "invalid bootstrap settings")
    check(len(set(args.fields)) == len(args.fields), "duplicate fields")
    files = []
    rows, qs, panel = load_manifest(args.manifest, args.fields, files, args.shot)
    arms = load_predictions(args.pred, qs, files)
    a, r = next(iter(arms))
    adapter, route = args.base_adapter or a, args.base_route or r
    result, meta = tables(rows, qs, arms, adapter, route, args.bootstrap, args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, table in result.items():
        target = out / (name + ".csv")
        if not table:
            continue
        with target.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        hashes[target.name] = sha256(target.read_bytes()).hexdigest()
    scorer = {f: sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
              for f in ("score.py", "score_io.py")}
    info = dict(panel=panel, **meta, files=files, base_adapter=adapter, base_route=route,
                bootstrap=args.bootstrap, seed=args.seed, python=sys.version, numpy=np.__version__,
                scorer=scorer, outputs=hashes, command=[sys.executable, "-m", "lt.score",
                                                       *(sys.argv[1:] if argv is None else argv)])
    with (out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(info, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(panel=panel, arms=len(arms), out=str(out),
                          missing_comparators=meta["missing_comparators"])))


if __name__ == "__main__":
    main()
