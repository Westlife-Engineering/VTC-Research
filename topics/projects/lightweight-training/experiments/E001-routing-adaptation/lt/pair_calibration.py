"""Independent, fixed normal calibration for the P1/P2 two-view visibility audit."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import control_score as cs
from .data import load_rows
from .locks import REAL, REVISION
from .multiview import flat_views, grouped_pairs
from .pair_score import collect
from .score import bootstrap, interval
from .score_io import check

PAIR_SHA = "8ec4e2380bd348fce11e36f89cd14ad683faf211541e9e5f8008444ea340289d"
CAL = ("cal", "cal_rev")
TARGETS = ("zero", "5%", "10%")


def check_config(c, root):
    names = tuple(c["panels"])
    check(names in (CAL, ("pair_dev",), ("dev1", "dev2", "pair_dev"))
          and list(c["manifests"]) == [str(root / (n + ".jsonl")) for n in names], "panel lock")
    check(c["routes"] == ["wide"] and c["slots"] == [0] and c["k"] == 64 and c["ref_k"] == [16]
          and c["side"] == 448 and c.get("micro_eval", 1) >= 1 and c["seed"] == 42
          and c["model_revision"] == REVISION and c["dataset_revision"] == REAL
          and (c["start"], c["stop"], c["stride"]) == (0, None, 1), "incompatible protocol")
    if names == CAL:
        check(c["fields"] == ["vis"] and "pair_mode" not in c, "calibration protocol")
    else:
        check(c.get("pair_orders") == "both" and not c.get("pair_reverse")
              and (len(names) > 1 or (c.get("pair_mode") == "eval" and c["fields"] == ["vis"])),
              "pair protocol")
    return c["adapter"] + "/wide"


def inputs(root, dirs):
    configs = [cs.read(d / "config.json") for d in dirs]
    arms = sorted({check_config(c, root) for c in configs})
    names = {name for c in configs for name in c["panels"]}
    check(set(CAL + ("pair_dev",)) <= names, "missing calibration or pair predictions")
    path = root / "pair_dev.jsonl"
    check(cs.digest(path) == PAIR_SHA, "pair_dev drift")
    pairs = grouped_pairs(load_rows(path))
    files = [dict(path=str(path), sha256=PAIR_SHA)]
    panels = cs.load_panels(root, names - {"pair_dev"}, 1, files)
    views = [dict(v, **{k: v[k][:1] for k in ("support_view_ids", "support_group_ids", "supports")})
             for rev in (False, True) for v in flat_views(pairs, reverse=rev)]
    panels["pair_dev"] = views
    for k in ("group_id", "view_id", "rgb_sha256", "image_sha256"):
        check({v[k] for v in views}.isdisjoint(v[k] for v in panels["cal"]), "calibration overlap")
    refs, prompts = {}, {}
    for rows in panels.values():
        for r in rows:
            cs.stable(refs, (r["category"], r["camera"]), r["support_view_ids"], "support bank")
            q = r["questions"]["vis"]
            cs.stable(prompts, tuple(q["option_ids"].values()), q["prompt"], "prompt")
    locks, pred = defaultdict(dict), defaultdict(lambda: defaultdict(dict))
    # Scope the additional frozen digest to this CLI's use of the existing run validator.
    check(cs.LOCK.get("pair_dev", PAIR_SHA) == PAIR_SHA, "conflicting pair lock")
    with patch.dict(cs.LOCK, pair_dev=PAIR_SHA):
        runs = [cs.run_predictions(d, panels, 1, arms, locks, pred, files) for d in dirs]
    for record, config in zip(runs, configs, strict=True):
        record.update(adapter=config["adapter"], route="wide")
    for arm in arms:
        check(all(len(pred[arm][n]) == len(panels[n]) for n in (*CAL, "pair_dev")), arm + " incomplete")
        protocol = locks["model"][arm]
        for k in ("template_sha256", "env_hash", "precision", "attention", "control"):
            cs.stable(locks["common"], k, protocol[k], "shared protocol")
    return pairs, panels, pred, files, runs


def analyze(pairs, panels, predictions):
    orders, questions = [[], []], {}
    views = panels["pair_dev"]
    n = 2 * len(pairs)
    for i, v in enumerate(views):
        q = v["questions"]["vis"]
        qid = q["question_id"]
        check(qid not in questions, "duplicate order ID")
        orders[i // n].append(qid)
        questions[qid] = v, "vis", q
    pair_pred = predictions["pair_dev"]
    raw, meta = collect(pairs, questions, orders, pair_pred, 1)
    check(meta["greedy_conflicts"] == 0, "greedy conflict")
    dev = cs.aligned(views[:n], views[n:], pair_pred, pair_pred)
    cal = cs.aligned(panels["cal"], panels["cal_rev"], predictions["cal"], predictions["cal_rev"])
    thresholds = [{k: v for k, v in t.items() if not k.endswith(("_lo", "_hi"))}
                  for t in cs.threshold_table(dev, cal, 0, 0)]
    obs = {("first", "raw", *key): sample for key, sample in raw.items()}
    margins = np.array([[r[m+"_margin"] for m in cs.ORDERS] for r in dev])
    for target in TARGETS:
        cuts = [next(t["threshold"] for t in thresholds if t["mode"] == m and t["target"] == target)
                for m in cs.ORDERS]
        for mode, sl in (("ordered", slice(2)), ("mean", slice(2, 3))):
            for key, sample in outcomes(dev, margins[:, sl], np.asarray(cuts)[sl]).items():
                obs[(mode, target, *key)] = sample
    return obs, meta, thresholds, dev, cal


def outcomes(dev, margins, cuts):
    """Preserve each image as one observation with one or two alarm decisions."""
    check(len(dev) % 2 == 0 and margins.shape in ((len(dev), 2), (len(dev), 1))
          and cuts.shape == (margins.shape[1],), "partial pair or order")
    groups = [r["group_id"] for r in dev]
    check(groups[::2] == groups[1::2] and len(set(groups))*2 == len(groups), "pair identity")
    state = np.array([r["visibility"] for r in dev])
    visible = state == "visible"
    alarm = margins > cuts
    correct = alarm == visible[:, None]
    success = correct.reshape(len(dev)//2, -1).all(1)
    out = {}
    for name, part in cs.subset_rows(dev):
        if name == "all":
            continue
        idx = np.array([r["tiny"] for r in dev]) if name == "tiny" else state == name
        ids = [r["group_id"] for r in part]
        out[name, "alarm"] = ids, alarm[idx].mean(1)
        metric = "accuracy_both_orders" if alarm.shape[1] == 2 else "accuracy_mean"
        out[name, metric] = ids, correct[idx].all(1).astype(float)
    changed = visible.reshape(-1, 2).any(1)
    check(np.array_equal(changed.repeat(2), state != "normal")
          and np.array_equal(changed.astype(int), visible.reshape(-1, 2).sum(1)), "pair labels")
    for relation, idx in (("change", changed), ("stable", ~changed)):
        ids = list(np.asarray(groups[::2])[idx])
        metric = "both_images_two_orders" if alarm.shape[1] == 2 else "both_images_mean"
        out[relation, metric] = ids, success[idx].astype(float)
        if alarm.shape[1] == 2:
            out[relation, "both_images_first_order"] = ids, correct[:, 0].reshape(-1, 2)[idx].all(1).astype(float)
            flip = (alarm[:, 0] != alarm[:, 1]).reshape(-1, 2).any(1)
            out[relation, "any_order_disagrees"] = ids, flip[idx].astype(float)
        if relation == "change":
            rank = (margins[visible] > margins[state == "invisible"]).all(1)
            check(not np.any(success[idx] & ~rank), "threshold violates ranking")
            out[relation, "ranked_but_failed"] = ids, (rank & ~success[idx]).astype(float)
    return out


def joint_draws(results, draws, seed):
    """Re-estimate cuts on the same resampled calibration groups for all arms and orders."""
    def cube(pos):
        ref = [(r["group_id"], r["view_id"], r["truth"]) for r in results[0][pos]]
        check(all([(r["group_id"], r["view_id"], r["truth"]) for r in item[pos]] == ref
                  for item in results), "arm alignment")
        return np.stack([[[r[m+"_margin"] for m in cs.ORDERS] for r in item[pos]]
                         for item in results], axis=-1)

    dev, cal = cube(3), cube(4)
    check(len(cal) == 480 and cs.ORDERS == ("original", "reverse", "mean"), "cut protocol")
    truth = np.array([r["truth"] == "Yes" for r in results[0][3]]).reshape(-1, 2)
    dev = dev.reshape(len(truth), 2, 3, len(results))
    change = truth.any(1)
    rng, chunks = np.random.default_rng(seed), defaultdict(list)
    for start in range(0, draws, 64):
        n = min(64, draws - start)
        sample = cal[rng.integers(len(cal), size=(n, len(cal)))]
        cuts = np.partition(sample, [431, 455], axis=1)
        for relation, idx in (("change", change), ("stable", ~change)):
            selected = rng.choice(np.flatnonzero(idx), size=(n, int(idx.sum())))
            values = dev[selected]
            for target, threshold in zip(TARGETS, (0., cuts[:, 455, None, None], cuts[:, 431, None, None])):
                ok = (values > threshold) == truth[selected, :, None, None]
                for mode, sl, metric in (("ordered", slice(2), "both_images_two_orders"),
                                         ("mean", slice(2, 3), "both_images_mean")):
                    chunks[mode, target, relation, metric].append(ok[:, :, :, sl].all((2, 3)).mean(1))
    return {k: np.concatenate(v) for k, v in chunks.items()}


def contrasts(adapters, base):
    check(base in adapters and len(adapters) > 1, "missing base or comparison")
    for i, adapter in enumerate(adapters):
        if adapter != base:
            yield "baseline", i, adapters.index(base)
        if adapter.startswith("p2_"):
            parent = "p1_" + adapter.split("_")[-1]
            check(parent in adapters, "missing unweighted control " + parent)
            yield "weight", i, adapters.index(parent)
        if adapter.endswith("_change"):
            parent = adapter[:-6] + "task"
            check(parent in adapters, "missing task control " + parent)
            yield "change", i, adapters.index(parent)


def comparisons(results, base, draws, seed):
    adapters = [m["adapter"] for _, m, *_ in results]
    pairs = list(contrasts(adapters, base))
    joint = joint_draws(results, draws, seed)
    tables = dict(arm=[], paired=[], thresholds=[], errors=[])
    for _, meta, thresholds, dev, _ in results:
        for name, entries in (("thresholds", thresholds), ("errors", dev)):
            tables[name].extend(dict(adapter=meta["adapter"], route=meta["route"], **r) for r in entries)
    for key, (groups, _) in results[0][0].items():
        mode, target, subset, metric = key
        check(all(obs[key][0] == groups for obs, *_ in results), "group drift")
        data = np.column_stack([obs[key][1] for obs, *_ in results])
        reps = bootstrap(data, groups, draws, seed)
        info = dict(mode=mode, target=target, subset=subset, metric=metric,
                    n=len(groups), groups=len(set(groups)))
        for i, ad in enumerate(adapters):
            tables["arm"].append(dict(adapter=ad, route="wide", **info, value=data[:, i].mean(),
                                      **interval(None if reps is None else reps[:, i])))
        for family, i, j in pairs:
            diff = data[:, i] - data[:, j]
            resampled, net, gap = None, None, None
            if key in joint and target != "zero":
                ref = mode, "zero", subset, metric
                gap = diff.mean() - (results[i][0][ref][1] - results[j][0][ref][1]).mean()
                resampled = joint[key][:, i] - joint[key][:, j]
                net = resampled - (joint[ref][:, i] - joint[ref][:, j])
            tables["paired"].append(dict(family=family, adapter=adapters[i], base_adapter=adapters[j],
                route="wide", **info, value=data[:, i].mean(), base=data[:, j].mean(), delta=diff.mean(),
                up=int((diff > 0).sum()), down=int((diff < 0).sum()),
                **interval(None if reps is None else reps[:, i] - reps[:, j]),
                joint_lo=interval(resampled)["lo"], joint_hi=interval(resampled)["hi"],
                delta_minus_zero=gap, gap_lo=interval(net)["lo"], gap_hi=interval(net)["hi"]))
    return tables


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--runs", nargs="+", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--base-adapter", default="m512")
    cli.add_argument("--base-route", choices=["wide"], default="wide")
    cli.add_argument("--shot", type=int, choices=[1], default=1)
    cli.add_argument("--bootstrap", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=20261228)
    a = cli.parse_args()
    check(a.seed >= 0 and a.bootstrap > 0, "bootstrap settings")
    pairs, panels, pred, files, runs = inputs(a.root, a.runs)
    results = [analyze(pairs, panels, pred[arm]) for arm in sorted(pred)]
    tables = comparisons(results, a.base_adapter, a.bootstrap, a.seed)
    hashes = {}
    a.out.mkdir()
    for name, table in tables.items():
        path = a.out / (name + ".csv")
        with path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        hashes[path.name] = cs.digest(path)
    summary = dict(panel=dict(name="pair_dev", groups=len(pairs), views=2*len(pairs), orders=2,
                              shot=1, calibration_groups=480), arms=[item[1] for item in results],
                   files=files, runs=runs, outputs=hashes, seed=a.seed, bootstrap=a.bootstrap, argv=sys.argv)
    with (a.out / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
