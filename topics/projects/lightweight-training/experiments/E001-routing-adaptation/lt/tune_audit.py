"""Paired V2 final-step audit on fixed A1 + tune exposure cohorts."""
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

from . import exposure_audit as ea
from .score import bootstrap, interval
from .score_io import FIELDS, NONE, check, load_manifest, load_predictions

FEATURES = ("map", "v_peak", "v_rolled", "v_delta")
GAP = {"button_battery", "end_cap", "pcb", "zipper"}
LOCKS = {k: ea.LOCKS[k] for k in (*ea.DEV, "warm")}
LOCKS.update(tune="05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d",
             tune_plus_1536="237ee73f324d345222e72e541992e0499e4cc98e6ad5c7c4d21d40b04875c281")
A1 = "5e35563b2de117fdc8aa43f92b421bf94690a0bef1c8dfd44f65bb26461fb871"


def datasets(root, dev):
    path = root/"manifests"
    check(dev in ea.DEV, "dev1 or dev2")
    train = {}
    for name in ("warm", "tune", "tune_plus_1536"):
        file = path/(name+".jsonl")
        check(ea.digest(file) == LOCKS[name], name)
        train[name] = list(map(json.loads, file.read_bytes().splitlines()))
    plus = train["tune_plus_1536"]
    check(plus[:384] == train["tune"] and len(plus) == 1536, "tune prefix")
    full = train["warm"]+plus
    check(len({r["group_id"] for r in full}) == 2304, "training overlap")
    eligible = {r["category"] for r in plus[384:] if r["visibility"] == "invisible"}
    check({r["category"] for r in plus}-eligible == GAP, "missing product set")
    files = []
    rows, qs, panel = load_manifest(path/(dev+".jsonl"), FIELDS, files, 1)
    check(files[0]["sha256"] == LOCKS[dev], "dev lock")
    ea.expect(panel, groups=192, views=192, questions=768, role="design")
    check({g for r in full for g in (r["group_id"], *r["support_group_ids"])}.isdisjoint(
          g for r in rows for g in (r["group_id"], *r["support_group_ids"])), "train/dev overlap")
    return train, rows, qs, dict(panel, name=dev)


def common(path, action, feature):
    c, result = ea.passed(path, action)
    ea.expect(c, routes=["quad"], k=64, taps=[16], seed=42, feature=feature, deterministic=True,
              attention="sdpa", precision="BF16 host / FP32 adapter")
    check(not any(c.get(k) for k in ("route_k", "budgets", "auxiliary", "project", "train_mass",
                                     "pool", "spatial", "bridge", "mass_base", "prefix_distance"))
          and c.get("control", "aligned") == "aligned", "unexpected intervention")
    ea.expect(c, manifests={str(path.parent.parent/"manifests"/(p+".jsonl")): LOCKS[p] for p in c["panels"]})
    return c, result


def training(root, ckpt, tag, feature, train, weights):
    v1, repeat = tag == "v1", tag == "repeat"
    steps, panel = (48 if v1 else 192), ("tune_plus_1536" if tag == "fresh" else "tune")
    check(ckpt.parent.parent == root/"runs" and ckpt.name == f"step-{steps:05d}.pt", "checkpoint path")
    path = ckpt.parent
    c, result = common(path, "train", feature)
    ea.expect(c, label=("V1-" if v1 else f"V2-{tag}-")+feature, panels=[panel],
              lr=0.001, objects_per_step=8, fields=list(FIELDS[:3]), init_sha256=A1)
    check(c.get("epochs", 1) == (4 if repeat else 1), "training epochs")
    sha = ea.digest(ckpt)
    stream = ea.read(path/"stream.json")
    ea.expect(result, step=steps, total_steps=steps, stream=ea.digest(path/"stream.json"),
              model_hash=weights, arch="m512+"+feature, training_routes={"quad": 8*steps})
    check(len(stream) == 8*steps, "training stream length")
    rows = train[panel]
    for j, item in enumerate(stream):
        epoch, i = divmod(j, len(rows))
        row = rows[i]
        ea.expect(item, epoch=epoch, i=i, route="quad", k=64, view_id=row["view_id"],
                  supports=row["support_view_ids"][:1],
                  qids=[row["questions"][f]["question_id"] for f in FIELDS[:3]])
    saves = [json.loads(v) for v in (path/"stdout.log").read_text().splitlines()
             if v.startswith('{"saved":') and ckpt.name in v]
    check(saves and all(s["sha256"] == sha and s["model"] == weights for s in saves), "trained weights")
    return dict(training=str(path), train_config=ea.digest(path/"config.json"), stream=result["stream"],
                step=steps, unique=len(rows), checkpoint=sha, weights=weights)


def layout(path, feature, dev, rows):
    shared, extra = sha256(), sha256()
    start = 192*ea.DEV.index(dev)
    with gzip.open(path/"layouts.jsonl.gz", "rt") as stream:
        n = 0
        for i, raw in enumerate(stream):
            if not start <= i < start+len(rows):
                continue
            obj = json.loads(raw)
            ea.expect(obj, id=i, view_id=rows[i-start]["view_id"], route="quad")
            ref, q = obj["slots"]
            ea.expect(q["meta"], evidence=feature, name="quad", control="aligned")
            check(len(ref["idx"]) == 16 and len(q["idx"]) == 64 and len(obj["positions"]) == 4, "layout")
            core = [obj["positions"], *[(s["idx"], s["sources"], s["feature_sha256"]) for s in (ref, q)]]
            shared.update(json.dumps(core).encode())
            extra.update(bytes.fromhex(q["extra_sha256"]))
            n += 1
    check(n == len(rows), "incomplete layouts")
    return shared.hexdigest(), extra.hexdigest()


def load_arm(root, path, dev, train, rows, qs, v1=False):
    check(path.parent == root/"runs", "run path")
    label = ea.read(path/"config.json")["label"]
    tags = ("v1",) if v1 else ("repeat", "fresh")
    labels = {("V1-dev-" if v1 else f"V2-dev-{tag}-")+f: (tag, f) for tag in tags for f in FEATURES}
    check(label in labels, "unexpected evaluation label")
    tag, feature = labels[label]
    adapter = ("v1_" if v1 else f"v2_{tag}_")+feature
    c, result = common(path, "eval", feature)
    ea.expect(c, adapter=adapter, panels=list(ea.DEV), fields=list(FIELDS))
    check(c.get("micro_eval", 4) == 4, "expected B4")
    ea.expect(result, processed=384, predictions=1536, layouts=384, panels={d:768 for d in ea.DEV})
    source = training(root, Path(c["init"]), tag, feature, train, result["weights"])
    check(c["init_sha256"] == source["checkpoint"], "eval checkpoint hash")
    file, files = path/f"panel-{dev}.jsonl", []
    preds = load_predictions([file], qs, files)
    if (path/"evidence.json").is_file():
        ea.expect(ea.read(path/"evidence.json")[file.name], sha256=files[0]["sha256"])
    check(set(preds) == {(adapter, "quad")}, "arm key")
    arm = preds[adapter, "quad"]
    check(list(arm) == list(qs), "qid order")
    for i, (qid, (row, _, q)) in enumerate(qs.items()):
        p = arm[qid]
        ea.expect(p, run_id=path.name, object_id=row["object_id"], kq=64, kr=[16], kextra=0,
                  option_order=list(q["option_ids"].values()), layout_id=i//4+192*ea.DEV.index(dev))
        if p["pred"] in q["letters"]:
            check(p["logits"][q["letters"].index(p["pred"])] == max(p["logits"]), "greedy conflict")
    shared, extra = layout(path, feature, dev, rows)
    return (tag, feature), arm, dict(adapter=adapter, feature=feature, tag=tag, greedy_conflicts=0,
           run=str(path), config=ea.digest(path/"config.json"), predictions=files[0]["sha256"],
           layout=shared, extra=extra, **source)


def masks(rows, old, final, field):
    states = np.array([r["visibility"] for r in rows])
    if field == "vis":
        gap = np.array([r["category"] in GAP for r in rows])
        invisible = states == "invisible"
        return dict(visible=states=="visible", normal=states=="normal", invisible=invisible,
                    gap=invisible & gap, other=invisible & ~gap)
    truth = np.array([ea.semantic(r, field) for r in rows])
    guesses, valid, seen = [], [], []
    for train in (old, final):
        counts = defaultdict(Counter)
        for r in train:
            if r["visibility"] == "visible":
                counts[ea.cell(r)][ea.semantic(r, field)] += 1
        guesses.append(ea.prior(train, rows, field)[0])
        seen.append(ea.prior(train, rows, "joint")[1])
        valid.append(np.array([c.total() >= 2 and list(c.values()).count(max(c.values())) == 1
                               for c in (counts[ea.cell(r)] for r in rows)]))
    check(not (seen[0] & ~seen[1]).any(), "non-nested histories")
    eligible = valid[0] & valid[1]
    wrong = eligible & (guesses[0] != truth) & (guesses[1] != truth)
    return dict(all=np.ones(len(rows), bool), both_wrong=wrong,
                same_wrong=wrong & (guesses[0] == guesses[1]), other_unique=eligible & ~wrong,
                joint_old=seen[0], joint_added=seen[1] & ~seen[0], joint_never=~seen[1])


def points(row, arm, field):
    """Observed answer, unique concrete maximum, and uniform credit over all concrete maxima."""
    if field == "joint":
        return points(row, arm, "type") * points(row, arm, "loc")
    actual = ea.answer(row, arm, field, "first")
    if field == "vis":
        return np.array([float(actual == "Yes")])
    q = row["questions"][field]
    p = arm[q["question_id"]]
    scores = {k: v for k, v in zip(p["option_order"], p["logits"], strict=True) if k != NONE}
    truth = ea.semantic(row, field)
    top = max(scores.values())
    n = sum(v == top for v in scores.values())
    return np.array([actual == truth, scores[truth] == top and n == 1, (scores[truth] == top)/n])


def score(rows, old, final, arms, draws=2000, seed=20261228):
    check(len({r["group_id"] for r in rows}) == len(rows), "repeated workpiece")
    tables = dict(arm=[], paired=[], heterogeneity=[])
    keys = list(arms)
    for field in ("vis", "type", "loc", "joint"):
        sub = [r for r in rows if field == "vis" or r["visibility"] == "visible"]
        ids = np.array([r["group_id"] for r in sub])
        cohorts = masks(sub, old, final, field)
        data = np.array([[points(r, a, field) for a in arms.values()] for r in sub])
        modes = ("alarm",) if field == "vis" else ("first", "strict", "split")
        for k, mode in enumerate(modes):
            differences = {}
            for h, (name, mask) in enumerate(cohorts.items()):
                y, groups = data[mask, :, k], ids[mask]
                n = len(groups)
                head = dict(field=field, mode=mode, subset=name, n=n,
                            gid_sha256=sha256(json.dumps(sorted(groups.tolist())).encode()).hexdigest())
                reps = bootstrap(y, groups, draws, seed+h)
                for i, (tag, feature) in enumerate(keys):
                    tables["arm"].append(dict(**head, tag=tag, feature=feature, total=y[:, i].sum(),
                                              rate=y[:, i].mean() if n else None))
                for feature in FEATURES:
                    i, j = (keys.index((tag, feature)) for tag in ("repeat", "fresh"))
                    delta = y[:, j]-y[:, i]
                    d = delta.mean() if n else None
                    r = None if reps is None else reps[:, j]-reps[:, i]
                    differences[name, feature] = n, d, r
                    tables["paired"].append(dict(**head, feature=feature, repeat=y[:, i].sum(),
                        fresh=y[:, j].sum(), up=int((delta > 0).sum()), down=int((delta < 0).sum()),
                        delta=d, **interval(r)))
            contrasts = [("gap", "other")] if field == "vis" else [
                ("both_wrong", "other_unique"), ("joint_added", "joint_old"), ("joint_never", "joint_old")]
            for target, base in contrasts:
                check(not (cohorts[target] & cohorts[base]).any(), "intersecting strata")
                for feature in FEATURES:
                    n, a, x = differences[target, feature]
                    m, b, y = differences[base, feature]
                    tables["heterogeneity"].append(dict(field=field, mode=mode, feature=feature,
                        target=target, base=base, n=n, base_n=m, target_delta=a, base_delta=b,
                        difference=a-b if n and m else None,
                        **interval(None if x is None or y is None else x-y)))
    return tables


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs=8, type=Path, required=True)
    p.add_argument("--v1", nargs=4, type=Path, default=[])
    p.add_argument("--dev", choices=ea.DEV, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261228)
    args = p.parse_args(argv)
    check(args.bootstrap >= 0 and args.seed >= 0, "bootstrap or seed")
    root = Path(os.environ["LT_ROOT"])
    train, rows, qs, panel = datasets(root, args.dev)
    arms, meta = {}, []
    for v1, paths in ((False, args.runs), (True, args.v1)):
        for path in paths:
            key, arm, info = load_arm(root, path.resolve(), args.dev, train, rows, qs, v1)
            check(key not in arms, "duplicate arm")
            arms[key] = arm
            meta.append(info)
    check(len({m["layout"] for m in meta}) == 1, "layout mismatch")
    for feature in FEATURES:
        check(len({m["extra"] for m in meta if m["feature"] == feature}) == 1, "feature input mismatch")
    data = score(rows, train["warm"]+train["tune"], train["warm"]+train["tune_plus_1536"],
                 arms, args.bootstrap, args.seed)
    args.out.mkdir(parents=True)
    outputs = {}
    for name, table in data.items():
        path = args.out/(name+".csv")
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        outputs[path.name] = ea.digest(path)
    report = dict(panel=panel, arms=meta, outputs=outputs, seed=args.seed, bootstrap=args.bootstrap,
                  locks=LOCKS, a1=A1, absent_invisible=sorted(GAP),
                  command=[sys.executable, "-B", "-m", "lt.tune_audit", *argv],
                  sources={n: ea.digest(Path(__file__).with_name(n)) for n in
                           ("tune_audit.py", "exposure_audit.py", "score.py", "score_io.py")})
    with (args.out/"summary.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(args.dev, len(arms), "arms", len(data["paired"]), "paired estimates")


if __name__ == "__main__":
    main()
