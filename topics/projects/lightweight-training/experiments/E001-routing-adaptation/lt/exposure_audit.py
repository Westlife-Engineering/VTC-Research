"""Fixed-cohort, product/camera prior audit of matched E001 A2 development arms."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from .score import bootstrap, interval
from .score_io import FIELDS, NONE, check, load_manifest, load_predictions, unique_keys

LOCKS = {
    "dev1": "688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc",
    "dev2": "b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6",
    "warm": "4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632",
    "a2_original_3072": "7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a",
    "a2_random_3072": "5daf69c4983dc66df43c96bd9921282cffb026362a62e15cb981fec2d57f6387",
    "a2_stratified_3072": "a1409ac7f8ff274676df7fdf3fd8017bf319c65a9e6288c78e57c17d1a54dee1",
    "a2_stratified_768": "3d6a509baf9c2fcccd4c62599c6a3956fdb534e1ba999540456ad3e7cf5c74e0",
}
TRAIN = {"a1": "warm", "repeat": "warm", "stratrepeat": "a2_stratified_768",
         "original": "a2_original_3072", "random": "a2_random_3072",
         **{k: "a2_stratified_3072" for k in ("stratified", "global", "div", "wide", "full", "wide16")}}
DEV = ("dev1", "dev2")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_keys)


def expect(item, **expected):
    for key, val in expected.items():
        check(key in item and item[key] == val, f"mismatch {key}, expected {val}")


def passed(path, action):
    c = read(path/"config.json")
    expect(c, action=action, arch="m512", slots=[0], ref_k=[16], side=448, start=0, stop=None,
           stride=1, model_revision="cc594898137f460bfe9f0759e9844b3ce807cfb5",
           dataset_revision="6713deac4c5fb286c2139b2d674258a25af5ddde")
    check(digest(Path(c["source_dir"])/"sha256.json") == c["source_hash"], "source lock")
    expect(read(path/"request.json"), config_sha256=digest(path/"config.json"))
    expect(read(path/"exit.json"), status="passed", rc=0)
    result = read(path/"result.json")
    expect(result, complete=True)
    return c, result


@lru_cache(maxsize=8)
def training(root, name):
    file = root/"manifests"/(name+".jsonl")
    check(name in TRAIN.values() and digest(file) == LOCKS[name], "invalid training manifest")
    rows = list(map(json.loads, file.read_bytes().splitlines()))
    check(all(r["role"] == r["support_role"] == "train" for r in rows)
          and len({r["group_id"] for r in rows}) == len(rows), "training identities")
    return rows


def exposure(root, path, tag, step, model):
    c, result = passed(path, "train")
    panel = TRAIN[tag]
    rows = training(root, panel)
    baseline = training(root, "a2_original_3072")
    epoch = 4 if tag in ("repeat", "stratrepeat") else 1
    multi = tag in ("a1", "original", "random", "stratified", "repeat", "stratrepeat")
    routes = ["global", "div", "pool"] if multi else ["wide" if tag == "wide16" else tag]
    expect(c, label="A1-m512" if tag == "a1" else "A2-"+tag, panels=[panel], fields=list(FIELDS[:3]),
           objects_per_step=8, lr=0.0001, routes=routes, k={"wide16": 16, "full": 256}.get(tag, 64),
           manifests={str(root/"manifests"/(panel+".jsonl")): LOCKS[panel]})
    check(c.get("epochs", 1) == epoch and not any(c.get(k) for k in
          ("init", "budgets", "auxiliary", "feature")), "unexpected training schedule")
    stream = read(path/"stream.json")
    h = digest(path/"stream.json")
    expect(result, step=len(rows)*epoch//8, stream=h)
    check(len(stream) == len(rows)*epoch >= step*8, "step exceeds training")
    for j, item in enumerate(stream[:step*8]):
        r = rows[j % len(rows)]
        expect(item, i=j % len(rows), epoch=j // len(rows), view_id=r["view_id"], k=c["k"],
               route=routes[j % len(routes)], supports=r["support_view_ids"][:1],
               qids=[r["questions"][f]["question_id"] for f in FIELDS[:3]])
    n = min(step*8, len(rows))
    check({r["view_id"] for r in rows[:n]} == {r["view_id"] for r in baseline[:n]}, "prefix cohort")
    ckpt = path/f"step-{step:05d}.pt"
    sha = digest(ckpt)
    saved = [json.loads(line) for line in (path/"stdout.log").read_text().splitlines()
             if line.startswith('{"saved":') and ckpt.name in line]
    check(saved and all(s["sha256"] == sha and s["model"] == model for s in saved), "checkpoint weights")
    return dict(training=str(path), train_panel=panel, unique=n, presentations=step*8,
                stream=h, checkpoint=sha, weights=model, training_routes=routes, train_k=c["k"],
                train_config=digest(path/"config.json"))


def load_arm(root, path, dev, qs):
    c, result = passed(path, "eval")
    m = re.fullmatch(r"A2-dev-([a-z0-9]+)-(96|192|288|384)", c["label"])
    if c["label"] == "R69-dev-1-m512":
        tag, step, adapter = "a1", 96, "m512"
    else:
        check(m and m[1] in TRAIN and m[1] != "a1", "unknown evaluation label")
        tag, step, adapter = m[1], int(m[2]), f"a2_{m[1]}_{m[2]}"
    expect(c, panels=list(DEV), fields=list(FIELDS), adapter=adapter,
           manifests={str(root/"manifests"/(d+".jsonl")): LOCKS[d] for d in DEV})
    routes = c["routes"]
    check(c.get("micro_eval", 4) == 4 and not c.get("feature") and not c.get("mass_base"),
          "evaluation protocol")
    check(all(c.get("route_k", {}).get(r, c["k"]) in ((64, 256) if r == "full" else (64,))
              for r in routes), "64 query visual tokens or full required")
    check(len(set(routes)) == len(routes) and routes, "duplicate route")
    expect(result, processed=384, predictions=384*4*len(routes),
           panels={d: 192*4*len(routes) for d in DEV})
    ckpt = Path(c["init"])
    check(ckpt.name == f"step-{step:05d}.pt" and ckpt.parent.parent == root/"runs", "checkpoint path")
    source = exposure(root, ckpt.parent, tag, step, result["weights"])
    check(source["checkpoint"] == c["init_sha256"], "checkpoint SHA")
    panel = path/f"panel-{dev}.jsonl"
    hashes = []
    preds = load_predictions([panel], qs, hashes)
    if (path/"evidence.json").exists():
        expect(read(path/"evidence.json")[panel.name], sha256=hashes[0]["sha256"])
    check(set(preds) == {(adapter, r) for r in routes}, "route subset mismatch")
    arms, meta = {}, []
    for j, route in enumerate(routes):
        p = preds[adapter, route]
        check(list(p) == list(qs), "question order")
        k = 256 if route == "full" else c["k"]
        conflicts = 0
        for i, (qid, (row, f, q)) in enumerate(qs.items()):
            rec = p[qid]
            expect(rec, run_id=path.name, object_id=row["object_id"], kq=k, kr=[16], kextra=0,
                   option_order=[q["option_ids"][l] for l in q["letters"]],
                   layout_id=(i//4+192*DEV.index(dev))*len(routes)+j)
            if rec["pred"] in q["letters"]:
                conflicts += rec["logits"][q["letters"].index(rec["pred"])] < max(rec["logits"])
        check(not conflicts, "inconsistent greedy answer")
        name = f"{tag}@{step}"
        arms[name, route] = p
        meta.append(dict(name=name, route=route, adapter=adapter, kq=k, kr=[16], tag=tag, step=step,
                         greedy_conflicts=conflicts, run=str(path), config=digest(path/"config.json"),
                         predictions=hashes[0]["sha256"], **source))
    return arms, meta


def semantic(r, field):
    if field == "vis":
        return "Yes" if r["visibility"] == "visible" else "No"
    if field in ("joint", "binding"):
        return r["code"] + "@" + r["loc"]
    return r["code"] if field == "type" else r["loc"]


def answer(row, arm, field, mode):
    if field == "joint":
        return "@".join(answer(row, arm, f, mode) for f in ("type", "loc"))
    q = row["questions"][field]
    p = arm[q["question_id"]]
    if mode == "first":
        return q["option_ids"].get(p["pred"], "?")
    choices = [i for i, l in enumerate(q["letters"]) if q["option_ids"][l] != NONE]
    return q["option_ids"][q["letters"][max(choices, key=p["logits"].__getitem__)]]


def cell(r):
    return r["category"], r["camera"]


def prior(train, rows, field):
    counts = defaultdict(Counter)
    for r in train:
        if field == "vis" or r["visibility"] == "visible":
            for key in ((), cell(r)):
                counts[key][semantic(r, field)] += 1
    guesses, seen = [], []
    for r in rows:
        here = counts[cell(r)]
        options = here or counts[()]
        guesses.append(min(options, key=lambda a: (-options[a], a)))
        seen.append(semantic(r, field) in here)
    return np.array(guesses), np.array(seen)


def cohorts(rows, truth, cold, final):
    """Two fixed partitions, independent of the model and the checkpoint being evaluated."""
    w, ws = cold
    f, fs = final
    check(not (ws & ~fs).any(), "non-nested exposure")
    yield "all", np.ones(len(rows), dtype=bool)
    for name, mask in (("warm", ws), ("added", ~ws & fs), ("never", ~fs)):
        yield "seen_"+name, mask
    for i in (0, 1):
        for j in (0, 1):
            yield f"prior_{i}{j}", ((w == truth) == i) & ((f == truth) == j)
    for v in ("visible", "normal", "invisible"):
        mask = np.array([r["visibility"] == v for r in rows])
        if mask.any() and not mask.all():
            yield v, mask
    yield "tiny", np.array([0 < r["mask_pixels"]*400 < 1024**2 for r in rows])


def pairs(keys, meta, requests):
    used, result = set(), []
    for label, left, right in requests:
        check(label.strip() and label not in used and left != right, "ambiguous pair")
        used.add(label)
        common = sorted({r for a, r in keys if a == left} & {r for a, r in keys if a == right})
        check(common, f"no shared route for {label}")
        for r in common:
            i, j = keys.index((left, r)), keys.index((right, r))
            check(meta[i]["kq"] == meta[j]["kq"], "unmatched query budget")
            result.append((dict(pair=label, base=left, target=right, route=r), i, j))
    return result


def counts(hits, prior_ok):
    return dict(correct=int(hits.sum()), reference_correct=int(prior_ok.sum()),
                rescued=int((hits & ~prior_ok).sum()), lost=int((~hits & prior_ok).sum()),
                retained=int((hits & prior_ok).sum()))


def matched(rows, truth, field):
    """Unordered, possibly overlapping pairs. The two true semantics must both be possible."""
    for i, j in combinations(range(len(rows)), 2):
        if cell(rows[i]) != cell(rows[j]) or truth[i] == truth[j]:
            continue
        check(rows[i]["support_view_ids"][0] == rows[j]["support_view_ids"][0], "support drift")
        if field == "binding" and any(truth[x] not in rows[y]["questions"][field]["option_ids"].values()
                                      for x, y in ((i, j), (j, i))):
            continue
        yield i, j


def score(rows, train, arms, meta, requests, draws, seed):
    keys = list(arms)
    check(keys == [(m["name"], m["route"]) for m in meta], "metadata order")
    contrasts = pairs(keys, meta, requests)
    tables = dict(arm=[], paired=[], prior=[], matched=[])
    for field in (*FIELDS, "joint"):
        sub = [r for r in rows if field == "vis" or r["visibility"] == "visible"]
        truth = np.array([semantic(r, field) for r in sub])
        ids = np.array([r["group_id"] for r in sub])
        anchors = {n: prior(train[:n], sub, field) for n in {768, 3072, *(m["unique"] for m in meta)}}
        parts = list(cohorts(sub, truth, anchors[768], anchors[3072]))
        if field in ("type", "loc"):
            early, late = [prior(train[:n], sub, "joint")[1] for n in (768, 3072)]
            parts.extend([("joint_warm", early), ("joint_added", ~early & late), ("joint_never", ~late)])
        for mode in (["first"] if field == "vis" else ["first", "specific"]):
            vals = np.array([[answer(r, a, field, mode) for a in arms.values()] for r in sub])
            hit = vals == truth[:, None]
            shared = dict(field=field, mode=mode)
            matched_pairs = list(matched(sub, truth, field))
            for j, (name, route) in enumerate(keys):
                info = dict(**shared, name=name, route=route)
                for which, n in [("warm", 768), ("final", 3072), ("actual", meta[j]["unique"])]:
                    guess, seen = anchors[n]
                    agree = vals[:, j] == guess
                    available = sum(g in r["questions"]["binding"]["option_ids"].values()
                                    for r, g in zip(sub, guess)) if field == "binding" else len(sub)
                    tables["prior"].append(dict(**info, prior=which, n=len(sub), train_n=n,
                        seen=int(seen.sum()), available=available, agree=int(agree.sum()),
                        echo_wrong=int((agree & ~hit[:, j]).sum()), **counts(hit[:, j], guess == truth)))
                tables["matched"].append(dict(**info, pairs=len(matched_pairs),
                    groups=len({i for ij in matched_pairs for i in ij}),
                    cells=len({cell(sub[i]) for i, _ in matched_pairs}),
                    both=sum(int(hit[i,j] and hit[k,j]) for i,k in matched_pairs),
                    same_answer=sum(int(vals[i,j] == vals[k,j]) for i,k in matched_pairs)))
            echo = (vals == anchors[3072][0][:,None]) & ~hit
            for subset, mask in parts:
                groups, correct = ids[mask], hit[mask]
                n = len(groups)
                head = dict(**shared, subset=subset, n=n, cells=len({cell(r) for r,x in zip(sub, mask) if x}),
                            gid_sha256=sha256(json.dumps(sorted(groups.tolist())).encode()).hexdigest())
                avg = correct.mean(0) if n else [None]*len(keys)
                reps = bootstrap(correct.astype(float), groups, draws, seed) if n and contrasts else None
                for j, (name, route) in enumerate(keys):
                    v = vals[mask,j]
                    tables["arm"].append(dict(**head, name=name, route=route, correct=int(correct[:,j].sum()),
                        accuracy=avg[j], invalid=int((np.char.find(v, "?") >= 0).sum()),
                        yes=int((v == "Yes").sum()) if field == "vis" else None,
                        echo_wrong=int(echo[mask,j].sum())))
                for pair, i, j in contrasts:
                    delta = reps[:,j]-reps[:,i] if reps is not None else None
                    tables["paired"].append(dict(**head, **pair, **counts(correct[:,j], correct[:,i]),
                        rescue_from_echo=int((echo[mask,i] & correct[:,j]).sum()),
                        lost_to_echo=int((correct[:,i] & echo[mask,j]).sum()),
                        delta=avg[j]-avg[i] if n else None, **interval(delta)))
    return tables


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--dev", choices=DEV, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pair", nargs=3, action="append", default=[], metavar=("LABEL", "FROM", "TO"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args(argv)
    check(args.bootstrap >= 0 and args.seed >= 0, "bootstrap or seed")
    root, dev = Path(os.environ["LT_ROOT"]), args.dev
    panel = root/"manifests"/(dev+".jsonl")
    check(digest(panel) == LOCKS[dev], "dev hash")
    rows, qs, info = load_manifest(panel, FIELDS, [], shot=1)
    expect(info, groups=192, views=192, questions=768, role="design")
    train = training(root, "a2_original_3072")
    check({g for r in train for g in (r["group_id"], *r["support_group_ids"])}.isdisjoint(
          g for r in rows for g in (r["group_id"], *r["support_group_ids"])), "train/dev overlap")
    arms, meta = {}, []
    for path in args.runs:
        preds, details = load_arm(root, path.resolve(), dev, qs)
        check(arms.keys().isdisjoint(preds), "duplicate arm")
        arms.update(preds)
        meta.extend(details)
    data = score(rows, train, arms, meta, args.pair, args.bootstrap, args.seed)
    args.out.mkdir(parents=True)
    outputs = {}
    for name, table in data.items():
        if table:
            path = args.out/(name+".csv")
            with path.open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)
            outputs[path.name] = digest(path)
    summary = dict(panel=dict(**info, name=dev), arms=meta, outputs=outputs, pairs=args.pair,
                   seed=args.seed, bootstrap=args.bootstrap, locks=LOCKS,
                   command=[sys.executable, "-B", "-m", "lt.exposure_audit", *argv],
                   source={f: digest(Path(__file__).with_name(f)) for f in
                           ("exposure_audit.py", "score.py", "score_io.py")})
    with (args.out/"summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(dev, len(arms), "arms", len(data["paired"]), "paired measures", flush=True)


if __name__ == "__main__":
    main()
