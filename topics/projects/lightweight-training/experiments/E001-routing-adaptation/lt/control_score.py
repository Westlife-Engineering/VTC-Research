"""Audit E001 visibility controls from passed evaluation directories. CPU only."""
import argparse
import ast
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from .score import bootstrap, interval, slices
from .score_compare import auc_replicates
from .score_io import FIELDS, check, load_manifest, load_predictions, unique_keys

# Frozen dev panels and controls/receipt.json. The pair population is fixed before inference.
LOCK = {
    "dev3a": "4450a008502a31f02a4a5119239c9e2fe22728b466c7f9ba6d2bde72d998aac4",
    "dev3a_rev": "f6eb47cf3e0f527da7c13ff9ce8b92fb9a3c0f002d5c74cbf7384eaaac524b9d",
    "dev1": "688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc",
    "dev1_rev": "445aeebc4d60d27d2101b66583d92c48959293094493d594f9b55347c01c7cc7",
    "dev1_pair": "023cf9e10d15ccc01047a05f01e484ef887630522783e6b839c4847da545ee5d",
    "dev1_pair_rev": "82dc591e16f1fec0aefcc929f988e839806592de1af577008de2b5dc57dd4e4e",
    "dev2": "b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6",
    "dev2_rev": "c562dfa4459125d81acd9d2a53f0050091c166dc8ebee186eddb8b432fb7cb01",
    "dev2_pair": "25e53b14f0cc8bd6a556bb4ebfd94ddb4c4f916872fdaed5a1dd250e67036f81",
    "dev2_pair_rev": "2679413fda6dbd2f790adc76710181c312d96c3a6121e915d7b88a982d4f61aa",
    "cal": "ebd46710c5551823a98d2a6b4583573a32bdf9d33b368a3f8fe452a122df55f3",
    "cal_rev": "b233ec2571aac4543dd279e893b29279e741c2c337d650e0aa4485d1d667d96d",
}
ORDERS = ("original", "reverse", "mean")


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_keys)


def stable(lock, key, value, label):
    check(lock.setdefault(key, value) == value, f"{label} changed: {key}")


def model_lock(c, result):
    src = Path(c["source_dir"])
    check(digest(src / "sha256.json") == c["source_hash"], "source snapshot")
    host = src / "lt/host.py"
    check(digest(host) == read(src / "sha256.json")["lt/host.py"], "host code hash")
    code = ast.parse(host.read_text())
    text = [ast.dump(node) for node in code.body if getattr(node, "name", "") in ("template", "Text")]
    check(len(text) == 2, "missing text implementation")
    if c["adapter"] == "none":
        check(not c.get("init") and result["weights"] == "none", "unexpected weights")
    else:
        check(digest(Path(c["init"])) == c["init_sha256"] and len(result["weights"]) == 64,
              "checkpoint mismatch")
    keys = ("model_revision", "dataset_revision", "env_hash", "precision", "attention", "side",
            "taps", "slots", "ref_k", "k", "arch", "feature", "control", "init_sha256", "seed")
    return dict(**{k: c.get(k) for k in keys}, weights=result["weights"],
                template_sha256=sha256("".join(text).encode()).hexdigest())


def load_panels(root, names, shot, files):
    panels, support, ids = {}, {}, set()
    for name in sorted(names):
        path = root / (name + ".jsonl")
        rows, qs, meta = load_manifest(path, FIELDS, files, shot)
        check(files[-1]["sha256"] == LOCK[name] and meta["groups"] == len(rows), f"panel {name}")
        check(ids.isdisjoint(qs), "duplicate question across panels")
        ids.update(qs)
        for r in rows:
            cell = r["category"], r["camera"]
            stable(support, cell, r["support_view_ids"], "reference")
        panels[name] = rows
    return panels


def reference_lock(locks, arm, ref, view, slot, shot):
    # Only the U2 policies depend on the query. Support IDs remain fixed per camera.
    label, route = arm.split("/",1)
    key = arm, ref
    if label=="u2_map" and route in ("ref_match","ref_aligned","ref_ring",
                                        "cross_match_grid","cross_grid_match","cross_match_shuffle"):
        check(shot==1 and slot["meta"]["name"]==route and len(slot["idx"])==16, "U2 support policy")
        key = arm, ref, view
    stable(locks["reference"], key, slot, "reference features")


def run_predictions(d, panels, shot, selected, locks, predictions, files):
    """Validate even non-vis questions in a mixed run before selecting its visibility items."""
    check(read(d / "exit.json")["status"] == "passed", f"incomplete {d}")
    c, res = read(d / "config.json"), read(d / "result.json")
    check(read(d / "request.json")["config_sha256"] == digest(d / "config.json"), "config mismatch")
    check(c["action"] == "eval" and res["complete"] and "vis" in c["fields"]
          and c["slots"] == list(range(shot)), "expected visibility evaluation with matching shot")
    check(len(set(c["fields"])) == len(c["fields"]) and set(c["fields"]) <= set(FIELDS), "fields")
    source = model_lock(c, res)
    raw = []
    for path, sha in c["manifests"].items():
        name = Path(path).stem
        check(LOCK[name] == sha == digest(Path(path)), f"manifest mismatch {name}")
        raw.extend((name, r) for r in panels[name])
    rows = raw[c["start"]:c["stop"]:c["stride"]]
    expected = {r["questions"][f]["question_id"]: (r, f, r["questions"][f])
                for name, r in rows for f in c["fields"] if f in r["questions"]}
    arms = load_predictions([d / "pred.jsonl"], expected, files)
    check(set(arms) == {(c["adapter"], route) for route in c["routes"]}, "arm coverage")
    check(len(rows) == res["processed"] and res["layouts"] == len(rows)*len(arms)
          and res["predictions"] == len(expected)*len(arms), "incomplete coverage")
    batches = set()
    with gzip.open(d / "layouts.jsonl.gz") as stream:
        for i, (name, r) in enumerate(rows):
            fields = [f for f in c["fields"] if f in r["questions"]]
            batch = min(c.get("micro_eval", len(fields)), len(fields))
            batches.add(batch)
            for j, route in enumerate(c["routes"]):
                key = c["adapter"], route
                arm = "/".join(key)
                trace = json.loads(next(stream), object_pairs_hook=unique_keys)
                slots = trace["slots"]
                check(trace["id"] == i*len(arms)+j and trace["route"] == route and
                      trace["view_id"] == r["view_id"] and len(slots) == shot+1, "layout identity")
                lengths = [len(s["idx"]) for s in slots]
                planned = [(c["side"]//28)**2 if x == "full" else x for x in c["ref_k"]]
                check(lengths == planned + [(c["side"]//28)**2 if route == "full" else c["k"]], "budget")
                for f in fields:
                    q = r["questions"][f]
                    p = arms[key][q["question_id"]]
                    check(p["layout_id"] == trace["id"] and p["run_id"] == d.name and
                          p["object_id"] == r["object_id"] and p["kr"] + [p["kq"]] == lengths and
                          p["kextra"] == 0 and p["option_order"] == [q["option_ids"][l] for l in q["letters"]],
                          "prediction identity, option order or budget")
                    if p["pred"] in q["letters"]:
                        check(p["logits"][q["letters"].index(p["pred"])] == max(p["logits"]),
                              "greedy conflict")
                if arm not in selected:
                    continue
                stable(locks["weights"], c["adapter"], (source["weights"], source["init_sha256"]), "weights")
                stable(locks["model"], arm, source, "model or protocol")
                stable(locks["budget"], arm, lengths, "visual token count")
                for vid, slot in zip(r["support_view_ids"], slots[:-1]):
                    reference_lock(locks, arm, vid, r["view_id"], slot, shot)
                signature = [slots[-1], trace["positions"][fields.index("vis")]]
                stable(locks["image"], (arm, r["view_id"]), signature, "layout or positions")
                qid = r["questions"]["vis"]["question_id"]
                dest = predictions[arm][name]
                check(qid not in dest, f"duplicate vis {arm} {qid}")
                dest[qid] = arms[key][qid]
        check(not stream.read(), "extra layout")
    hashes = {f: digest(d / f) for f in ("request.json", "config.json", "exit.json", "result.json",
                                         "layouts.jsonl.gz", "pred.jsonl")}
    if "panels" in res:
        # The worker may write redundant per-panel ledgers. Never score them a second time.
        owners = {r["questions"][f]["question_id"]: name for name, r in rows for f in r["questions"]}
        split = {name: sha256() for name in c["panels"]}
        counts = defaultdict(int)
        with (d / "pred.jsonl").open("rb") as raw:
            for line in raw:
                tag = owners[json.loads(line)["question_id"]]
                split[tag].update(line)
                counts[tag] += 1
        check(counts == res["panels"], "panel counts")
        for name, h in split.items():
            filename = f"panel-{name}.jsonl"
            hashes[filename] = digest(d / filename)
            check(hashes[filename] == h.hexdigest(), f"panel index drift: {name}")
    if (d / "evidence.json").exists():
        prior = read(d / "evidence.json")
        check(all(prior[f]["sha256"] == sha for f, sha in hashes.items()), "evidence changed")
    return dict(run_id=d.name, batches=sorted(batches), fields=c["fields"], labels=c["panels"],
                hashes=hashes, protocol=source, source_sha256=c["source_hash"])


def semantic(question, p):
    values = dict(zip(p["option_order"], p["logits"]))
    answer = question["option_ids"].get(p["pred"], "invalid")
    return answer, values["Yes"] - values["No"]


def aligned(original, reverse, first, second, *, reuse=False):
    """Each output is one actual view, never a pooled pair of different objects."""
    lookup = {r["view_id"]: r for r in reverse}
    check(len(original) == len(reverse) == len(lookup), "order cardinality")
    result = []
    for r in original:
        s = lookup[r["view_id"]]
        a, b = r["questions"]["vis"], s["questions"]["vis"]
        same = ("group_id", "object_id", "visibility", "image_sha256", "support_view_ids", "pair_id")
        check(all(r.get(k) == s.get(k) for k in same) and a["answer"] != b["answer"]
              and a["semantic_answer"] == b["semantic_answer"] and a["question_id"] != b["question_id"]
              and a["prompt"].splitlines()[0] == b["prompt"].splitlines()[0], "order mismatch")
        if reuse:
            p, q = (first[r["view_id"], t["prompt"]] for t in (a, b))
            for question, pred in ((a, p), (b, q)):
                check(pred["view_id"] == r["view_id"] and pred["group_id"] == r["group_id"]
                      and pred["target"] == question["target"]
                      and pred["option_order"] == [question["option_ids"][l] for l in question["letters"]]
                      and pred["prompt_sha256"] == sha256(question["prompt"].encode()).hexdigest()
                      and pred["support_view_ids"] == r["support_view_ids"], "pair reconstruction mismatch")
        else:
            p, q = first[a["question_id"]], second[b["question_id"]]
        x, u = semantic(a, p)
        y, v = semantic(b, q)
        truth = a["semantic_answer"]
        result.append(dict(group_id=r["group_id"], view_id=r["view_id"], visibility=r["visibility"],
                           pair_id=r.get("pair_id"), tiny="tiny" in slices(r), truth=truth,
                           original_id=p["question_id"], reverse_id=q["question_id"],
                           original=x, reverse=y, original_ok=x == truth, reverse_ok=y == truth,
                           semantic_flip=x != y and "invalid" not in (x, y),
                           original_margin=u, reverse_margin=v, mean_margin=(u+v)/2))
    return result


def subset_rows(rows):
    for subset in ("all", "normal", "invisible", "visible", "tiny"):
        group = [r for r in rows if subset == "all" or r["visibility"] == subset or (subset == "tiny" and r["tiny"])]
        if group:
            yield subset, group


def describe(samples, labels, draws, seed):
    data = np.asarray([list(s.values()) for s in samples], dtype=float)
    reps = bootstrap(data, labels, draws, seed)
    for i, field in enumerate(samples[0]):
        yield dict(metric=field, n=len(samples), count=None if "margin" in field else int(data[:, i].sum()),
                   value=float(data[:, i].mean()), **interval(None if reps is None else reps[:, i]))


def order_stats(rows, draws, seed):
    for subset, part in subset_rows(rows):
        items = []
        for r in part:
            a, b = r["original_ok"], r["reverse_ok"]
            items.append(dict(original_ok=a, reverse_ok=b, both_ok=a and b, both_wrong=not a and not b,
                              rescued=not a and b, lost=a and not b, semantic_flip=r["semantic_flip"],
                              original_invalid=r["original"] == "invalid", reverse_invalid=r["reverse"] == "invalid",
                              original_yes=r["original"] == "Yes", reverse_yes=r["reverse"] == "Yes",
                              original_margin=r["original_margin"], reverse_margin=r["reverse_margin"],
                              mean_margin=r["mean_margin"],
                              abs_margin_shift=abs(r["original_margin"]-r["reverse_margin"])))
        for stats in describe(items, [r["group_id"] for r in part], draws, seed):
            yield dict(subset=subset, **stats)


def matched_stats(rows, draws, seed):
    pairs = defaultdict(list)
    for r in rows:
        check(r["pair_id"], "missing pair ID")
        pairs[r["pair_id"]].append(r)
    groups = defaultdict(dict)
    for pid, items in pairs.items():
        check(len(items) == 2 and {r["truth"] for r in items} == {"Yes", "No"}, "invalid matched pair")
        pos, neg = sorted(items, key=lambda x: x["truth"], reverse=True)
        values = {}
        for mode in ORDERS:
            if mode != "mean":
                values[mode+"_both_ok"] = pos[mode+"_ok"] and neg[mode+"_ok"]
                values[mode+"_miss"] = not pos[mode+"_ok"]
                values[mode+"_false_alarm"] = neg[mode] == "Yes"
            diff = pos[mode+"_margin"] - neg[mode+"_margin"]
            values[mode+"_margin_gap"] = diff
            values[mode+"_rank_win"] = diff > 0
            values[mode+"_rank_tie"] = diff == 0
        values["four_ok"] = values["original_both_ok"] and values["reverse_both_ok"]
        values["either_flip"] = pos["semantic_flip"] or neg["semantic_flip"]
        for name in ["all", neg["visibility"]] + (["tiny"] if pos["tiny"] else []):
            groups[name][pid] = values
    for subset, items in groups.items():
        for stats in describe(list(items.values()), list(items), draws, seed):
            yield dict(subset=subset, **stats)


def auc_table(rows, draws, seed):
    for negative in ("normal", "invisible", "both"):
        part = [r for r in rows if negative == "both" or r["visibility"] in ("visible", negative)]
        labels = [r["truth"] == "Yes" for r in part]
        if not 0 < sum(labels) < len(labels):
            continue
        values = [[r[m+"_margin"] for m in ORDERS] for r in part]
        means, reps = auc_replicates(values, labels, [r["group_id"] for r in part], draws, seed)
        for i, mode in enumerate(ORDERS):
            yield dict(mode=mode, negative=negative, n_pos=sum(labels), n_neg=len(labels)-sum(labels),
                       auroc=means[i], **interval(None if reps is None else reps[:, i]))


def threshold_table(rows, cal, draws, seed, sensitivity=False):
    check(not cal or (len(cal) == 480 and all(r["visibility"] == "normal" for r in cal)
                      and len({r["group_id"] for r in cal}) == 480 and
                      {r["group_id"] for r in rows}.isdisjoint(r["group_id"] for r in cal)),
          "calibration must contain 480 independent normal objects")
    for mode in ORDERS:
        key = mode + "_margin"
        settings = [("zero", 0., len(cal))]
        if cal:
            for size in ([480, 240] if sensitivity else [480]):
                ordered = sorted(r[key] for r in cal[:size])
                for pct in (5, 10):
                    settings.append((str(pct)+"%", ordered[size*(100-pct)//100-1], size))
        for target, threshold, size in settings:
            record = dict(mode=mode, target=target, threshold=threshold, cal_n=size,
                          cal_alarms=sum(r[key] > threshold for r in cal[:size]) if cal else None)
            record["cal_fpr"] = record["cal_alarms"]/size if size else None
            for subset, group in subset_rows(rows):
                if subset == "all":
                    continue
                alarms = np.asarray([[r[key] > threshold] for r in group], dtype=float)
                reps = bootstrap(alarms, [r["group_id"] for r in group], draws, seed)
                suffix = "_recall" if subset in ("visible", "tiny") else "_fpr"
                record[subset + "_n"] = len(group)
                record[subset + "_alarms"] = int(alarms.sum())
                record[subset + suffix] = float(alarms.mean())
                for side, value in interval(reps).items():
                    record[subset + "_" + side] = value
            yield record


def score_arm(arm, dev, panels, pred, draws, seed, sensitivity):
    """No synthetic question IDs. Projections keep the exact source IDs on both orders."""
    def orders(prefix):
        return aligned(panels[prefix], panels[prefix+"_rev"], pred[prefix], pred[prefix+"_rev"])

    rows = orders(dev)
    pair_name = dev + "_pair"
    pair = panels[pair_name]
    by_id = {r["view_id"]: r for r in pair}
    for row in pair:
        mate = by_id[row["mate_view_id"]]
        check(row["pair_id"] == mate["pair_id"] and row["group_id"] != mate["group_id"]
              and row["support_view_ids"] == mate["support_view_ids"]
              and row["questions"]["vis"]["prompt"] == mate["questions"]["vis"]["prompt"],
              "paired images must have identical prompts and supports")
    observed = pair_name in pred or pair_name+"_rev" in pred
    index = {(r["view_id"], r["questions"]["vis"]["prompt"]): pred[name][r["questions"]["vis"]["question_id"]]
             for name in (dev, dev+"_rev") for r in panels[name]}
    mapped = aligned(pair, panels[pair_name+"_rev"], index, None, reuse=True)
    matches = orders(pair_name) if observed else mapped
    for match, source in zip(matches, mapped):
        for order in ORDERS[:2]:
            match[order+"_repeat_diff"] = match[order] != source[order] if observed else None
            key = order+"_margin"
            match[key+"_repeat_gap"] = match[key] - source[key] if observed else None
    cal = orders("cal") if "cal" in pred or "cal_rev" in pred else []
    pair_source = "direct" if observed else "reused"
    thresholds = list(threshold_table(rows, cal, draws, seed, sensitivity))
    for r in rows + cal:
        for order in ORDERS[:2]:
            r[order+"_repeat_diff"] = None
            r[order+"_margin_repeat_gap"] = None
    for r in rows + cal + matches:
        for point in thresholds:
            mode = point["mode"]
            target = point["target"].rstrip("%")
            flag = f"{mode}_{target}_error"
            if point["target"] == "zero" or point["cal_n"] == 480:
                r[flag] = (r[mode+"_margin"] > point["threshold"]) != (r["truth"] == "Yes")
    result = dict(order=order_stats(rows, draws, seed), pairs=matched_stats(matches, draws, seed),
                  auroc=auc_table(rows, draws, seed), thresholds=thresholds,
                  errors=(dict(panel=name, **r) for name, group in ((dev, rows), (pair_name, matches), ("cal", cal))
                          for r in group))
    return {k: [dict(arm=arm, dev=dev, pair_source=pair_source, **entry) for entry in table]
            for k, table in result.items()}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--dev", choices=("dev1", "dev2"), required=True)
    cli.add_argument("--runs", type=Path, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--arm", action="append", default=[])
    cli.add_argument("--shot", type=int, choices=(1, 2), default=1)
    cli.add_argument("--bootstrap", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=20261228)
    cli.add_argument("--sensitivity-240", action="store_true")
    args = cli.parse_args(argv)
    check(args.seed >= 0 and args.bootstrap >= 0, "bootstrap settings")
    names = {args.dev+s for s in ("", "_rev", "_pair", "_pair_rev")}
    configs = [read(d / "config.json") for d in args.runs]
    for c in configs:
        names.update(Path(p).stem for p in c["manifests"])
    check(names <= LOCK.keys(), "unknown manifest")
    check(not args.sensitivity_240 or {"cal", "cal_rev"} <= names, "sensitivity needs both calibration orders")
    available = {c["adapter"]+"/"+route for c in configs for route in c["routes"]}
    selected = set(args.arm) or available
    check(selected <= available and len(args.arm) == len(set(args.arm)), "arm missing or repeated")
    files = []
    panels = load_panels(args.root, names, args.shot, files)
    locks = defaultdict(dict)
    predictions = defaultdict(lambda: defaultdict(dict))
    runs = [run_predictions(d, panels, args.shot, selected, locks, predictions, files) for d in args.runs]
    outputs = defaultdict(list)
    metadata = []
    for arm in sorted(selected):
        pred = predictions[arm]
        required = {args.dev, args.dev+"_rev"}
        if "cal" in names or "cal_rev" in names:
            required.update(("cal", "cal_rev"))
        if args.dev+"_pair" in pred or args.dev+"_pair_rev" in pred:
            required.update((args.dev+"_pair", args.dev+"_pair_rev"))
        for name in required:
            check(name in pred and name in panels and len(pred[name]) == len(panels[name]),
                  f"{arm} missing predictions for {name}")
        tables = score_arm(arm, args.dev, panels, pred, args.bootstrap, args.seed, args.sensitivity_240)
        for key, table in tables.items():
            outputs[key].extend(table)
        metadata.append(dict(arm=arm, adapter=arm.split("/")[0], route=arm.split("/", 1)[1], greedy_conflicts=0,
                             lengths=locks["budget"][arm], weights=locks["model"][arm]["weights"]))
    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, table in outputs.items():
        path = args.out / (name+".csv")
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        hashes[path.name] = digest(path)
    scorer = {f: digest(Path(__file__).with_name(f))
              for f in ("control_score.py", "score_compare.py", "score.py", "score_io.py")}
    summary = dict(panel=dict(name=args.dev, groups=len(panels[args.dev]), shot=args.shot),
                   arms=metadata, runs=runs, files=files, scorer=scorer, outputs=hashes,
                   batches=sorted({b for r in runs for b in r["batches"]}), bootstrap=args.bootstrap,
                   seed=args.seed, python=sys.version, numpy=np.__version__,
                   command=[sys.executable, "-m", "lt.control_score", *(sys.argv[1:] if argv is None else argv)])
    with (args.out / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(panel=summary["panel"], arms=sorted(selected), batches=summary["batches"])))


if __name__ == "__main__":
    main()
