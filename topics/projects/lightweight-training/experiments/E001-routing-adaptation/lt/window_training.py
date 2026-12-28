"""E001: verify the training actually executed by each process, excluding inherited prefixes."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import zip_longest
import json
import math
from pathlib import Path
import sys

from .dispatch import read, new
from .fit_choice import save
from .locks import digest, ROOT
from .records import RUNS
from .score_io import check
from .supervision_ledger import fingerprint

WINDOW = "bbca82d4ee08162fb9fb1819bca3eb4d7f589778007713238ad492df7390e6e2"


def activity(update):
    """An update has a usable gradient and nonzero LR in at least one parameter group."""
    parts = list(update["groups"].values()) if "groups" in update else [update]
    check(parts and math.isfinite(update["grad"]) and update["grad"] > 0, "missing gradient")
    flags = []
    for part in parts:
        check(all(math.isfinite(part[k]) and part[k] >= 0 for k in ("grad", "lr")), "bad group")
        flags.append(part["lr"] > 0 and part["grad"] > 0)
        if "update_norm" in part:
            check(math.isfinite(part["update_norm"]) and part["update_norm"] >= 0
                  and (part["update_norm"] > 0) == flags[-1], "step movement")
    return any(flags), all(flags)


def tally(store, item, planned, step):
    check(item["step"] == step and all(item[k] == v for k, v in planned.items()),
          "actual input differs from the training stream")
    view, (ref,) = item["view_id"], item["supports"]
    qids, k, route = item["qids"], item["k"], item["route"]
    check(len(set(qids)) == len(qids) == len(item["ce"]) == len(item["lengths"]) == 3
          and all(math.isfinite(ce) and ce >= 0 for ce in item["ce"])
          and k in (16, 64) and "/OK/" in ref, "unexpected training example")
    support, query = item["slots"]
    a = fingerprint(support, "pool", 16)
    b = fingerprint(query, route, k, route == "quad")
    for name, key in dict(objects=view.rsplit("/", 1)[0], images=view,
                          ref_objects=ref.rsplit("/", 1)[0], refs=ref,
                          pairs=(view, ref), route_views=(view, ref, route, k),
                          query_inputs=(view, b), visual_inputs=(view, ref, b, a)).items():
        store[name].add(key)
    store["qids"].update(qids)
    return k


def inspect_run(r, union):
    folder = RUNS / r["run"]
    check(folder.parent == RUNS and digest(folder/"evidence.json") == r["receipt"], "receipt")
    evidence = read(folder/"evidence.json")
    for key in ("config.json", "stream.json", "updates.jsonl", "inputs.jsonl.gz"):
        check(digest(folder/key) == evidence[key]["sha256"], "changed " + key)
    config = read(folder/"config.json")
    check(config["action"] == "train" and config["label"] == r["label"]
          and config["objects_per_step"] == 8 and config["ref_k"] == [16], "configuration")
    updates = [json.loads(x) for x in (folder/"updates.jsonl").read_bytes().splitlines()]
    start, end = updates[0]["step"] - 1, updates[-1]["step"]
    stream = read(folder/"stream.json")
    check([u["step"] for u in updates] == list(range(start + 1, end + 1))
          and 0 <= start < end and len(stream) == end * 8, "missing update")
    live, full = zip(*(activity(u) for u in updates))
    measured = sum("update_norm" in u or "groups" in u for u in updates)
    data, totals = defaultdict(set), Counter()
    with gzip.open(folder/"inputs.jsonl.gz") as f:
        for i, (raw, planned) in enumerate(zip_longest(f, stream[start * 8:])):
            check(raw is not None and planned is not None, "unexpected input count")
            item = json.loads(raw)
            k = tally(data, item, planned, start + i // 8)
            totals.update(events=1, questions=3, query_tokens=3 * k, ref_tokens=48,
                          packed=sum(item["lengths"]), padded=max(item["lengths"]) * 3)
    check(totals["events"] == 8 * len(updates), "exposure")
    for name, values in data.items():
        union[name].update(values)
    return dict(run=r["run"], label=r["label"], family=r["family"], crossed=int(r["crossed"]),
                arch=config["arch"], first=start + 1, last=end, steps=len(updates),
                live_steps=sum(live), all_groups_live=sum(full), movement_logged=measured,
                live_questions=24 * sum(live), **{k:len(v) for k, v in data.items()}, **totals,
                step_s=math.fsum(u["seconds"] for u in updates), process_s=float(r["seconds"]),
                within_s=float(r["within_seconds"]), receipt=r["receipt"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    w, d = args.window, args.out
    check(d.parent == ROOT/"scores" and d.resolve() == d and not d.exists(), "new directory")
    check(digest(w/"summary.json") == WINDOW, "unverified window")
    receipt = read(w/"summary.json")
    check(digest(w/"runs.csv") == receipt["outputs"]["runs.csv"], "run register changed")
    with (w/"runs.csv").open() as f:
        jobs = [x for x in csv.DictReader(f) if x["action"] == "train"]
    check(len({r["run"] for r in jobs}) == len(jobs) == 100 and
          all(r["status"] == "passed" for r in jobs), "training population")
    out, totals = [], []
    for crossed in (0, 1):
        union = defaultdict(set)
        group = [inspect_run(r, union) for r in jobs if int(r["crossed"]) == crossed]
        check(union["objects"].isdisjoint(union["ref_objects"]), "reference overlap")
        counts = {k:sum(r[k] for r in group) for k in
                  ("steps", "live_steps", "all_groups_live", "movement_logged", "live_questions",
                   "events", "questions", "query_tokens", "ref_tokens", "packed", "padded")}
        times = {k:math.fsum(r[k] for r in group) for k in ("step_s", "process_s", "within_s")}
        totals.append(dict(crossed=crossed, jobs=len(group), **counts, **times,
                           **{k:len(v) for k,v in union.items()}))
        out.extend(group)
    d.mkdir()
    save(d, "training", out)
    save(d, "coverage", totals)
    files = {p.name:digest(p) for p in d.iterdir()}
    new(d/"summary.json", dict(command=sys.orig_argv, window=WINDOW, outputs=files,
        source=digest(Path(__file__)), fingerprint_source=digest(Path(__file__).with_name("supervision_ledger.py"))))
    print((d/"coverage.csv").read_text(), d, digest(d/"summary.json"))


if __name__ == "__main__":
    main()
