"""Development-only paired answer and grid sensitivity to training epoch."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ivt.estimates import cluster_counts, csv_write
from ivt.spec import put, read, sha
from .effects_reads import PREFIX, RULES, read_result, replay_changes, require
from .panel import replay_flags
from .editplan import _visible_regions

FULL = ("full", 0, 1)
HISTORY = {"pointwise": 7, "local": 7, "global": 9}
ARMS = (FULL,) + tuple((head, epoch, divisor) for head, best in HISTORY.items()
                       for epoch in (4, best, 20, 140) for divisor in (3, 8))
DRAWS = 2000
SEED = 42


def contrasts():
    for arm in ARMS[1:]:
        yield "full", FULL, arm
    for head, d in product(HISTORY, (3, 8)):
        for name, before, after in (("late", 20, 140), ("e20", 4, 20), ("e140", 4, 140),
                                    ("recall", 4, HISTORY[head])):
            yield name, (head, before, d), (head, after, d)
        if head != "pointwise":
            yield "head", ("pointwise", 4, d), (head, 4, d)


def label(name, a, b):
    return dict(contrast=name, head=b[0], k=576 // b[2], ref_head=a[0],
                ref_k=576 // a[2], ref_epoch=a[1], epoch=b[1])


def exact_sign(plus, minus):
    n = plus + minus
    return min(1., 2 * sum(math.comb(n, i) for i in range(min(plus, minus) + 1)) / 2**n)


def holm(rows):
    running = 0.
    for index, row in enumerate(sorted(rows, key=lambda x: x["p"])):
        running = max(running, min(1., row["p"] * (len(rows) - index)))
        row["p_holm"] = running


@lru_cache(maxsize=24)
def weights(categories):
    return cluster_counts(categories, repeats=DRAWS, seed=SEED).astype(float) / len(categories)


def describe(categories, columns):
    require(categories and all(len(x) == len(categories) for x in columns.values()), "wrong denominator")
    x = np.asarray(list(columns.values()), dtype=float).T
    require(np.isfinite(x).all(), "non-finite outcome")
    lower, upper = np.quantile(weights(tuple(categories)) @ x, (.025, .975), axis=0)
    return {name + suffix: float(value) for name, values in zip(columns, zip(x.mean(0), lower, upper))
            for suffix, value in zip(("", "_lo", "_hi"), values)}


@dataclass
class Case:
    view: str
    group: str
    category: str
    status: str
    tiny: bool
    disjoint: bool
    regions: object
    keep: dict
    questions: dict


@dataclass
class Answer:
    reading: object
    unstable: bool
    repeated: bool
    hash_changed: bool


def score_item(stim, gold, answers, replays, previous, threshold, band):
    labels = tuple(stim.labels)
    require(set(answers) == set(ARMS) and gold in labels, "wrong epoch question or missing arm")
    flags = replay_flags(list(answers.values()), labels, threshold, band)
    require(set(replays) == (set(ARMS) if flags else set()), "wrong replay coverage")
    scores, current = {}, {}
    for arm, row in answers.items():
        require(all(answers[FULL][k] == row[k] for k in PREFIX), "different prompt, input or full feature")
        selected = row["selected"]
        if arm == FULL:
            require(selected is None, "Full did not keep every row")
        else:
            require(selected == sorted(set(selected)) and 0 <= selected[0] <= selected[-1] < 576
                    and len(selected) == 576 // arm[-1], "wrong budget or grid order")
        keep = frozenset(range(576) if selected is None else selected)
        require(previous is None or keep == previous[arm], "changed selection across questions")
        current[arm] = keep
        result = read_result(row, labels, gold, selected, (24, 24), threshold, band)
        repeats = replays.get(arm, [])
        require(len(repeats) == (3 if flags else 0), "wrong repeat count")
        copies = [read_result(r, labels, gold, selected, (24, 24), threshold, band) for r in repeats]
        changed = replay_changes(result, copies, stim.kind == "binary")
        scores[arm] = Answer(result, bool(changed), bool(repeats),
                             any(r["first_hash"] != row["first_hash"] for r in repeats))
    return current, (gold, scores)


def cases(panel, views, threshold, band):
    require(not panel.sealed and len(views) == len(panel.roster) == 192, "expected development images only")
    omitted = {panel.pairs[k]["pair_id"] for k, v in panel.images.items() if v["overlaps_s0_design"]}
    require(len(omitted) == 1, "unexpected overlap with S0")
    gold = {q["question_id"]: q["answer"] for q in panel.rows("questions")}
    seen, groups, records = set(), set(), []
    for name, questions in views:
        image = panel.images[name]
        require(image["group_id"] not in groups, "duplicate physical group")
        groups.add(image["group_id"])
        visible = image["visibility"] == "visible"
        geometry = _visible_regions(panel.root, image) if visible else None
        pair = panel.pairs[name]
        keep, items = None, {}
        for qid, answers, replays in questions:
            stim = panel.questions[qid]
            require(stim in panel.by_view[name] and qid not in seen and stim.kind not in items, "duplicate/mixed task")
            seen.add(qid)
            keep, items[stim.kind] = score_item(stim, gold[qid], answers, replays, keep, threshold, band)
        records.append(Case(name, image["group_id"], image["category"], image["visibility"],
                            visible and pair["visible_area_bin"] == "tiny", pair["pair_id"] not in omitted,
                            geometry, keep, items))
    require(len(seen) == 566 and seen == set(gold), "incomplete question set")
    return sorted(records, key=lambda x: (x.category, x.group))


def subsets(records):
    for status in ("visible", "normal"):
        batch = [r for r in records if r.status == status]
        yield "all", status, batch
        yield "disjoint", status, [r for r in batch if r.disjoint]
        if status == "visible":
            yield "tiny", status, [r for r in batch if r.tiny]


def d_overlap(r, arm):
    return r.keep[arm] & r.regions.target


def grid_row(records, a, b):
    left = [r.keep[a] for r in records]
    right = [r.keep[b] for r in records]
    overlaps = [len(i & j) for i, j in zip(left, right)]
    data = dict(n=len(records), identical=sum(x == y for x, y in zip(left, right)),
                new_rows=np.mean([len(y) - n for n, y in zip(overlaps, right)]),
                jaccard=np.mean([n / len(x | y) for n, x, y in zip(overlaps, left, right)]))
    if records[0].status == "normal":
        return data
    data["same_D"] = sum(d_overlap(r, a) == d_overlap(r, b) for r in records)
    columns = {}
    for score in ("hit", "recall", "area"):
        def observed(r, arm):
            cells = d_overlap(r, arm)
            if score == "hit":
                return int(bool(cells))
            if score == "recall":
                return len(cells) / len(r.regions.target)
            return math.fsum(r.regions.coverage[k] for k in cells) / math.fsum(r.regions.coverage)
        ref, test = [np.array([observed(r, arm) for r in records]) for arm in (a, b)]
        data["ref_" + score] = ref.mean()
        data[score] = test.mean()
        columns["delta_" + score] = test - ref
    return data | describe([r.category for r in records], columns)


def task_rows(batch, kind, a, b):
    rows = [r for r in batch if kind in r.questions]
    if not rows:
        return
    pairs = [r.questions[kind] for r in rows]
    binary = kind == "binary"
    cats = [r.category for r in rows]
    stable = np.asarray([not (record[a].unstable or record[b].unstable) for _, record in pairs])
    ids = np.asarray([record[a].reading.ids != record[b].reading.ids for _, record in pairs])
    common = dict(kind=kind, n=len(rows), categories=len(set(cats)), generation_changes=int(ids.sum()),
                  stable_n=int(stable.sum()))
    if rows[0].status == "visible":
        same = np.array([d_overlap(r, a) == d_overlap(r, b) for r in rows])
        common.update(same_D=int(same.sum()), changed_ids_same_D=int((ids & same).sum()))
    for index, rule in enumerate(RULES if binary else RULES[:1]):
        # Binary transition counts describe alerts, including false positives on normal views.
        def vector(arm):
            options = [record[arm].reading.answers[index] for _, record in pairs]
            events = np.array([opt == ("Yes" if binary else gold)
                               for opt, (gold, _) in zip(options, pairs)], dtype=int)
            correct = sum(opt == gold for opt, (gold, _) in zip(options, pairs))
            return events, correct, options.count(None)
        x, prior, invalid_x = vector(a)
        y, current, invalid_y = vector(b)
        diff = y - x
        row = common | dict(rule=rule, event="alert" if binary else "correct",
                            ref_invalid=invalid_x, invalid=invalid_y, ref_correct=prior, correct=current,
                            ref_events=int(x.sum()), events=int(y.sum()), plus=int((diff == 1).sum()),
                            minus=int((diff == -1).sum()), stable_delta=diff[stable].mean() if stable.any() else None)
        values = {"delta": diff}
        if index == 0:
            def shift(field):
                return [v[b].reading.scores[field] - v[a].reading.scores[field] for _, v in pairs]
            values["margin_delta"] = shift(0)
            if binary:
                values["yes_score_delta"] = shift(1)
        yield row | describe(cats, values)


def analyze(records):
    geometry, tasks, primary, replays = [], [], [], []
    for scope, status, batch in subsets(records):
        require(batch, "empty development subset")
        for kind in ("binary", "type", "location"):
            items = [r.questions[kind][1] for r in batch if kind in r.questions]
            for arm in ARMS:
                replays.append(dict(scope=scope, visibility=status, kind=kind, head=arm[0], epoch=arm[1],
                                    k=576 // arm[2], n=len(items), repeated=sum(x[arm].repeated for x in items),
                                    unstable=sum(x[arm].unstable for x in items),
                                    first_hash_changed=sum(x[arm].hash_changed for x in items)))
        for name, a, b in contrasts():
            info = dict(scope=scope, visibility=status) | label(name, a, b)
            geometry.append(info | grid_row(batch, a, b))
            for kind in ("binary", "type", "location"):
                for row in task_rows(batch, kind, a, b):
                    record = info | row
                    tasks.append(record)
                    if (name == "late" and scope == "all" and
                            (row["rule"] == "tau" or kind != "binary" and status == "visible")):
                        record["p"] = exact_sign(row["plus"], row["minus"])
                        primary.append(record)
    require(len(primary) == 24, "missing primary contrasts")
    holm(primary)
    return {"grid": geometry, "answers": tasks, "late": primary, "replay": replays}


def verify_primary(panel, views, evidence_path, locked, threshold, band):
    """Independent main jobs used the same Full and pointwise epoch 4 for these original questions."""
    from . import receipts, runner
    from .residual import CAL_SHA, FINAL_SHA

    require(sha(evidence_path) == locked, "new or corrupt main evidence")
    source = read(evidence_path)
    require((source["scope"], source["analysis"], source["cohort"], source["calibration"], source["images"])
            == ("all", "effects", panel.sha, CAL_SHA, 192)
            and tuple(source["selectors"]) == runner.SELECTORS
            and sha(evidence_path.with_name("summary.json")) == source["effects"] == source["summary_sha256"],
            "require the complete fixed three-selector E002 design analysis")
    jobs = [r["run_id"] for r in source["jobs"]]
    evidence = []
    contrasts_by_name = {"full": FULL, **{f"s0-{d}": ("pointwise", 4, d) for d in (3, 8)}}
    counts = {k: Counter() for k in contrasts_by_name}
    seen = set()
    probe = {(v, qid): answers for v, questions in views for qid, answers, _ in questions}
    for record in receipts.collect(jobs, panel, runner.SELECTORS, threshold, band, CAL_SHA, FINAL_SHA,
                                   None, {}, evidence, panel.roster):
        plan = record["plan"]
        starts = {f"s0-{s['divisor']}": s["path_id"] for s in plan["starts"] if s["selector"] == "s0"}
        starts["full"] = "full"
        require(starts.keys() == contrasts_by_name.keys(), "missing anchor budget")
        for q in record["questions"]:
            key = (plan["view_id"], q["question_id"])
            require(key in probe and key not in seen, "mismatched main question")
            seen.add(key)
            for path, arm in contrasts_by_name.items():
                previous, actual = q["answers"][starts[path]], probe[key][arm]
                require(all(previous[k] == actual[k] for k in receipts.IDENTITY), "input or selection changed")
                counts[path]["n"] += 1
                for k in (*receipts.OUTPUT, "s", "stop"):
                    counts[path][k + "_changed"] += int(previous.get(k) != actual.get(k))
    require(evidence == source["jobs"] and len(seen) == len(probe) == 566, "launcher or roster mismatch")
    return dict(path=str(evidence_path), sha256=locked, counts=counts, compared_fields=receipts.IDENTITY)


def main():
    from . import epoch_probe, epoch_io, effects_reads, epoch_rank

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", nargs=2, action="append", metavar=("RUN_ID", "EXIT_SHA256"), required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--design-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not __debug__:
        parser.error("new output path and assertions required")
    require(set(epoch_probe.ARMS) == set(ARMS), "frozen epochs or budgets changed")
    views, evidence = epoch_probe.load_jobs(args.job)
    panel, _, threshold, band = epoch_probe.design()
    require((threshold, band) == (evidence["threshold"], evidence["band"]), "binary cut changed")
    records = cases(panel, views, threshold, band)
    anchors = verify_primary(panel, views, args.design.resolve(), args.design_sha256, threshold, band)
    tables = analyze(records)
    pair_ids = {r.view: panel.pairs[r.view]["pair_id"] for r in records}
    tables.update(epoch_rank.analyze(records, pair_ids, threshold, ARMS, list(contrasts()), repeats=DRAWS, seed=SEED))
    # Leave detailed answers, native selections and per-view identifiers in the GPU workspace.
    source = evidence["protocol"]
    report = {k: source[k] for k in ("host_sha256", "model_revision", "dataset_revision", "cohort_sha256",
                                      "training_source_sha256", "training_cache_sha256", "design_cache_sha256",
                                      "calibration_sha256", "final_sha256", "threshold", "band", "repeats")}
    report.update(schema="e002-epoch-comparison-v1", provenance="local-measurement", role="design",
                  views=len(records), groups=len({r.group for r in records}), questions=len(panel.questions),
                  job_root=str(epoch_probe.JOBS), jobs=evidence["jobs"], protocol_sha256=evidence["protocol_sha256"],
                  checkpoints=evidence["checkpoints"], bootstrap_draws=DRAWS, bootstrap_seed=SEED,
                  primary=anchors, code_sha256={Path(m).name: sha(Path(m)) for m in
                          (__file__, epoch_probe.__file__, epoch_io.__file__, effects_reads.__file__, epoch_rank.__file__)})
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp) / "epoch"
        for name, rows in tables.items():
            csv_write(folder / (name + ".csv"), rows)
        report["tables"] = {f.name: {"sha256": sha(f), "bytes": f.stat().st_size, "rows": len(tables[f.stem])}
                            for f in sorted(folder.glob("*.csv"))}
        put(folder / "evidence.json", report)
        folder.rename(args.output)
    print(sha(args.output / "evidence.json"), anchors["counts"])


if __name__ == "__main__":
    main()
