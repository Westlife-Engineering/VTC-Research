"""Re-score accepted runs with the native scorer and align anchors across rounds."""

import argparse
import json
from collections import Counter
from pathlib import Path

from common import COUNTS, METRIC, Run, aggregate, answer, close, rescore, scalar

TRACE = ("size", "source_rgb", "prompt", "mask", "pixels", "prefill")


def same_logged(task, logged, value):
    return logged == value if task == "ocrbench" else float(logged) == float(value)


def rescored(run):
    """Native score of every stored answer, checked against the logged per-item metric."""
    values, mismatch = {}, []
    for i in run.ids:
        value = rescore(run.task, i, answer(run.samples[i]))
        if not same_logged(run.task, run.samples[i][METRIC[run.task]], value):
            mismatch.append(i)
        values[i] = scalar(run.task, value)
    return values, mismatch


def movement(task, base, other, ids):
    counts = Counter()
    for i in ids:
        a, b = base[i], other[i]
        if task == "docvqa_val":
            if a == 1 and b < 1:
                counts["full_to_nonfull"] += 1
            elif a < 1 and b == 1:
                counts["nonfull_to_full"] += 1
            counts["down" if b < a else "up" if b > a else "equal"] += 1
        else:
            counts[f"{int(a == 1)}->{int(b == 1)}"] += 1
    return dict(counts)


def anchor(task, previous, fresh, old_scores, new_scores):
    ids = fresh.ids
    if not set(ids) <= set(previous.ids):
        raise ValueError("New run is not covered by the old anchor")
    fields, rows = Counter(), []
    for i in ids:
        a, b = previous.trace[i], fresh.trace[i]
        diffs = [name for name in TRACE if a[name] != b[name]]
        diffs += [new for old, new in (("vit", "tower_tokens"), ("projected", "projected_tokens"))
                  if a[old] != b[new]]
        if a["options"]["max_new_tokens"] != b["max_new_tokens"]:
            diffs.append("max_new_tokens")
        fields.update(diffs)
        row = dict(doc_id=i, input=fresh.samples[i]["input"], target=fresh.samples[i]["target"],
                   old_answer=answer(previous.samples[i]), new_answer=answer(fresh.samples[i]),
                   old_score=old_scores[i], new_score=new_scores[i], trace_diff=diffs)
        if row["old_answer"] != row["new_answer"] or row["old_score"] != row["new_score"] or diffs:
            rows.append(row)
    return dict(
        old_path=str(previous.folder), new_path=str(fresh.folder), compared=len(ids),
        same_target=sum(previous.samples[i]["target"] == fresh.samples[i]["target"] for i in ids),
        same_input_text=sum(previous.samples[i]["input"] == fresh.samples[i]["input"] for i in ids),
        same_answers=len(ids) - sum(r["old_answer"] != r["new_answer"] for r in rows),
        changed_scores=sum(r["old_score"] != r["new_score"] for r in rows),
        trace_field_mismatches=dict(fields),
        old_score=aggregate(task, [old_scores[i] for i in ids]),
        new_score=aggregate(task, [new_scores[i] for i in ids]),
        movement=movement(task, old_scores, new_scores, ids)), rows


def accepted(path):
    done = json.loads(path.read_text())
    if "state" in done:
        return done, done["state"] == "passed"
    # Fourier-round records carry no state; their attempt exit status is the acceptance.
    outcome = json.loads((Path(done["path"]) / "exit.json").read_text())
    return done, outcome.get("code") == 0 and "error" not in outcome


def load(task, items):
    runs = {}
    for item in items:
        arm, path = item.split("=", 1)
        done, ok = accepted(Path(path))
        # Fourier-round records name the arm in unit[1] rather than a dedicated field.
        recorded = done["arm"] if "arm" in done else done["unit"][1]
        if not ok or recorded != arm:
            raise ValueError(f"Unaccepted or mismatched record: {item}")
        runs[arm] = Run(task, done)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=COUNTS)
    parser.add_argument("--new", nargs="+", metavar="ARM=DONE_JSON", required=True)
    parser.add_argument("--old", nargs="*", metavar="ARM=DONE_JSON", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--strict", action="store_true")
    opts = parser.parse_args()
    task = opts.task
    new, old = load(task, opts.new), load(task, opts.old)
    report = dict(task=task, metric=METRIC[task], expected_n=COUNTS[task], arms={}, anchors={})
    values = {}

    for arm, run in new.items():
        values[arm], mismatch = rescored(run)
        score = aggregate(task, list(values[arm].values()))
        report["arms"][arm] = dict(
            n=len(run.ids), complete=run.ids == list(range(COUNTS[task])), path=str(run.folder),
            cards=run.done.get("cards"), uuids=run.done.get("uuids"), device=run.done.get("device"),
            empty_answers=sum(not answer(run.samples[i]).strip() for i in run.ids),
            correct=int(round(sum(values[arm].values()))), score=score,
            reported=run.reported[METRIC[task] + ",none"],
            logged=run.logged_score(), per_item_mismatches=mismatch, signature=run.signature(),
            stored_signature=run.done.get("paired_inputs", {}).get(task))

    base = new.get("vanilla") or next(iter(new.values()))
    report["paired"] = all(
        run.ids == base.ids and run.signature() == base.signature()
        and all(run.samples[i]["target"] == base.samples[i]["target"]
                and run.samples[i]["input"] == base.samples[i]["input"] for i in base.ids)
        for run in new.values())
    if "vanilla" in new:
        for arm in new:
            report["arms"][arm]["vs_vanilla_pp"] = 100 * (
                report["arms"][arm]["score"] - report["arms"]["vanilla"]["score"])
            report["arms"][arm]["movement_vs_vanilla"] = movement(
                task, values["vanilla"], values[arm], base.ids)

    diff_rows = []
    for arm, run in old.items():
        if arm in new:
            previous, _ = rescored(run)
            report["anchors"][arm], rows = anchor(task, run, new[arm], previous, values[arm])
            diff_rows += [dict(row, arm=arm) for row in rows]

    opts.out.mkdir(parents=True, exist_ok=True)
    (opts.out / f"{opts.label}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (opts.out / f"{opts.label}-anchor-diff.jsonl").open("w", encoding="utf-8") as stream:
        for row in diff_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def show(score):
        return f"{score * 1000:.0f}/1000" if task == "ocrbench" else f"{100 * score:.4f}%"

    print(f"{task} n={COUNTS[task]} metric={METRIC[task]} paired={report['paired']}")
    for arm, row in report["arms"].items():
        print(f"  {arm:11s} n={row['n']} correct={row['correct']} score={show(row['score'])} "
              f"vs_vanilla={row.get('vs_vanilla_pp', float('nan')):+.4f}pp empty={row['empty_answers']} "
              f"mismatch={len(row['per_item_mismatches'])} cards={row['cards']} "
              f"movement={row.get('movement_vs_vanilla')}")
    for arm, row in report["anchors"].items():
        print(f"  anchor {arm}: compared={row['compared']} same_target={row['same_target']} "
              f"same_input={row['same_input_text']} same_answers={row['same_answers']} "
              f"changed_scores={row['changed_scores']} trace_mismatch={row['trace_field_mismatches']} "
              f"old={show(row['old_score'])} new={show(row['new_score'])} "
              f"movement={row['movement']}")

    if opts.strict:
        problems = []
        if not report["paired"]:
            problems.append("inputs are not paired across arms")
        for arm, row in report["arms"].items():
            if not row["complete"]:
                problems.append(f"{arm}: incomplete coverage")
            if row["per_item_mismatches"]:
                problems.append(f"{arm}: {len(row['per_item_mismatches'])} per-item score mismatches")
            if not (close(row["score"], row["reported"]) and close(row["score"], row["logged"])):
                problems.append(f"{arm}: rescored, reported and logged scores differ")
        if problems:
            raise SystemExit("FAILED: " + "; ".join(problems))
        print("STRICT ACCEPTANCE PASSED")


if __name__ == "__main__":
    main()
