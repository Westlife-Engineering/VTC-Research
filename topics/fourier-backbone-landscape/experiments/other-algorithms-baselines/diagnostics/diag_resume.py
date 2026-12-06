"""Remaining-document inputs after an interrupted diagnostics run (CPU only).

Usage: diag_resume.py <unit> <attempt> [<attempt> ...] [--parts K] [--dry-run]

``--parts K`` splits the remaining documents into up to K contiguous groups of about equal size, one
input directory per group, so that several jobs can run them side by side.

Reads the trace rows the attempts finished, finds the documents of the formal plan that lack a row
(the intervention pass and, for replay documents, the replay pass) and writes a smaller task input
holding only those documents: ``diag-inputs/<unit>/resume-<n>/`` with the parquet, the task file, the
scorer link and ``plan.json`` under ``diag-inputs/resume/<unit>/``. Every planned document keeps its id in the
frozen plan as ``origin``;
every other column of a kept row is unchanged, so a rebuilt document equals the original apart from
its id (the entry also asserts each prompt, pixel and source digest against the archive at run time).
"""

import json
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import diag_common as common

# unit -> (arm or scienceqa, mode); a control unit re-runs the original method in the ``continuous`` pass
UNITS = {"refcoco-cdpruner": ("cdpruner", "sparse"), "refcoco-visionzip": ("visionzip", "rpme"),
         "scienceqa-crop": ("scienceqa", "crop"),
         "refcoco-cdpruner-control": ("cdpruner", "control"), "refcoco-cdpruner-rpme": ("cdpruner", "rpme"),
         "refcoco-visionzip-control": ("visionzip", "control"), "refcoco-visionzip-clip": ("visionzip", "clip"),
         "scienceqa-pad": ("scienceqa", "control"), "scienceqa-crop-eager": ("scienceqa", "crop"),
         "scienceqa-pad-eager": ("scienceqa", "control"), "scienceqa-crop-recheck": ("scienceqa", "crop"),
         "refcoco-cdpruner-sparse-recheck": ("cdpruner", "sparse"),
         "refcoco-visionzip-rpme-recheck": ("visionzip", "rpme"), "refcoco-cdpruner-clip": ("cdpruner", "clip"),
         "refcoco-visionzip-sparse": ("visionzip", "sparse"),
         "refcoco-cdpruner-shuffle": ("cdpruner", "shuffle"), "refcoco-visionzip-shuffle": ("visionzip", "shuffle"),
         "refcoco-cdpruner-spread": ("cdpruner", "spread"), "refcoco-visionzip-spread": ("visionzip", "spread"),
         "refcoco-cdpruner-uniform": ("cdpruner", "uniform"), "refcoco-visionzip-uniform": ("visionzip", "uniform"),
         "refcoco-cdpruner-gap": ("cdpruner", "gap"), "refcoco-cdpruner-tail": ("cdpruner", "tail"),
         "refcoco-visionzip-gap": ("visionzip", "gap"), "refcoco-visionzip-tail": ("visionzip", "tail"),
         "refcoco-visionzip-anchors": ("visionzip", "anchors")}


def finished(attempts):
    """(pass, id in the frozen plan) -> raw answer, for every complete trace row of the attempts."""
    done = {}
    for path in attempts:
        path = Path(path)
        done_json = json.loads((path / "done.json").read_text())
        docs = json.loads(Path(done_json["plan"]).read_text())["docs"]
        file = path / "diag-trace.jsonl"
        for line in file.read_text(encoding="utf-8").split("\n") if file.exists() else []:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # the truncated last line of an interrupted run
                if done_json["state"] == "passed":
                    raise
                continue
            j = int(docs[str(row["subset_doc"])].get("origin", row["subset_doc"]))
            if int(row.get("origin", row["subset_doc"])) != j:
                raise ValueError(f"{path.name}: document {row['subset_doc']} carries a foreign id")
            slot = (row["pass_name"], j)
            if slot in done and done[slot] != row["raw_text"]:
                raise ValueError(f"Expression {j} {slot[0]}: different answers in repeated rows")
            done[slot] = row["raw_text"]
    return done


def formal(inputs, name):
    path, text = inputs / name, (inputs / name).read_text()
    plan = json.loads(text)
    return plan, dict(path=str(path), sha256=common.digest(path))


def groups_of(order, sizes, parts):
    """Up to `parts` contiguous groups of about equal size, in the given order."""
    total = sum(sizes)
    if not total:
        return []
    target = -(-total // min(parts, total))
    groups, current, size = [], [], 0
    for item, n in zip(order, sizes):
        if current and size + n > target and len(groups) < parts - 1:
            groups.append(current)
            current, size = [], 0
        current.append(item)
        size += n
    return groups + [current]


def refcoco(arm, attempts, parts, mode):
    inputs = common.INPUTS / "refcoco"
    formal_plan, formal_file = formal(inputs, f"plan-{arm}.json")
    expressions = json.loads((common.RECORDS / "refcoco-sample.json").read_text())["expressions"]
    done = finished(attempts)
    new = "continuous" if mode == "control" else mode
    left = [j for j in range(len(expressions)) if (new, j) not in done]
    missing = set(left)
    replay = set() if mode == "control" else {
        j for j in left if formal_plan["docs"][str(j)]["replay"] and ("continuous", j) not in done}
    table = pq.read_table(inputs / "subset.parquet")
    source = table.to_pylist()
    reduced, origin, start = {}, {}, 0
    for index, row in enumerate(source):  # the task explodes each image into one document per expression
        ids = list(range(start, start + len(row["answer"])))
        start += len(row["answer"])
        for k, j in enumerate(ids):
            e = expressions[j]
            if (e["expression"] != row["answer"][k] or str(e["ann_id"]) != row["question_id"]
                    or Path(row["image"]["path"]).name != e["image"]):
                raise ValueError(f"Frozen expression {j} does not match the subset row order")
            if j in missing:
                reduced.setdefault(index, []).append((k, j))
    if start != len(expressions):
        raise ValueError("The subset rows do not hold every frozen expression")
    order = sorted(reduced)
    groups = groups_of(order, [len(reduced[i]) for i in order], parts)
    built = []
    for n, group in enumerate(groups, 1):
        rows, docs, kept = [], {}, []
        for index in group:
            row, here = source[index], reduced[index]
            kept.append(index)
            rows.append(dict(row, answer=[row["answer"][k] for k, _ in here]))
            for k, j in here:
                docs[str(len(docs))] = dict(formal_plan["docs"][str(j)], origin=j, replay=j in replay)
        built.append(dict(
            inputs=inputs, table=pa.Table.from_pylist(rows, schema=table.schema), source=source, kept=kept,
            reduced={i: [source[i]["answer"][k] for k, _ in reduced[i]] for i in kept},
            task_yaml=inputs / "task.yaml", links=["utils_rec.py"], formal_file=formal_file,
            plan=dict(formal_plan, mode=mode, docs=docs, resume=dict(
                formal_plan=formal_file, sources=[str(Path(a)) for a in attempts], part=f"{n}/{len(groups)}",
                remaining_expressions=len(left), replay_expressions=sorted(replay))),
            summary=dict(part=f"{n}/{len(groups)}", finished_expressions=len(expressions) - len(left),
                         remaining_expressions=len(left), replay_expressions=len(replay), expressions=len(docs),
                         replay_here=sum(d["replay"] for d in docs.values()), parquet_rows=len(rows))))
    return built


def scienceqa(attempts, parts, mode):
    inputs = common.INPUTS / "scienceqa"
    formal_plan, formal_file = formal(inputs, "plan.json")
    run_ids = [j for j, _ in json.loads((common.RECORDS / "scienceqa-prep.json").read_text())["run_ids"]]
    done = finished(attempts)
    new = "continuous" if mode == "control" else "crop"
    left = [j for j in sorted(run_ids) if (new, j) not in done]
    table = pq.read_table(inputs / "subset.parquet")
    if table.num_rows != len(run_ids):
        raise ValueError("The subset rows do not match the prepared run documents")
    source = table.to_pylist()
    groups = groups_of(left, [1] * len(left), parts)
    built = []
    for n, group in enumerate(groups, 1):
        docs = {str(i): dict(formal_plan["docs"][str(j)], origin=j) for i, j in enumerate(group)}
        built.append(dict(
            inputs=inputs, table=pa.Table.from_pylist([source[j] for j in group], schema=table.schema),
            source=source, kept=group, reduced={}, task_yaml=inputs / "task.yaml", links=["utils.py"],
            formal_file=formal_file,
            plan=dict(formal_plan, mode=mode, docs=docs, resume=dict(
                formal_plan=formal_file, sources=[str(Path(a)) for a in attempts], part=f"{n}/{len(groups)}",
                remaining_documents=len(left))),
            summary=dict(part=f"{n}/{len(groups)}", finished_documents=len(run_ids) - len(left),
                         remaining_documents=len(left), documents=len(docs))))
    return built


def build(unit, attempts, parts=1):
    """Remaining-document inputs of a unit, one per part, after the finished rows of the attempts."""
    arm, mode = UNITS[unit]
    if arm == "scienceqa":
        return scienceqa(attempts, parts, mode)
    return refcoco(arm, attempts, parts, mode)


def round_trip(built):
    """Kept rows are the source rows with only the expression list reduced; parquet changes nothing."""
    if built["table"].num_rows != len(built["kept"]):
        raise ValueError("The rebuilt table does not hold one row per kept row")
    for row, index in zip(built["table"].to_pylist(), built["kept"]):
        full = built["source"][index]
        if index not in built["reduced"]:
            if row != full:
                raise ValueError(f"Rebuilt row {index} differs from the subset row")
            continue
        wanted = built["reduced"][index]
        if ({k: v for k, v in row.items() if k != "answer"} != {k: v for k, v in full.items() if k != "answer"}
                or row["answer"] != wanted or [a for a in full["answer"] if a in set(wanted)] != wanted):
            raise ValueError(f"Rebuilt image row {index} is not a reduction of the subset row")
    buffer = pa.BufferOutputStream()
    pq.write_table(built["table"], buffer)
    reread = pq.read_table(pa.BufferReader(buffer.getvalue()))
    if (reread.to_pylist() != built["table"].to_pylist()
            or not reread.schema.equals(built["table"].schema, check_metadata=True)):
        raise ValueError("The parquet round trip changed the documents")


def write(unit, built):
    # Resume inputs live outside every include path: lmms-eval indexes nested task files as well.
    root = common.INPUTS / "resume" / unit
    n = 1
    while (root / f"resume-{n}").exists():
        n += 1
    dest = root / f"resume-{n}"
    dest.mkdir(parents=True)
    parquet, yaml, plan_file = dest / "subset.parquet", dest / "task.yaml", dest / "plan.json"
    pq.write_table(built["table"], parquet)
    if pq.read_table(parquet).to_pylist() != built["table"].to_pylist():
        raise ValueError("The written parquet differs from the planned documents")
    text = built["task_yaml"].read_text()
    old = str(built["inputs"] / "subset.parquet")
    if text.count(old) != 1:
        raise ValueError("Unexpected task file")
    yaml.write_text(text.replace(old, str(parquet)))
    for name in built["links"]:
        (dest / name).symlink_to((built["inputs"] / name).resolve())
    plan_file.write_text(json.dumps(built["plan"], ensure_ascii=False, indent=1) + "\n")
    record = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), unit=unit, summary=built["summary"],
                  resume=built["plan"]["resume"],
                  files=dict(parquet=str(parquet), parquet_sha256=common.digest(parquet), task_yaml=str(yaml),
                             task_yaml_sha256=common.digest(yaml), plan=str(plan_file),
                             plan_sha256=common.digest(plan_file)),
                  source=dict(task_yaml=str(built["task_yaml"]), task_yaml_sha256=common.digest(built["task_yaml"]),
                              subset_sha256=common.digest(built["inputs"] / "subset.parquet")))
    (dest / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    return dest, record


def main(argv):
    if len(argv) < 2 or argv[0] not in UNITS:
        raise SystemExit(__doc__)
    dry = "--dry-run" in argv
    parts = int(argv[argv.index("--parts") + 1]) if "--parts" in argv else 1
    unit = argv[0]
    attempts = [a for i, a in enumerate(argv[1:]) if not a.startswith("--") and argv[i] != "--parts"]
    for built in build(unit, attempts, parts):
        round_trip(built)
    if dry:
        print(json.dumps(dict(dry_run=True, parts=len(build(unit, attempts, parts)),
                              summaries=[b["summary"] for b in build(unit, attempts, parts)]), indent=1))
        return 0
    written = [write(unit, built) for built in build(unit, attempts, parts)]
    print(json.dumps([dict(directory=str(d), summary=r["summary"]) for d, r in written], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
