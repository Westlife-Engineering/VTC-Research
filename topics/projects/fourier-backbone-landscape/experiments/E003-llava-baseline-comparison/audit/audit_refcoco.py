"""Check RefCOCO chunk coverage, re-score natively and align with the reused Fourier anchors."""

import argparse
import hashlib
import importlib.util
import json
from math import isclose
from pathlib import Path

from audit_quality import movement
from common import DEFAULT_OUTPUT, OLD_REFCOCO, Run, answer

REC = "refcoco_val_offline_rec"
NEW_ARMS = ("mqt", "tokenpacker", "visionzip", "cdpruner")
OLD_ARMS = ("vanilla", "f144")
METRICS = ("IoU", "ACC@0.1", "ACC@0.3", "ACC@0.5", "ACC@0.7", "ACC@0.9", "Center_ACC")
TOTAL = 25080
CHUNKS = 36


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native(inputs, keys):
    """Load one pinned scorer after proving all chunk definitions are identical."""
    stamps = set()
    for key in keys:
        text = (inputs / key / "task.yaml").read_text()
        stamps.add((digest(inputs / key / "utils_rec.py"),
                    text.replace(f"/inputs/{key}/raw.parquet", "/inputs/NNN/raw.parquet")))
    if len(stamps) != 1:
        raise ValueError("Chunk task definitions or scorers differ")
    scorer_sha, task_text = next(iter(stamps))
    spec = importlib.util.spec_from_file_location("pinned_utils_rec", inputs / keys[0] / "utils_rec.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, dict(scorer_sha256=scorer_sha, task_yaml_sha256=hashlib.sha256(task_text.encode()).hexdigest())


def item_values(module, payload):
    gt, pred = payload["bbox"], payload["pred"]
    return dict(
        IoU=module.compute_iou(gt, pred),
        **{f"ACC@{t}": float(module.compute_accuracy(gt, pred, t)) for t in (0.1, 0.3, 0.5, 0.7, 0.9)},
        Center_ACC=float(module.compute_center_accuracy(gt, pred)))


def locate(roots, arm, key):
    """Accepted record of one chunk across the run roots; two accepted copies are an error."""
    found = [path for path in (root / arm / f"refcoco-{key}" / "done.json" for root in roots)
             if path.is_file()]
    if len(found) > 1:
        raise ValueError(f"Chunk {arm}/{key} is accepted in more than one run root: {found}")
    return found[0] if found else None


def check_chunk(run, module, n):
    """Rebuild every scorer payload from the raw answer and re-aggregate the chunk."""
    values, mismatch = {}, []
    for i in run.ids:
        row = run.samples[i]
        logged = {f"refcoco_{m}": row[f"refcoco_{m}"] for m in METRICS}
        payload = logged["refcoco_IoU"]
        doc = dict(answer=payload["answer"], question_id=payload["ann_id"], bbox=payload["bbox"])
        if module.refcoco_bbox_rec_process_result(doc, [answer(row)]) != logged:
            mismatch.append(i)
        values[i] = item_values(module, logged["refcoco_IoU"])
    wrong = [m for m in METRICS
             if not isclose(run.reported[f"refcoco_{m},none"],
                            sum(values[i][m] for i in run.ids) / n, abs_tol=1e-12)]
    summary = dict(
        n=len(run.ids), expected_n=n, path=str(run.folder), cards=run.done.get("cards"),
        uuids=run.done.get("uuids"), payload_mismatches=mismatch, reported_disagree=wrong,
        metrics={m: sum(values[i][m] for i in run.ids) / n for m in METRICS},
        signature=run.signature(),
        empty_answers=sum(not answer(run.samples[i]).strip() for i in run.ids),
        zero_boxes=sum(run.samples[i]["refcoco_IoU"]["pred"] == [0, 0, 0, 0] for i in run.ids))
    return summary, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, nargs="+", default=[DEFAULT_OUTPUT / "full-refcoco"])
    parser.add_argument("--old", type=Path, default=OLD_REFCOCO)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strict", action="store_true")
    opts = parser.parse_args()

    manifest = json.loads((opts.old / "inputs/manifest.json").read_text())
    counts = {x["key"]: x["n"] for x in manifest}
    if sorted(counts) != [f"{i:03d}" for i in range(CHUNKS)] or sum(counts.values()) != TOTAL:
        raise ValueError("Unexpected RefCOCO manifest")
    module, pins = native(opts.old / "inputs", sorted(counts))
    problems, missing = [], []
    report = dict(chunks=CHUNKS, total=TOTAL, pins=pins, old_root=str(opts.old),
                  roots=[str(root) for root in opts.root], arms={}, paired=None)
    values = {}

    def keep(arm, key, done):
        nonlocal problems
        run = Run(REC, done)
        summary, scores = check_chunk(run, module, counts[key])
        values[arm][key] = scores
        report["arms"][arm]["chunks"][key] = summary
        if summary["n"] != counts[key]:
            problems.append(f"{arm}/{key}: expected {counts[key]} expressions, got {summary['n']}")
        if summary["payload_mismatches"]:
            problems.append(f"{arm}/{key}: {len(summary['payload_mismatches'])} rebuilt payloads differ")
        problems += [f"{arm}/{key}: reported chunk metric differs for {m}" for m in summary["reported_disagree"]]
        return summary

    for arm in NEW_ARMS + OLD_ARMS:
        report["arms"][arm] = dict(chunks={}, cards={})
        values[arm] = {}
    for arm in NEW_ARMS:
        for key in sorted(counts):
            path = locate(opts.root, arm, key)
            if path is None:
                missing.append(f"{arm}/{key}")
                continue
            done = json.loads(path.read_text())
            if done["state"] != "passed" or done["arm"] != arm or done["chunk"] != key:
                raise ValueError(f"Unaccepted record: {path}")
            summary = keep(arm, key, done)
            logged = done["scores"][REC]["metrics"]
            for m in METRICS:
                if not isclose(summary["metrics"][m], logged[f"refcoco_{m},none"], abs_tol=1e-12):
                    problems.append(f"{arm}/{key}: done.json metric differs for {m}")
    summary_old = json.loads((opts.old / "summary.json").read_text())
    for arm in OLD_ARMS:
        for key in sorted(counts):
            parent = opts.old / arm / key
            attempt = parent / (parent / "completed").read_text().strip()
            accepted = json.loads((attempt / "accepted.json").read_text())
            outcome = json.loads((attempt / "exit.json").read_text())
            if (outcome.get("code") != 0 or "error" in outcome or accepted["arm"] != arm
                    or accepted["chunk"]["key"] != key or accepted["scorer_sha256"] != pins["scorer_sha256"]):
                raise ValueError(f"Unaccepted or re-scored anchor chunk: {attempt}")
            summary = keep(arm, key, dict(path=str(attempt), uuids=accepted["uuids"],
                                          cards=[int(x) for x in accepted["devices"]]))
            for m in METRICS:
                if not isclose(summary["metrics"][m], accepted["metrics"][f"refcoco_{m}"], abs_tol=1e-12):
                    problems.append(f"anchor {arm}/{key}: accepted.json metric differs for {m}")

    if missing:
        print(f"MISSING {len(missing)} accepted chunks: {' '.join(missing)}")
    complete = [arm for arm in report["arms"] if len(report["arms"][arm]["chunks"]) == CHUNKS]
    for arm in complete:
        blocks = report["arms"][arm]["chunks"]
        scores = {m: sum(row["n"] * row["metrics"][m] for row in blocks.values()) / TOTAL for m in METRICS}
        report["arms"][arm].update(
            n=sum(row["n"] for row in blocks.values()), scores=scores,
            empty_answers=sum(row["empty_answers"] for row in blocks.values()),
            zero_boxes=sum(row["zero_boxes"] for row in blocks.values()),
            cards_used=sorted({tuple(row["cards"] or []) for row in blocks.values()}))
        if arm in OLD_ARMS:
            report["arms"][arm]["reused"] = True
            for m in METRICS:
                if not isclose(scores[m], summary_old["metrics"][arm][f"refcoco_{m}"], abs_tol=1e-12):
                    problems.append(f"anchor {arm}: re-aggregated {m} differs from the old summary.json")
    if "vanilla" in complete:
        flat = {arm: {(key, i): rows[i]["ACC@0.5"]
                      for key, rows in values[arm].items() for i in rows} for arm in complete}
        for arm in complete:
            if arm != "vanilla":
                report["arms"][arm]["acc05_vs_vanilla"] = movement(
                    REC, flat["vanilla"], flat[arm], sorted(flat["vanilla"]))
    if len(complete) > 1:
        report["paired"] = all(
            len({json.dumps(report["arms"][arm]["chunks"][key]["signature"]) for arm in complete}) == 1
            for key in counts if all(key in report["arms"][arm]["chunks"] for arm in complete))
        if not report["paired"]:
            problems.append("chunk input signatures differ across arms")

    opts.out.mkdir(parents=True, exist_ok=True)
    (opts.out / "refcoco.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"refcoco chunks={CHUNKS} expressions_per_arm={TOTAL} paired={report['paired']}")
    for arm, row in report["arms"].items():
        if "scores" not in row:
            print(f"  {arm:11s} incomplete: {len(row['chunks'])}/36 accepted chunks")
            continue
        print(f"  {arm:11s} n={row['n']} " + " ".join(f"{m}={100 * row['scores'][m]:.4f}" for m in METRICS)
              + f" empty={row['empty_answers']} zero_boxes={row['zero_boxes']} cards={row['cards_used']}"
              + (f" acc05_vs_vanilla={row['acc05_vs_vanilla']}" if "acc05_vs_vanilla" in row else ""))
    if opts.strict:
        if missing:
            problems.append(f"{len(missing)} chunks are not accepted")
        if problems:
            raise SystemExit("FAILED: " + "; ".join(problems))
        print("STRICT ACCEPTANCE PASSED")


if __name__ == "__main__":
    main()
