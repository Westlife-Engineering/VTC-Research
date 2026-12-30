"""Verify native order shards on CPU, including original cells, BF16 rows and physical M-RoPE."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import tarfile
from pathlib import Path
from statistics import mean, median

import torch

from . import inc_order as order, scoring
from .cohort import Sample, view_key
from .config import EXP, digest
from .inc_order import MODES, arm, require
from .runlog import tensor_digest, write_json


def positions(sent, length):
    """Rebuild the Qwen two-image template positions from scratch for the pinned prompt.

    The original slots are [15,591) and [593,1169). A 24x24 visual grid
    advances M-RoPE by 24, followed by two boundary markers between grids.
    """
    def text(start, count):
        return torch.arange(start, start + count).repeat(3, 1)

    def visual(start, cells):
        return start + torch.stack([torch.zeros_like(cells), cells // 24, cells % 24])

    anchors = torch.arange(576).view(24, 24)[::6, ::6].reshape(-1)
    return torch.cat([text(0, 15), visual(15, anchors), text(39, 2),
                      visual(41, sent), text(65, length - 105)], dim=1)[:, None, :]


def validate_answer(row, q):
    answer, scores = row["answer"], row["scores"]
    expected = {"Yes", "No"} if q["kind"] == "binary" else set(q["options"])
    ordered = sorted(scores.values(), reverse=True)
    margin = scores["Yes"]-scores["No"] if q["kind"] == "binary" else ordered[0]-ordered[1]
    require(scores.keys() == expected and all(math.isfinite(x) for x in ordered)
            and abs(sum(math.exp(x) for x in ordered)-1) < 1e-5 and row["margin"] == margin
            and 0 < len(answer["ids"]) == answer["steps"] <= q["max_new_tokens"]
            and answer["first_token"] == answer["ids"][0] and answer["decode_ok"]
            and (answer["library_token"] == answer["first_token"] or answer["bf16_tie"]), "scores or decode")


def validate_group(rows, parent, q, selector, checksum, support, cache):
    """One complete set of five answers for an immutable parent question."""
    require(set(rows) == set(MODES), "missing modes")
    source, sha, data = cache
    sel0 = rows["raster"]["selection"]
    old = parent["selection"]
    ranks = data["dev"][order.TAPS.index(int(selector[1:]))].float().tolist()
    ranking = sorted(range(576), key=lambda i: (-ranks[i], i))[:72]
    require(ranking == old["order"] and sorted(ranking) == old["query_cells"], "parent ranking")
    cells = torch.tensor(sorted(ranking))
    require(order.inc_native.same(rows["raster"], parent), "raster answer differs")
    require(parent["input"]["query_index"] == (cells + 593).tolist(), "unexpected template offset")
    permutations = order.permutations(ranking, checksum)
    for mode, row in rows.items():
        sel = row["selection"]
        name = arm(selector, mode)
        perm = permutations[mode]
        sent = cells[perm]
        pos = positions(sent, row["input"]["length"])
        require(row["test"] == "inc-order" and row["status"] == "passed" and row["arm"] == name
                and row["support"] == "R1" and row["variant"] == "base" and row["asked_id"] == q["question_id"]
                and row["key"] == [name, "base", q["question_id"]]
                and row["body_sha256"] == hashlib.sha256(q["body"].encode()).hexdigest()
                and all(row[key] == q[key] for key in ("question_id", "view_id", "pair_id", "kind", "role",
                    "camera", "product", "truth_letter", "truth_semantic", "defect_code", "area_bin", "small_batch")),
                "answer identity")
        require(row["input"] == dict(parent["input"], query_index=(sent + 593).tolist())
                and sel["source_record_key"] == parent["key"]
                and sel["order_mode"] == mode and sel["order"] == ranking and sel["query_mode"] == selector
                and sel["query_cells"] == cells.tolist() and sel["permutation"] == perm
                and sel["sent_cells"] == sent.tolist() and sel["moved"] == sum(i != j for i, j in enumerate(perm))
                and sel["ref_mode"] == "pool" and sel["ref_anchors"] == old["ref_anchors"]
                and sel["support"] == "R1" and sel["support_view_id"] == support == data["support_view_id"]
                and sel["source_hash"] == sha and sel["source"] == str(source)
                and data["view_id"] == q["view_id"] and data["support"] == "R1"
                and tuple(data["taps"]) == order.TAPS, "wrong selector, provenance or permutation")
        require(sel["row_hashes"] == [sel0["row_hashes"][0], tensor_digest(torch.tensor(old["ref_anchors"])),
                                      tensor_digest(data["z"][sent]), tensor_digest(sent)]
                and sel["query_positions"] == pos[:, 0, 33:105].tolist()
                and sel["pos_sha256"] == tensor_digest(pos) and sel["template_sha256"] == sel0["template_sha256"],
                "row values or M-RoPE changed")
        if mode == "raster":
            require((row["replay"] and "reused_from" not in row) or
                    (not row["replay"] and row["reused_from"] == parent["arm"] and row["seconds"] == 0.),
                    "bad raster replay")
        else:
            require(not row["replay"] and "reused_from" not in row, "unexpected reuse")
        validate_answer(row, q)


def effects(values):
    """Compute the direction contrast of the two stable partitions for one paired score."""
    top = values["top-first"] - values["top-last"]
    random = values["random-first"] - values["random-last"]
    return dict(top=top, random=random, top_minus_random=top-random,
                top_first_minus_raster=values["top-first"]-values["raster"],
                top_last_minus_raster=values["top-last"]-values["raster"])


def describe(xs):
    return dict(n=len(xs), mean=mean(xs), median=median(xs), positive=sum(x > 0 for x in xs),
                negative=sum(x < 0 for x in xs), zero=xs.count(0))


def paired(records, pairs, cohorts):
    values = {(r["pair_id"], r["role"], r["selection"]["order_mode"]): r["margin"]
              for r in records if r["kind"] == "binary"}
    by_group = defaultdict(list)
    cases = []
    for pair in pairs:
        pid = pair["pair_id"]
        d, c = {}, {}
        for mode in MODES:
            n, v = [values[pid, s, mode] for s in ("normal", "visible")]
            d[mode], c[mode] = v-n, (v+n)/2
        block = dict(D=effects(d), C=effects(c))
        area = pair["visible"]["area_bin"]
        for group in ["all", area, "product/"+pair["product"], *[k for k, ids in cohorts.items() if pid in ids]]:
            by_group[group].append(block)
        cases.append(dict(pair_id=pid, product=pair["product"], camera=pair["camera"], area=area,
                          D=d, C=c, effects=block))
    summaries = {g: {key: {label: describe([x[key][label] for x in blocks]) for label in blocks[0][key]}
                     for key in ("D", "C")} for g, blocks in by_group.items()}
    return dict(cases=cases, groups=summaries,
                correct_order={k: sum(case["D"][k] > 0 for case in cases) for k in MODES})


def summaries(rows, sample, pairs, selector, kinds):
    names = [arm(selector, mode) for mode in MODES]
    questions = {q["question_id"]: dict(q, tiny=q["area_bin"] == "tiny") for q in sample.questions}
    flat = scoring.flatten(rows, questions, reading="first-token")
    result = dict(tables=scoring.table(flat, names), changes={ref: [x for name in names for x in scoring.flips(flat, name, ref)]
                  for ref in (names[0], names[2], names[4])}, ties=sum(r["answer"]["bf16_tie"] for r in rows),
                  library_changes=sum(r["answer"]["first_token"] != r["answer"]["library_token"] for r in rows),
                  unchanged_orders={name: sum(r["arm"] == name and r["selection"]["moved"] == 0 for r in rows)
                                    for name in names})
    for entries in result["changes"].values():
        require(sum(row["n"] for row in entries)==len(flat)
                and all(not row["unpaired"] for row in entries), "empty or incomplete transition table")
    if {"type", "location"} <= set(kinds):
        result["both_correct"] = {}
        for name in names:
            both = scoring.both_correct(flat, name)
            result["both_correct"][name] = dict(n=len(both), both=sum(r["both"] for r in both))
    if "binary" in kinds:
        binary = [r for r in rows if r["kind"] == "binary"]
        result["binary"] = paired(binary, pairs, sample.manifest["cohorts"])
        library = [dict(r, answer=dict(r["answer"], first_token=r["answer"]["library_token"])) for r in binary]
        result["readings"] = {reading: scoring.table(scoring.flatten(library if reading == "library" else binary,
                              questions, "first-token" if reading == "library" else reading), names)
                              for reading in (*scoring.READINGS, "library")}
    return result


def archived_wave(path, source):
    """Authenticate the archive against the queue without importing or unpacking old code."""
    path = path.resolve(strict=True)
    stage = path.parent.name
    run = path.parents[2]
    require(path == run / "provenance" / stage / "source.json", "unexpected snapshot location")
    queue_path = run / "config" / (stage + ".queue.json")
    initial = json.loads((run / "provenance/initial.json").read_bytes())
    queue = json.loads(queue_path.read_bytes())
    index = json.loads(path.read_bytes())
    archive = path.with_name("source.tar.gz")
    require(initial["run"] == queue["run"] == str(run) and initial["parent"] == str(source)
            and initial["experiment_id"] == "E002" and initial["head"] == index["head"]
            and initial["plan_sha256"] == queue["plan"] == index["files"]["PLAN.md"]
            and queue["stage"] == stage and queue["source_hash"] == digest(path)
            and index["tar_sha256"] == digest(archive), "snapshot or queue provenance differs")
    verified = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            require(member.isfile() and member.name not in verified, "non-file or repeated archive member")
            verified[member.name] = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
    require(verified == index["files"], "archive member digest mismatch")
    jobs = {job["run"]: job for job in queue["jobs"]}
    require(len(jobs) == len(queue["jobs"]), "duplicate queue shard")
    locator = dict(source_json=str(path), source_sha256=digest(path), archive_sha256=index["tar_sha256"],
                   queue=str(queue_path), queue_sha256=digest(queue_path), stage=stage)
    return verified, jobs, locator


def archived_shard(wave, root, expected, count, total, fingerprint, answer_sha):
    """Bind this selector, its actual argv, pair file, frozen data and output to one passed invocation."""
    verified, jobs, locator = wave
    root = root.resolve(strict=True)
    stage = locator["stage"]
    run = Path(locator["source_json"]).parents[2]
    pair_file = root / "pairs.json"
    job = jobs.get(str(root))
    require(job and root == run / "work" / stage / job["name"] and expected["pair_file"] == str(pair_file)
            and pair_file.resolve(strict=True) == pair_file
            and job["pairs_sha256"] == expected["pairs_sha"] == digest(pair_file) and job["n"] == count
            and job["data_sha256"] == expected["manifest"], "shard IDs, count or data differ from queue")
    prefix = ["e002.inc_order", "--source", expected["source"], "--pairs", str(pair_file)]
    flags = ["--selector", expected["selector"]]
    kinds = ["--kinds", *expected["kinds"]]
    commands = [prefix + flags + kinds, prefix + kinds + flags]
    if expected["kinds"] == ["binary"]:
        commands.append(prefix + flags)
    require(job["cmd"] in commands, "unexpected order arguments")
    logs = root / "logs"
    latest = json.loads((logs / "latest.json").read_bytes())
    attempt = latest["attempt"]
    require(attempt.isalnum(), "invalid attempt ID")
    log = logs / (attempt+".json")
    argv = ["bash", "-c", 'source "$1/env.sh"; shift; exec "$E002_PY" -B -u -m "$@"', "inc", str(EXP), *job["cmd"]]
    require(latest == json.loads(log.read_bytes()) and latest["argv"] == argv and latest["stage"] == stage
            and latest["name"] == job["name"] and latest["passed"] and latest["code"] == 0
            and latest["log"] == str(log.with_suffix(".log")), "attempt or actual argv differs from queue")
    with (logs / "timing.jsonl").open() as stream:
        events = [row for row in map(json.loads, stream) if row["pid"] == latest["pid"]
                  and latest["start"] - .002 <= row["epoch"] <= latest["end"] + .002]
    require([row["event"] for row in events] == ["start", "end"]
            and all(row["fingerprint"] == fingerprint and row["name"] == "inc-order"
                    and row["counts"]["pairs"] == count for row in events)
            and events[-1]["status"] == "passed" and events[-1]["notes"]["answers_sha"] == answer_sha
            and events[-1]["notes"]["expected"] == total, "attempt timing or answer digest mismatch")
    # inc_routes computes the GPU-side route. The CPU checker independently reconstructs its
    # ranking, values and coordinates. Other worker dependencies must still match this checker.
    historical = {k: verified["e002/"+k+".py"] for k in expected["sources"]}
    drift = sorted(k for k in historical if historical[k] != expected["sources"][k])
    require(set(drift) <= {"inc_routes"} and verified["pilot.json"] == expected["pilot"],
            "unverified change outside archived routing")
    expected = dict(expected, sources=historical)
    evidence = dict(attempt=str(log), attempt_sha256=digest(log), timing_sha256=digest(logs / "timing.jsonl"),
                    current_source_differences=drift, archived_sources=historical)
    return expected, evidence


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--selector", choices=order.SELECTORS, required=True)
    parser.add_argument("--kinds", choices=["binary", "type", "location"], nargs="+", default=["binary"])
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, help="archived provenance/<stage>/source.json for this queue")
    return parser.parse_args()


def check(args):
    source = args.source.resolve(strict=True)
    path = args.output.resolve()
    require(not path.is_relative_to(source), "cannot write inside parent")
    wave = archived_wave(args.snapshot, source) if getattr(args, "snapshot", None) else None
    if wave:
        require(not path.exists(), "archive recheck requires a new output path")
    sample = Sample(source)
    ids = order.load_ids(args.pairs, sample)
    wanted = {q["question_id"] for q in sample.questions if q["pair_id"] in ids and q["kind"] in args.kinds}
    parents = order.parent_rows(source, args.selector, wanted)
    pairs = {p["pair_id"]: p for p in sample.pairs if p["pair_id"] in ids}
    seen, files, groups = set(), {}, defaultdict(dict)
    for root in args.runs:
        info = root / "provenance/order.json"
        meta = json.loads(info.read_bytes())
        pair_path = Path(meta["pair_file"])
        subids = set(order.load_ids(pair_path, sample))
        require(subids <= pairs.keys() and not subids & seen, "foreign or duplicate pair IDs")
        seen.update(subids)
        expected = order.provenance(source, sample, pair_path, args.selector, args.kinds)
        fp = digest(info)
        output = root / "answers/order.jsonl"
        files[str(output)] = dict(answers_sha256=digest(output), provenance_sha256=fp, pairs_sha256=meta["pairs_sha"])
        if wave:
            total = len(MODES) * sum(q["pair_id"] in subids and q["kind"] in args.kinds for q in sample.questions)
            expected, evidence = archived_shard(wave, root, expected, len(subids), total, fp,
                                                files[str(output)]["answers_sha256"])
            files[str(output)]["archive_check"] = evidence
        require(meta == expected, "shard input mismatch")
        witnesses = 0
        with output.open() as f:
            for row in map(json.loads, f):
                qid, mode = row["question_id"], row["selection"]["order_mode"]
                require(qid in wanted and row["pair_id"] in subids and row["fingerprint"] == fp
                        and mode not in groups[qid], "foreign or duplicated row")
                groups[qid][mode] = row
                witnesses += int(row["replay"])
        require(witnesses == 1, "expected one raster witness per shard")
    require(seen == set(ids) and groups.keys() == wanted, "missing pair or question IDs")
    for pid in ids:
        pair = pairs[pid]
        for _, item in sample.sides(pair):
            view = item["view_id"]
            selected = [q for q in sample.questions_of(view) if q["question_id"] in wanted]
            if not selected:
                continue
            fp = source / "features/qwen" / (view_key(view)+".pt")
            cache = fp, digest(fp), torch.load(fp, map_location="cpu", weights_only=True)
            for q in selected:
                validate_group(groups[q["question_id"]], parents[q["question_id"]], q, args.selector,
                               item["resized_sha256"], pair["support"]["R1"], cache)
    rows = [groups[qid][mode] for qid in sorted(groups) for mode in MODES]
    result = summaries(rows, sample, [pairs[k] for k in ids], args.selector, args.kinds)
    report = dict(status="passed", selector=args.selector, kinds=args.kinds, files=files,
                  manifest_sha256=sample.manifest_sha256, pairs_sha256=digest(args.pairs),
                  checker_sha256=digest(__file__), pairs=len(ids), rows=len(rows), **result)
    if wave:
        report["snapshot"] = wave[2]
    write_json(path, report)
    print(json.dumps({k: report[k] for k in ("status", "pairs", "rows", "ties", "library_changes")}, indent=2))


if __name__ == "__main__":
    check(arguments())
