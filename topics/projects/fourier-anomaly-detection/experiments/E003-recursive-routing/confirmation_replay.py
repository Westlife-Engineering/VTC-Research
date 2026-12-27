"""A only. Compare a role-preserving replay to an accepted STA03 or STA05 run."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import paired
from paired import check
from confirmation_score import compute
from timing_schedule import edge
import timing_path_more as paths


HERE = Path(__file__).resolve().parent
DOC = {"TA03": "records/TA03-screen.md", "TA05": "records/TA04.md"}
SAMPLES = ["A", "calibration", "latency_A"]
OUTPUTS = ["summary.json", "details.json", "cases.jsonl"]


def config(tag="TA03", name="DTA03c"):
    """Read only registered local configuration files. Generate TA05/STA05 first."""
    check(tag in DOC, "unknown A timing study")
    return _config(tag, name, json.loads((HERE/f"configs/S{tag}.json").read_bytes()))


def _config(tag, name, spec):
    if tag == "TA05" and name == "DTA03c":
        name = "DTA05c"
    score = "S"+tag
    base = f"configs/{score}.json"
    check(spec["name"] == score and spec["kind"] == "score-only" and spec["program"] == "paired.py"
          and spec["samples"] == SAMPLES and spec["timing"] == [tag] and spec["allow_extra"] is True
          and spec["design"] == f"configs/{score}_design.json"
          and spec["parents"] == [*spec["pred"], tag], "unexpected paired design")
    code = [base, spec["design"], f"configs/{tag}.json", "confirmation_score.py", "paired.py",
            "test_confirmation_replay.py", "timing_schedule.py", "timing_verify.py",
            "timing_path_more.py", "timing_paths.py", "cadence.py", "health.py"]
    if tag == "TA05":
        code.append("overlap_verify.py")
    return dict(name=name, kind="analysis", program="confirmation_replay.py", decision=DOC[tag],
                parents=[score, *spec["parents"]], pred=spec["pred"], timing=[tag], score=score,
                samples=SAMPLES, code=code, outputs=["summary.json"], reserve_bytes=20_000_000)


class Cases:
    """Byte-for-byte, in-order comparison without a second cases file."""
    def __init__(self, original):
        self.original = original
        self.count = 0

    def write(self, line):
        check(line.endswith("\n") and line.count("\n") == 1, "case framing")
        check(self.original.readline() == line.encode("utf-8"), f"case mismatch at {self.count+1}")
        self.count += 1
        return len(line)

    def finish(self):
        check(not self.original.read(1), "missing trailing cases")
        return self.count


def _digest(obj):
    # Same UTF-8 serialization and final LF as paired.write, including float precision.
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256((text+"\n").encode("utf-8")).hexdigest()


def _compare(summary, details, original, ignored, hashes):
    check(summary["ignored_prediction_rows"] == {}, "unexpected filtering in confirmation_score")
    check(dict(ignored) == original["ignored_prediction_rows"], "ignored prediction counts")
    # Reinstate only the separately audited counts in the original input encounter order.
    restored = dict(summary, ignored_prediction_rows=dict(ignored))
    check(_digest(restored) == hashes["summary.json"], "summary differs")
    check(_digest(details) == hashes["details.json"], "details differ")


def _records(files, evidence):
    for path in files:
        path = Path(path)
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for line in f:
                sha.update(line)
                yield json.loads(line)
        check(sha.hexdigest() == evidence[str(path.resolve())], "paired input hash drift")


def _shape(r, m):
    a = r["arm"]
    check((r["role"], r["sha256"]) == (m["role"], m["sha256"]), "quality identity mismatch")
    check(all(type(r[k]) in (float, int) and math.isfinite(r[k]) for k in ("score", "yes", "no"))
          and r["score"] == r["yes"]-r["no"], "quality readout")
    side = edge(a)//28
    k = 0 if a == "Full" or a.startswith("resize") else 192
    check(r["grid"] == [side, side] and r["n"] == side*side and r["text_rows"] == 37
          and r["k"] == (k or side*side) and len(r["order"]) == len(r["selected"]) == k
          and sorted(set(r["order"])) == r["selected"], "quality shape or order")
    if not k:
        check(r["position_hash_full"] == r["position_hash"], "changed full-row positions")
    if not m["label"] or a.startswith("resize"):
        check(r["hit"] is r["defect"] is r["coverage"] is None, "unexpected coverage")
    else:
        ids, area = m["target"]
        chosen = set(r["selected"]) if k else set(range(576))
        check(r["hit"] == len(chosen.intersection(ids)) and r["defect"] == len(ids)
              and r["coverage"] == sum(w for i, w in zip(ids, area, strict=True) if i in chosen)/sum(area),
              "coverage mismatch")
    return tuple(r[k] for k in ("visual_hash", "position_hash_full", "ids_hash", "mask_hash"))


def _predictions(inputs, arms_by_source, sources, samples, timed, ignored, check_stop, match, overlap=None):
    prompts, same = {}, {}
    for source, stream in inputs:
        allowed = arms_by_source[source]
        seen = {a: set() for a in allowed}
        for j, row in enumerate(stream):
            if not j % 4096:
                check_stop()
            i, a = row["id"], row["arm"]
            check(i in samples and a in seen and i not in seen[a], "foreign or duplicate prediction")
            seen[a].add(i)
            sig = _shape(row, samples[i])
            key = i, edge(a)
            check(prompts.setdefault(key, sig) == sig, "prompt identity mismatch")
            if a not in sources:
                ignored[a] += 1
                continue
            check(sources[a] == source, "arm supplied by wrong quality run")
            if overlap and a in (*overlap.ARMS, overlap.PARENT):
                # R94 changes the schedule, not the decision, input or readout.
                h = _digest({k: row[k] for k in sorted(overlap.COMMON | overlap.QUALITY)})
                check(same.setdefault(i, h) == h, "R94 parent drift")
            clock = timed.pop((i, a), None)
            if clock is not None:
                match(clock, row, repeat=False)
            yield row
        check(all(s == samples.keys() for s in seen.values()), "incomplete GPU source")
    check(not timed, "unmatched timed prediction")


def _clock(cfg, rows, stream, verify, match):
    arms = cfg["arms"]
    first, ordered = {}, []
    # Original request index includes the 10 warm images; no warm row enters scoring.
    count = cfg["warmup"]*len(arms)
    for j in (0, 1):
        for i in (range(len(rows)) if j == 0 else reversed(range(len(rows)))):
            sample = rows[i]
            z = i % len(arms)
            cycle = arms[z:]+arms[:z]
            for a in (cycle if j == 0 else reversed(cycle)):
                r = next(stream, None)
                check(r is not None and r["request"] == count, "timing request sequence")
                verify(r, sample, j, a, cfg["k"])
                key = sample["id"], a
                if not j:
                    check(key not in first, "duplicate first pass")
                    first[key] = r
                else:
                    match(r, first[key], repeat=True)
                ordered.append(r)
                count += 1
    check(next(stream, None) is None, "trailing timing records")
    return first, ordered


def _bind(state, st, state_for):
    cfg = state["config"]
    tag, = cfg["timing"]
    check(cfg == config(tag, state["name"]), "study config drift")
    score = cfg["score"]
    samples = {k: st.sha(st.manifest(k)) for k in SAMPLES}
    check(state["samples"] == samples, "sample drift")
    root, parent, accepted, _ = st.info(score)
    base = parent["config"]
    check(parent["name"] == score and root.name == state["parents"][0] == parent["run_id"]
          and accepted["receipt"] == state["receipts"][score] and parent["samples"] == samples,
          "score parent mismatch")
    check(base == st.get(HERE/f"configs/{score}.json")
          and parent["config_hash"] == st.digest([base, samples, parent["code"], parent["receipts"]])
          == st.get(root/"receipt.json")["config_hash"], "score config mismatch")
    check(parent["parents"] == state["parents"][1:] and parent["receipts"] ==
          {k: state["receipts"][k] for k in base["parents"]}, "score source mismatch")
    for key in ("paired.py", base["design"], f"configs/{score}.json"):
        check(state["code"][key] == parent["code"][key], "score source or design drift")
    design = st.get(HERE/base["design"])
    paired.design(design)
    gpu, files = {}, {}
    for name, run in zip(base["parents"], parent["parents"], strict=True):
        source_root, frozen, status = state_for(name)
        spec = frozen["config"]
        check(source_root.name == run == frozen["run_id"] and spec["name"] == name
              and status["status"] == "verified" and status["receipt"] == parent["receipts"][name]
              and frozen["config_hash"] == st.digest(spec), "unverified or mismatched GPU parent")
        if name == tag:
            check(spec == st.get(HERE/f"configs/{tag}.json") and spec["stage"] == "latency"
                  and spec["pool"] == "latency_A" and spec["health_policy"] == "paired-events-v1"
                  and spec["passes"] == 2 and spec["warmup"] == 10 and spec["k"] == 192
                  and frozen["samples"]["latency_A"] == samples["latency_A"], "timing config mismatch")
            basename = "timings.jsonl"
        else:
            check(spec["stage"] in ("inference", "resize", "overlap")
                  and frozen["samples"] == {k: samples[k] for k in ("A", "calibration")},
                  "quality source samples")
            basename = "predictions.jsonl"
        gpu[name] = frozen
        files[name] = st.select_paths([name], basename)
        check(len(files[name]) == len(status["workers"])
              and all(source_root in Path(x).resolve().parents for x in files[name]), "shard identity")
    clock = gpu[tag]["config"]
    sources = clock["quality"]
    check(clock["arms"] == design["arms"] == design["timed_arms"]
          and set(sources) == set(clock["arms"]) and set(sources.values()) == set(cfg["pred"])
          and set(sources.values()) <= set(clock["requires"]), "timing and score arm mismatch")
    for name in cfg["pred"]:
        check(gpu[name]["run_id"] in gpu[tag]["parent_run_ids"]
              and all(gpu[name]["config"][k] == clock[k] for k in
                      ("model", "backend", "dtype", "tf32", "readout")), "GPU parent drift")
    expected = [HERE/base["design"], st.manifest("A"), st.manifest("calibration"),
                *(Path(x) for name in cfg["pred"] for x in files[name]),
                st.manifest("latency_A"), *(Path(x) for x in files[tag])]
    outputs = {k: st.path_for(score, "out/"+k) for k in [*OUTPUTS, "audit.json"]}
    audit = st.get(outputs["audit.json"])
    check(audit["scorer"] == paired.digest(HERE/"paired.py"), "scorer drift")
    check([str(f.resolve()) for f in expected] == [r["path"] for r in audit["inputs"]]
          and len(set(expected)) == len(expected), "original input order or provenance")
    evidence = {rec["path"]: rec["sha256"] for rec in audit["inputs"]}
    for file in expected:
        if file.name not in ("predictions.jsonl", "timings.jsonl"):
            check(st.sha(file) == evidence[str(file.resolve())], "design or manifest drift")
    hashes = {}
    for key, record in zip(OUTPUTS, audit["outputs"], strict=True):
        check(record == paired.digest(outputs[key]), "score artifact drift")
        hashes[key] = record["sha256"]
    return clock, design, files, gpu, outputs, hashes, evidence


def replay(state):
    import study as st
    from runio import rows
    from verify_run import state_for
    import timing_verify as tv
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU study only")
    clock, design, files, gpu, outputs, hashes, evidence = _bind(state, st, state_for)
    cfg = state["config"]
    tag, = cfg["timing"]
    overlap = None
    if tag == "TA05":
        import overlap_verify as overlap
        check(set([*overlap.ARMS, overlap.PARENT]) <= set(design["arms"]), "missing R94 arms")

    def match(timed, reference, *, repeat):
        tv.match(timed, reference)
        method = overlap if overlap and timed["arm"] in overlap.ARMS else paths
        method.match_path(timed, reference, repeat=repeat)

    a, cal, sample = (rows([role]) for role in SAMPLES)
    ids = {r["id"]: r for r in a+cal}
    check((len(a), len(cal), len(ids)) == (2381, 9840, 12221)
          and Counter(x["dataset"] for x in sample) == {"VisA":100, "MVTec":100}, "unexpected A split")
    first, timed = _clock(clock, sample, _records(files[tag], evidence), tv.check_row, match)
    ignored = Counter()
    streams = [(name, _records(files[name], evidence)) for name in cfg["pred"]]
    full = {name: gpu[name]["config"]["arms"] for name in cfg["pred"]}
    pred = _predictions(streams, full, clock["quality"], ids, first, ignored, st.check_stop, match, overlap)
    with outputs["cases.jsonl"].open("rb") as f:
        cases = Cases(f)
        summary, details = compute("A", design, a, cal, pred, sample, timed, cases)
        count = cases.finish()
    st.check_stop()
    _compare(summary, details, st.get(outputs["summary.json"]), ignored, hashes)
    return dict(split="A", score=cfg["score"], timing=tag, parents=state["parents"],
                receipts=state["receipts"], hashes=hashes, paired=state["code"]["paired.py"],
                kernel=state["code"]["confirmation_score.py"], arms=len(design["arms"]),
                pairs=len(design["pairs"]), images=len(a), calibration=len(cal),
                predictions=len(ids)*len(design["arms"]), ignored=dict(ignored),
                timed_images=len(sample), timed_rows=len(timed), cases=count,
                exact_summary=True, exact_details=True, exact_cases=True)


if __name__ == "__main__":
    import study as st
    state = st.get(Path(sys.argv[1]))
    st.put(st.TASKS/state["run_id"]/"out/summary.json", replay(state), new=True)
