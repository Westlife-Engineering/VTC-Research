"""Post-hoc census of the two-batch dose endpoints. No model calls or refitting."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import binary_shift
import choice_release
from diagnostics import effects_reads, receipts
from diagnostics.analysis import _binary_values
from diagnostics.operators import SEEDS
import dose_summary
from ivt.spec import digest, put, sha

HERE = Path(__file__).resolve().parent
PIN = "f1b752dac77fb9c9640dda8ccbc6a56acc760cd5580abf8d42e230a36a1caa7e"
TABLES = {"design": "4cea00a3b760fd302833ef89ff35463ae72db1f3d1eb778448f554eea63d6a3b",
          "review": "f4dfbab2e24a0e333a10258547d1e581294bb94c4f21d787d5200eee35a8a22e"}
PRELOCK = "9848cbaf2798d15b127c9b45c99a9883f63ac2bb85f8a534ca2522e8043b2e3c"
KINDS = ("binary", "type", "location")
KEY = ("selector", "k", "comparison", "visibility", "m", "offset", "doses", "kind")
check = effects_reads.require


def read_scopes(root, manifest):
    """Take every available/first endpoint, including records absent in one batch."""
    check(manifest["schema"] == "e002-dose-summary-v1" and set(manifest["sources"]) == TABLES.keys()
          and manifest["script_sha256"] == sha(Path(dose_summary.__file__)), "Wrong paired source")
    scopes, n = {}, 0
    for name, spec in sorted(manifest["files"].items()):
        if not name.startswith("comparison/endpoints-"):
            continue
        path = root / name
        check(path.parent == root / "comparison" and path.stat().st_size == spec["bytes"]
              and sha(path) == spec["sha256"], "Endpoint volume changed")
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                n += 1
                if (row["subset"], row["phase"]) != ("available", "first"):
                    continue
                key = tuple(row[field] for field in KEY)
                check(key not in scopes and row["kind"] in KINDS, "Unexpected or repeated range")
                scopes[key] = row
    check(n == manifest["rows"]["comparison"]["endpoints"] and scopes, "Incomplete endpoint volumes")
    check(all((*k[:-1], t) in scopes for k in scopes for t in KINDS), "Missing question scope")
    return scopes


def responses(plan, trace, questions, tau):
    """Check every row set, then score all doses on the same drawing of an object."""
    first = trace[0]
    doses = [v for _, v in first["actual_doses"]]
    names = [a for a, _ in first["actual_doses"]]
    check({t["seed"] for t in trace} == set(SEEDS) and len(trace) == len(SEEDS)
          and len(doses) >= 2 and sorted(set(doses)) == doses and doses[-1] - doses[0] == first["m"],
          "Invalid nested dose schedule")
    orig = set(plan["unique"][first["original_path_id"]])
    target = set(plan["regions"]["target"])
    zone = set(plan["regions"][first["name"].removeprefix("context-dose-")]) - set(plan["regions"]["protected"])
    values = {kind: [] for kind in questions}
    for row in trace:
        arms = {a["name"]: a["path_id"] for a in row["arms"]}
        check(list(arms) == names and len(arms) == len(row["arms"]) and row["k"] == len(orig)
              and all(row[k] == first[k] for k in ("actual_doses", "m", "name", "original_path_id")),
              "Dose range or anchor changed")
        previous = set()
        for name, dose in zip(names, doses, strict=True):
            keep = set(plan["unique"][arms[name]])
            check(len(keep) == row["k"] and target & keep == target & orig and len(keep & zone) == dose
                  and previous <= keep & zone, "Changed budget, target rows or context dose")
            previous = keep & zone
        for kind, q in questions.items():
            def score(path):
                answer = q["answers"][path]
                if kind == "binary":
                    return int(_binary_values(answer)[1] > tau)
                return int(effects_reads.parsed(answer, tuple(q["labels"])) == q["truth"])
            values[kind].append([score(path) for path in arms.values()])
    return bool(target & orig), values


def collect(items, tau):
    data, pieces = defaultdict(list), set()
    for item in items:
        plan = item["plan"]
        side, piece = (plan["case"][f] for f in ("visibility", "piece"))
        check(piece not in pieces and piece == plan["pair"][side + "_group_id"], "Repeated or mismatched piece")
        pieces.add(piece)
        questions = {q["kind"]: q for q in item["questions"]}
        check(len(questions) == len(item["questions"]) and {"binary", "type"} <= questions.keys() <= set(KINDS),
              "Unexpected question set")
        traces = defaultdict(list)
        for row in plan["trace"]:
            if row["name"] in ("context-dose-near1", "context-dose-near2"):
                traces[row["selector"], row["k"], row["name"]].append(row)
        check(len(traces) == 12, "Missing dose operator")
        for (selector, k, zone), trace in traces.items():
            check(len(trace) == len(SEEDS) and {t["seed"] for t in trace} == set(SEEDS), "Incomplete seed group")
            first = trace[0]
            if any(t["reason"] or t["actual_doses"] != first["actual_doses"] for t in trace):
                continue
            hit, values = responses(plan, trace, questions, tau)
            doses = [v for _, v in first["actual_doses"]]
            for kind, matrix in values.items():
                key = (selector, str(k), zone, side, str(first["m"]), str(doses[0]),
                       json.dumps(doses, separators=(",", ":")), kind)
                data[key].append((item["category"], hit, matrix))
    return pieces, data


def raw(root, batch, source):
    p = root / "E002" / "analysis"
    review = batch == "review"
    args = argparse.Namespace(runs=p/f"{batch}.runs", panel_sha256=source["cohort_sha256"],
            effects=(p/batch/"evidence.json", source["evidence_sha256"]),
            tables=(p/f"{batch}-tables", TABLES[batch]), prelock_sha256=PRELOCK if review else None,
            e001_runs=None if review else root/"E001/scoring/design-v1-runs.txt")
    proof, tables, jobs, end, _ = binary_shift.locked_inputs(args)
    methods = tuple(tables["selectors"])
    panel, tau, band = receipts.reviewed_panel(root/"E002"/f"real-{batch}", args.panel_sha256, methods, end,
                                              proof["calibration"], args.prelock_sha256)
    check(tau == tables["threshold"] and band == tables["band"], "Calibration changed")
    originals, _ = choice_release.load_originals(args.e001_runs, proof, panel)
    ledger, evidence = {}, []
    items = receipts.collect(jobs, panel, methods, tau, band, proof["calibration"], end,
                             originals, ledger, evidence, panel.selected("all", 0, 1))
    with redirect_stdout(StringIO()):
        pieces, data = collect(items, tau)
    check(len(pieces) == proof["images"] and digest(evidence) == digest(proof["jobs"])
          and digest(ledger) == digest(proof["comparisons"]), "Raw evidence changed")
    return pieces, data

def summarize(objects, levels):
    """Counts of distinct objects use the net change over seeds, not seed votes as iid data."""
    classes = Counter(cat for cat, _, _ in objects)
    net = Counter()
    n, total = len(objects), len(SEEDS) * len(objects)
    points = [0] * levels
    gains = losses = 0
    signs = Counter()
    for cat, _, mat in objects:
        check(len(mat) == len(SEEDS) and all(len(x) == levels for x in mat), "Invalid per-piece trajectory")
        for step in range(levels):
            points[step] += sum(row[step] for row in mat)
        changes = [row[-1] - row[0] for row in mat]
        gains += changes.count(1)
        losses += changes.count(-1)
        delta = sum(changes)
        signs[(delta > 0) - (delta < 0)] += 1
        net[cat] += delta
    leave = [(gains-losses-net[c]) / ((n-size) * len(SEEDS)) for c, size in classes.items() if size < n]
    return dict(n=n, classes=len(classes), singleton_pieces=sum(s == 1 for s in classes.values()),
                no_d=sum(not hit for _, hit, _ in objects), positive_pieces=signs[1], negative_pieces=signs[-1],
                tied_pieces=signs[0], up=gains / len(SEEDS), down=losses / len(SEEDS),
                min_drop_class=min(leave, default=None), max_drop_class=max(leave, default=None),
                rates=[p / total for p in points] if total else [])


def cell(row, batch, items):
    val = lambda key: row[batch + "_" + key]
    n = len(items)
    present = val("range_present") == "1"
    check(n == int(val("n") or 0) == int(val("pieces") or 0) and (not n or present), "Coverage mismatch")
    result = dict(n=n, interval=val("interval") if present else "absent")
    if not n:
        check(result["interval"] in ("absent", "no-data"), "Nonempty interval without questions")
        return result
    stats = summarize(items, len(json.loads(row["doses"])))
    rates = stats["rates"]
    for name, v in (("before", rates[0]), ("after", rates[-1]), ("delta", rates[-1] - rates[0]),
                    ("up", stats["up"]), ("down", stats["down"])):
        check(abs(float(val(name)) - v) < 1e-7, "Endpoint disagrees with per-piece answers")
    # Keep the original interval labels computed before rounding to CSV.
    result.update(stats, delta=val("delta"), lo=val("lo"), hi=val("hi"))
    return result


def direction(a, b):
    if "absent" in (a, b):
        return "unpaired-range"
    if "no-data" in (a, b):
        return "missing-question"
    if a in ("positive", "negative") and b in ("positive", "negative"):
        return a if a == b else "opposite"
    return "undetermined"


def write_csv(root, name, rows):
    fields = list(dict.fromkeys(f for row in rows for f in row))
    check(fields and rows, "No data to publish")
    with (root / name).open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: (json.dumps(v, separators=(",", ":")) if isinstance(v, list) else
                            format(v, ".10g") if isinstance(v, float) else v) for k, v in row.items()})


def scan(scopes, inputs):
    census, counts = [], defaultdict(Counter)
    for key, row in sorted(scopes.items()):
        vals = {b: cell(row, b, inputs[b].get(key, [])) for b in TABLES}
        status = direction(*(s["interval"] for s in vals.values()))
        results = {b + "_" + k: v for b, s in vals.items() for k, v in s.items()}
        census.append(dict(zip(KEY, key, strict=True), status=status, **results))
        c = counts[row["visibility"], row["kind"]]
        c[status] += 1
        for b, s in vals.items():
            c[b + "_ranges"] += int(s["interval"] != "absent")
            c[b + "_scored"] += int(s["n"] > 0)
            c[b + "_directional"] += int(s["interval"] in ("positive", "negative"))
    for inputs_batch in inputs.values():
        check(inputs_batch.keys() <= scopes.keys(), "Unreported raw range")
    labels = ("unpaired-range", "missing-question", "undetermined", "opposite", "negative", "positive")
    summary = []
    for (side, kind), c in sorted(counts.items()):
        total = sum(c[k] for k in labels)
        both = total - c["unpaired-range"]
        summary.append(dict(visibility=side, kind=kind, union=total, both_present=both,
                            both_scored=both-c["missing-question"], **{k: c[k] for k in labels},
                            **{k: c[k] for k in c if k not in labels}))
    return census, summary


def execute(runs, output):
    check(__debug__ and not output.exists() and not output.is_symlink(), "Use normal Python and a new directory")
    root = runs/"E002/analysis/dose-both"
    check(sha(root/"manifest.json") == PIN, "Unregistered joint dose manifest")
    manifest = json.loads((root/"manifest.json").read_bytes())
    scopes = read_scopes(root, manifest)
    seen, data = set(), {}
    for batch in TABLES:
        pieces, data[batch] = raw(runs, batch, manifest["sources"][batch])
        check(not (seen & pieces), "Overlapping physical objects")
        seen |= pieces
    census, summary = scan(scopes, data)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)/"report"
        dest.mkdir()
        write_csv(dest, "endpoints.csv", census)
        write_csv(dest, "coverage.csv", summary)
        files = {f.name: dict(sha256=sha(f), bytes=f.stat().st_size, rows=size)
                 for f, size in [(dest/"endpoints.csv", len(census)), (dest/"coverage.csv", len(summary))]}
        code = [Path(x.__file__) for x in (choice_release, binary_shift, receipts, effects_reads, dose_summary)]
        put(dest/"evidence.json", dict(schema="e002-posthoc-dose-v1", subset="available", phase="first",
            dose_manifest_sha256=PIN, tables=TABLES, prelock_sha256=PRELOCK, files=files,
            objects=len(seen), intervention_seeds=list(SEEDS), code={f.name: sha(f) for f in code+[Path(__file__)]}))
        dest.rename(output)
    print(sha(output/"evidence.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    execute(args.runs, args.output)
