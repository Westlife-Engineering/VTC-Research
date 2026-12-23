"""Receipt verification and descriptive paired readouts for the residual design pilot."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import tempfile

from ivt.spec import ROOT as WORKTREE, digest, put, read, sha, stable
from real_eval.stimuli import unique
from s0.records import read_json
import valgate

from . import accelerated, effects, receipts, residual, runner
from .editplan import DIVISORS
from .effects_reads import finite, question_scores
from .effects_stats import View, make_outcome, pair, stability, summarize as score_summary
from .operators import SEEDS
from .residual import require


SUMMARY_SCHEMA = "e002-design-quick-residual-comparison-v1"
MAIN_TAG = "design-quick"
CORE = ("diagnostics/runner.py", "diagnostics/panel.py", "diagnostics/editplan.py",
        "diagnostics/geometry.py", "diagnostics/operators.py", "diagnostics/host_records.py",
        "diagnostics/accelerated.py", "diagnostics/graph_b1.py")


def launcher(base, ref, experiment, module, tag):
    job, exit_sha = ref
    require(residual.JOB_ID.fullmatch(job), "Invalid gpu41 job ID")
    directory = base / job
    require(directory.resolve() == base.resolve() / job, "Unexpected launcher path")
    status = read_json(directory / "exit.json", exit_sha)
    require(status["run_id"] == job and status["rc"] == 0 and status["conflict"] is False
            and 0 < status["peak"] < accelerated.g.MAX_DEVICE_BYTES,
            "Expected a successful residual or main pilot on a clean device within the guard")
    files = status["files"]

    def artifact(path):
        return receipts.checked_artifact(directory, path, files)

    for name in ("output.log", "monitor.csv", "tracked.diff"):
        artifact(name)
    request = read(artifact("request.json"))
    require((request["run_id"], request["experiment"], request["module"], request["tag"])
            == (job, experiment, module, tag), "Launcher request is from a different experiment or tag")
    snapshot = read(artifact("snapshot.json"))
    require(request["source"] == digest(snapshot), "Launcher source snapshot changed")
    for relative in CORE + (("diagnostics/residual.py",) if module == residual.MODULE else ()):
        source = Path(__file__).resolve().parents[1] / relative
        key = str(source.relative_to(WORKTREE))
        require(snapshot.get(key) == sha(source) == sha(directory / "source" / key),
                f"Launcher source differs for {relative}")
    protocol = read(artifact("output/protocol.json"))
    evidence = dict(job=job, exit_sha256=exit_sha, source=request["source"], git=request["git"],
                    protocol_sha256=sha(directory / "output/protocol.json"), device=request["device"],
                    seconds=status["seconds"], device_peak=status["peak"])
    return directory, status, request, protocol, evidence, artifact


def load_pointwise(ref, panel, names, threshold, band, expected):
    directory, _, request, protocol, evidence, _ = launcher(
        receipts.BASE, ref, "E002", "diagnostics.runner", MAIN_TAG)
    require(protocol["schema"] == runner.SCHEMA and protocol["scope"] == "quick"
            and protocol["cohort_sha256"] == panel.sha and protocol["sealed"] is False
            and protocol["index"] == 0 and protocol["total"] == 1 and protocol["names"] == names
            and protocol["prelock_sha256"] is None and protocol["s0"] == expected
            and not any(arg.startswith("--prelock") for arg in request["cmd"]),
            "Expected exactly the eight-view design-quick pointwise pilot")
    methods = tuple(protocol["selectors"])
    require("s0" in methods and methods == tuple(m for m in runner.SELECTORS if m in methods),
            "Frozen pointwise selector is absent")
    verified = []
    views = list(receipts.collect([directory.name], panel, methods, threshold, band, residual.CAL_SHA,
                                  residual.FINAL_SHA, None, {}, verified, names))
    evidence["summary_sha256"] = verified[0]["summary"]
    return views, evidence, protocol.get("graph")


def _read_packed(spec, artifact):
    name = spec["name"]
    require(Path(name).name == name and name.endswith(".json.gz"), "Invalid residual artifact name")
    path = artifact("output/" + name)
    require(path.stat().st_size == spec["bytes"] and sha(path) == spec["sha256"],
            "Residual artifact differs from the view receipt")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def load_residual(ref, panel, names, threshold, band, expected, graph):
    kind = expected["head"]
    _, status, request, protocol, evidence, artifact = launcher(
        residual.JOBS, ref, residual.EXPERIMENT, residual.MODULE, f"quick-{kind}")
    arguments = residual.run_args(kind, bool(graph))
    require(request["cmd"][-len(arguments):] == arguments, "Residual run command differs from the compared pilot")
    require(protocol == dict(schema=residual.SCHEMA, role="design", scope="quick", names=names,
                             host_sha256=runner.HOST_SHA, cohort_sha256=panel.sha, projection="last",
                             calibration_sha256=residual.CAL_SHA, threshold=threshold, band=band,
                             checkpoint=expected, editor_slot=residual.SLOT[0], graph=graph),
            "Residual and pointwise must use the same design, calibration and reading path")
    summary_path = artifact("output/summary.json")
    summary = read(summary_path)
    images = summary["images"]
    require(summary["schema"] == residual.SCHEMA and summary["protocol_sha256"] == evidence["protocol_sha256"]
            and [item["view_id"] for item in images] == names and bool(summary["graph"]) == bool(graph),
            "Residual completion record differs from the exact design roster or reading path")
    if graph:
        accelerated.verify(summary["graph"], images, status["peak"])
    truth = unique(panel.rows("questions"), lambda row: row["question_id"])
    require(truth.keys() == panel.questions.keys(), "Frozen question and gold rosters differ")
    results = []
    for index, item in enumerate(images):
        require(item == read(artifact(f"output/view-{index:03d}.json")), "Residual view summary changed")

        def reader(spec):
            packed = _read_packed(spec, artifact)
            if "selection" in packed:
                trace = packed["selection"]["s0"]
                logits = trace["logits"]
                require(len(logits) == 576 and all(map(finite, logits))
                        and trace["order"] == sorted(range(576), key=lambda i: (-logits[i], i)),
                        "Residual plan does not reflect the recorded stable score ranking")
            return packed

        results.append(receipts.check_view(panel, item, reader, residual.SLOT, threshold, band, truth, None, {}))
    evidence["summary_sha256"] = sha(summary_path)
    return results, evidence


def _shape(item):
    plan = item["plan"]
    starts = {r["divisor"]: r["path_id"] for r in plan["starts"] if r["selector"] == "s0"}
    require(starts.keys() == set(DIVISORS), "Require both S0 budgets")
    groups = {frozenset(("full", path)) for path in starts.values()}
    interventions = defaultdict(dict)
    for row in plan["trace"]:
        if row["selector"] != "s0":
            continue
        divisor, name, seed = (row[field] for field in ("divisor", "name", "seed"))
        require(seed in SEEDS and seed not in interventions[divisor, name]
                and row["original_path_id"] == starts[divisor]
                and row["full_path_id"] == "full" and (row["reason"] is None) == bool(row["arms"]),
                "Invalid intervention comparison or non-frozen seed")
        interventions[divisor, name][seed] = row
        if row["reason"] is None:
            groups.add(frozenset(effects._arms(row).values()))
    require(interventions.keys() == {(divisor, name) for divisor in DIVISORS for name in effects.COMPARISONS}
            and all(seeds.keys() == set(SEEDS) for seeds in interventions.values()),
            "Missing planned intervention or seed")
    return starts, groups, {key: [by_seed[seed] for seed in SEEDS] for key, by_seed in interventions.items()}


def selection(view, divisor, plans, starts):
    geometry = plans[0]["regions"]
    target = set(geometry["target"])
    weights = geometry["geometry_coverage"]
    require(target and len(weights) == 576 and sum(weights) > 0, "Expected locked target coverage geometry")
    kept = [set(plan["unique"][start[divisor]]) for plan, start in zip(plans, starts, strict=True)]
    size = 576 // divisor
    require(all(len(rows) == size for rows in kept), "Compared selections use different visual budgets")
    coverage = []
    for rows in kept:
        touched = target & rows
        coverage.append(dict(rows=sorted(rows), target_rows_retained=len(touched),
                             target_row_fraction=len(touched) / len(target),
                             target_area_fraction=sum(weights[i] for i in rows) / sum(weights)))
    return dict(view=view.view, pair=view.pair, category=view.category, visibility=view.visibility,
                area=view.area, geometry="defect" if view.visibility == "visible" else "paired-sham",
                divisor=divisor, k=size, target_rows=len(target), common_rows=len(kept[0] & kept[1]),
                jaccard=len(kept[0] & kept[1]) / len(kept[0] | kept[1]), readings=coverage)


def eligibility(rows):
    reasons = {row["reason"] for row in rows} - {None}
    scope = None if reasons else tuple(effects.Scope.from_row(row) for row in rows)
    return scope, sorted(reasons)


def summarize_rows(previous, current, kind, threshold, band, write):
    coverage, outcomes = defaultdict(list), defaultdict(list)
    same_input = Counter()
    for left, right in zip(previous, current, strict=True):
        plans = [left["plan"], right["plan"]]
        plan = plans[0]
        require(all(plan[key] == plans[1][key] for key in (
            "view_id", "pair", "case", "regions", "image_sha256", "feature_sha256", "cohort_sha256", "seeds")),
            "Pointwise and residual did not see the same frozen image, merger features and geometry")
        case = plan["case"]
        view = View(plan["view_id"], case["piece"], plan["pair_id"], left["category"], case["view"],
                    case["visibility"], plan["pair"]["visible_area_bin"])
        starts, groups, interventions = zip(_shape(left), _shape(right), strict=True)
        for divisor in DIVISORS:
            write("selection", selection(view, divisor, plans, starts))
        for comparison, rows in interventions[0].items():
            other_rows = interventions[1][comparison]
            own, reasons = eligibility(rows)
            other, other_reasons = eligibility(other_rows)
            record = dict(view=view.view, visibility=view.visibility, divisor=comparison[0], name=comparison[1],
                          scopes=[effects._scope(own), effects._scope(other)], excluded=[reasons, other_reasons],
                          common_exact=own is not None and own == other)
            write("eligibility", record)
            coverage[(view.visibility, *comparison)].append(record)
        for a, b in zip(left["questions"], right["questions"], strict=True):
            require(all(a[key] == b[key] for key in ("question_id", "kind", "labels", "truth")),
                    "Pointwise and residual question, option or gold identity changed")
            question_kind = a["kind"]
            for path in a["answers"].keys() & b["answers"].keys():
                x, y = a["answers"][path], b["answers"][path]
                require(all(x[key] == y[key] for key in receipts.IDENTITY),
                        "The same raster path resolved to different model inputs")
                same_input.update(paths=1, full_paths=int(path == "full"))
                for key in receipts.OUTPUT:
                    if x[key] != y[key]:
                        same_input[key + "_changed"] += 1
                        same_input["full_" + key + "_changed"] += int(path == "full")
            readings = [question_scores(q, p, g, threshold, band, lambda _: None)[0]
                        for q, p, g in zip((a, b), plans, groups, strict=True)]
            for divisor in DIVISORS:
                spec = pair("pointwise", kind, "heads")
                first, second = (rows[start[divisor]] for rows, start in zip(readings, starts, strict=True))
                joined = {"pointwise": first, kind: second}
                value = make_outcome(view, spec, [{name: name for name in joined}], joined)
                outcomes[(view.visibility, divisor, effects.BASELINE, question_kind,
                          "both-originals", "paired-heads", spec, None)].append((value, value.stable))
            for (divisor, name), rows in interventions[0].items():
                other_rows = interventions[1][divisor, name]
                own, _ = eligibility(rows)
                other, _ = eligibility(other_rows)
                common = own is not None and own == other
                compared = defaultdict(list)
                for head, scope, sequence, scored in zip(("pointwise", kind), (own, other), (rows, other_rows),
                                                         readings, strict=True):
                    if scope is None:
                        continue
                    for spec in effects._contrast_specs(name, scope):
                        value = make_outcome(view, spec, [effects._arms(r) for r in sequence], scored)
                        require(value is not None, "Missing a verified intervention readout")
                        key = (view.visibility, divisor, name, question_kind, head)
                        exact = stable(effects._scope(scope))
                        outcomes[(*key, "exact-available", spec, exact)].append((value, value.stable))
                        if common:
                            compared[spec, exact].append((key, value))
                for (spec, exact), paired in compared.items():
                    require(len(paired) == 2, "Missing head in an exact shared comparison")
                    joint_stable = all(value.stable for _, value in paired)
                    for key, value in paired:
                        outcomes[(*key, "exact-common", spec, exact)].append((value, joint_stable))
    for (visibility, divisor, name), rows in sorted(coverage.items()):
        write("coverage", dict(visibility=visibility, divisor=divisor, name=name, design_quick_views=len(rows),
                               pointwise_eligible=sum(r["scopes"][0] is not None for r in rows),
                               residual_eligible=sum(r["scopes"][1] is not None for r in rows),
                               both_eligible=sum(all(s is not None for s in r["scopes"]) for r in rows),
                               both_exact=sum(r["common_exact"] for r in rows)))
    def sort_order(key):
        return (*key[:6], key[6].role, key[6].name, key[7] or "")

    for key in sorted(outcomes, key=sort_order):
        visibility, divisor, name, question_kind, head, subset, spec, scope = key
        entries = outcomes[key]
        values = [value for value, _ in entries]
        stable_values = [value for value, stable_view in entries if stable_view]
        write("readouts", dict(visibility=visibility, divisor=divisor, name=name, question_kind=question_kind,
                              head=head, subset=subset, terms=spec.terms, contrast_role=spec.role,
                              scope=json.loads(scope) if scope else None, view_ids=sorted(v.view.view for v in values),
                              initial=score_summary(values, spec, question_kind, bootstrap=False),
                              replay=stability(values), sensitivity_n=len(stable_values),
                              sensitivity_view_ids=sorted(v.view.view for v in stable_values),
                              stable=score_summary(stable_values, spec, question_kind, bootstrap=False)
                              if len(stable_values) != len(values) else None))
    return dict(sorted(same_input.items()))


def summarize(kind, residual_ref, pointwise_ref, tag):
    require(__debug__ and residual.TAG.fullmatch(tag), "Expected an unused simple analysis tag and enabled checks")
    output = residual.ROOT / "analysis" / tag
    require(not output.exists(), "Use a new residual analysis tag")
    panel, names, threshold, band = residual.design()
    formal, final = residual.terminal()
    decision = read_json(formal / f"decision-{final['epoch']:03d}.json", final["legacy_sha256"])
    valgate.verify_final(formal, final, decision)
    main = residual.checkpoint(formal, final, "pointwise")
    head = residual.checkpoint(formal, final, kind)
    previous, pointwise_evidence, graph = load_pointwise(pointwise_ref, panel, names, threshold, band, main)
    current, residual_evidence = load_residual(residual_ref, panel, names, threshold, band, head, graph)
    tables = ("selection", "eligibility", "coverage", "readouts")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".residual-analysis-", dir=output.parent) as scratch:
        staged = Path(scratch) / "analysis"
        staged.mkdir()
        with ExitStack() as stack:
            files = {table: stack.enter_context((staged / f"{table}.jsonl").open("x", encoding="utf-8"))
                     for table in tables}

            def write(table, row):
                files[table].write(stable(row) + "\n")

            common = summarize_rows(previous, current, kind, threshold, band, write)
        result = dict(schema=SUMMARY_SCHEMA, role="design", scope="quick", names=names,
                      view_count=len(names), frozen_design_views=panel.n * 2,
                      cohort_sha256=panel.sha, calibration_sha256=residual.CAL_SHA,
                      threshold=threshold, band=band, alarm_rule="s > threshold", heads=[main, head],
                      graph=graph, sources={"pointwise": pointwise_evidence, kind: residual_evidence},
                      repeated_identical_inputs=common, seeds=SEEDS,
                      files={path.name: dict(bytes=path.stat().st_size, sha256=sha(path))
                             for path in sorted(staged.iterdir())},
                      code_sha256={p.name: sha(p) for p in (Path(__file__), Path(residual.__file__))})
        put(staged / "summary.json", result)
        staged.rename(output)
    return dict(output=str(output), summary_sha256=sha(output / "summary.json"),
                head=kind, views=len(names), threshold=threshold)
