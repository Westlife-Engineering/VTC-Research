"""Measure paired stage costs on the frozen E001 instrumented runs, per request before aggregation."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ivt.spec import SEED, sha
from real_eval import timescore as ts
from real_eval.stimuli import Cohort, DESIGN_SHA
from real_eval.time_export import ARMS, LENGTHS, PARTS, PROJECTIONS, ROLES, SCHEMA, TARGETS, slots
from time_figures import (BLUE, GRAY, MUTED, ORANGE, TEAL, canvas, close, extent, finish,
                          index, point, row_axes, text_axis, text_cell, value_axis)
from timed_tables import pinned, require


PRE = ("preprocess", "vision", "embed")
LM = ("compact", "prefill", "projection", "decode", "residual")
SELECT = tuple(p for p in PARTS if p not in PRE+LM)
STAGES = ("image_input", "selector", *LM)
FIELDS = (*STAGES, "e2e", "first_lm", "lm_plus_selection", "output_ids")
DRAWS = ts.BOOTSTRAPS


def vector(row):
    """Collapse optional bank stages on the same request. The first eight columns close exactly."""
    parts = row["parts"]
    arm = ts.ARMS[row["arm"]]
    required = set(PRE+LM)
    if arm.divisor > 1 and arm.method != "prefix":
        required.add("select")
    if arm.method in ts.BANKS:
        required.update(("features", "bank_transfer", "patch_search"))
        if arm.method != "AP192":
            required.update(("merger_search", "risk"))
            branch = row["route"]["branch"]
            require(branch in ("B", "U", "L"), "Unexpected normal-bank branch")
            required.update(("window_transfer", "window") if branch == "B" else ("neighbors", "residual_gram"))
    require(required == set(parts) and all(math.isfinite(x) and x >= 0 for x in parts.values()),
            "Missing, unrecognized or invalid segment")
    select = math.fsum(parts.get(name, 0.) for name in SELECT)
    lm = parts["prefill"] + parts["projection"]
    v = [math.fsum(parts[k] for k in PRE), select, *(parts[k] for k in LM)]
    close(math.fsum(v), row["e2e"], "request stage sum", abs_tol=1e-5)
    return [*v, row["e2e"], lm, lm + select + parts["compact"], row["nt"]]


def paired_means(x, draws):
    """Paired request means with a variable number of questions per sampled physical object."""
    require(x.ndim == 2 and x.shape[0] and draws.ndim == 2 and draws.shape[0] and draws.size
            and draws.min() >= -1 and draws.max() < len(x), "Invalid bootstrap design")
    denominator = (draws >= 0).sum(1)
    require(denominator.min() > 0, "Empty bootstrap draw")
    # Padding from timescore.cluster_draws is -1, kept out of both sum and count.
    cumulative = np.zeros((len(draws), x.shape[1]))
    for i in range(x.shape[1]):
        cumulative[:, i] = np.append(x[:, i], 0.)[draws].sum(1) / denominator
    return np.quantile(cumulative, [.025, .975], axis=0)


def summarize(arm, projection, fixed, aligned, stats):
    n = len(aligned)
    draws, objects, classes = ts.cluster_draws(aligned)
    ids = {r["id"] for r, _ in aligned}
    observed = (n, len(ids), objects, classes, len(draws))
    require(observed == (284, 142, 48, 24, DRAWS) == tuple(
        stats[k] for k in ("requests", "unique_questions", "objects", "categories", "repeats")),
        "Wrong main panel denominator")
    require(all(Counter((r["id"], r["direction"]) for r in col) ==
                Counter(product(ids, ts.DIRECTIONS)) for col in zip(*aligned, strict=True)),
            "Each question must occur exactly once per direction")
    arrays = []
    for role, col in zip(ROLES, zip(*aligned, strict=True), strict=True):
        expected = "full" if role == "full" else arm
        require(all(r["arm"] == expected and r["projection"] == projection and r["fixed"] == fixed for r in col),
                "Mismatched arm or length")
        a = np.array([vector(r) for r in col], dtype=np.float64)
        arrays.append(a)
        # Recheck the published individual clocks, including zeros on the inactive branch.
        require(set(stats[role]["segments"]) == set().union(*(r["parts"] for r in col)), "Changed stage set")
        for part, expected_values in stats[role]["segments"].items():
            actual = ts.percentiles([r["parts"].get(part, 0.) for r in col])
            for q in ("p50", "p95"):
                close(actual[q], expected_values[q], part + q)
        for q, value in ts.percentiles([r["e2e"] for r in col]).items():
            close(value, stats[role]["e2e"][q], role + q)
    full, cand = arrays
    change = cand-full
    require(np.allclose(change[:, :len(STAGES)].sum(1), change[:, FIELDS.index("e2e")],
                        rtol=0, atol=2e-5), "Instrumented decomposition is incomplete")
    lower, upper = paired_means(change, draws)
    record = dict(candidate=arm, projection=projection, fixed=fixed, requests=n, objects=objects,
                  unique_questions=len(ids), categories=classes)
    for i, name in enumerate(FIELDS):
        for label, x in (("full", full), ("candidate", cand)):
            y = x[:, i]
            record[f"{name}_{label}_mean"] = float(y.mean())
            for field, val in ts.percentiles(y).items():
                record[f"{name}_{label}_{field}"] = val
        record.update({f"{name}_mean_diff": float(change[:, i].mean()), f"{name}_lo": lower[i],
                       f"{name}_hi": upper[i]})
    return record


def accepted_groups(report):
    require(report["schema"] == SCHEMA and report["design_sha256"] == DESIGN_SHA and
            report["provenance"] == "local-measurement" and report["issues"] == [],
            "Expected a complete, clean timing source")
    groups = {}
    for g in report["pair_groups"]:
        if g["suite"] != "segments":
            continue
        key = (g["candidate"], g["projection"], g["fixed"])
        require(g["scope"] == "main" and g["edge"] == 672 and g["complete"] is True and not g["missing"]
                and len(g["timing_schedules"]) == 1 and key not in groups, "Bad or duplicate segmented group")
        require(len(g["pairs"]) == 8 and {(p["shard"], p["direction"]) for p in g["pairs"]} == slots("main"),
                "Missing segmented slot")
        groups[key] = g
    require(groups.keys() == set(product(ARMS, PROJECTIONS, LENGTHS)), "Require all instrumented arms")
    return groups


def recover(groups, arm, projection, cohort, used):
    """One fresh pair of processes per shard and direction covers all three workloads."""
    chosen = groups[arm, projection, 0]["pairs"]
    require(all(groups[arm, projection, f]["pairs"] == chosen for f in LENGTHS),
            "Mixed attempts across lengths")
    jobs = []
    for record in chosen:
        for role in ROLES:
            directory = Path(record[role]).resolve()
            require(directory not in used and directory.as_posix() == record[role], "Reused or aliased receipt")
            used.add(directory)
            runs = ts.read_run(directory, cohort)
            require(tuple(r.fixed for r in runs) == LENGTHS, "Wrong workload set")
            for r in runs:
                require(r.key == ("main", 672, arm, projection, "segments", record["shard"], r.fixed,
                                  record["direction"], role) and list(r.gpu) == record["gpu"]
                        and r.exit_sha256 and r.exit_sha256 == record[role+"_exit_sha256"],
                        "Unbound attempt or different device")
            jobs.extend(runs)
    pairs, errors = ts.paired_runs(jobs)
    require(not errors and len(pairs) == 8*len(LENGTHS), "Ineligible direction or unhealthy timing")
    for fixed in LENGTHS:
        rows = [obs for key, pair in pairs.items() if key[-2] == fixed for obs in pair.observations]
        yield summarize(arm, projection, fixed, rows, groups[arm, projection, fixed]["subsets"]["both"]["all"])


def plot(rows, dest, fonts, *, synthetic=False):
    from curve_figures import configure
    from matplotlib import pyplot as plt

    configure(fonts)
    by = index(rows, "candidate", "projection", "fixed")
    selected = [by[arm, "last", 0] for arm in TARGETS]
    legacy = [by[arm, "all", 0] for arm in TARGETS]
    fig = canvas(plt, "选格花了多久，语言端省了多久",
                 "自然回答 · 平均毫秒／请求 · 相对同卡 Full。预填充含首次词表投影，其余列均用末位投影。",
                 "正值表示节省，选格开销单列为正数。右侧为独立同步分段总耗时差，含视觉侧、收紧和其他耗时。\n"
                 "每臂 48 件、142 题、双向 284 请求。区间为分层实物重抽 2,000 次的 95% 区间。墙钟 P50 单独判断。",
                 8.6, tag="合成夹具" if synthetic else "同步分段")
    _, pre, route, decode, total = row_axes(
        fig, [1.92, 2.22, 1.02, 1.04, 2.34],
        ("方法／保留行", "预填充节省", "选格开销", "解码节省", "总节省及区间"))
    text_axis(route)
    text_axis(decode)
    span = [0.]
    for r in selected + legacy:
        span.append(-r["first_lm_mean_diff"])
    value_axis(pre, extent(span, padding=.10), 0)
    extent_total = [0.] + [-r["e2e_"+field] for r in selected for field in ("lo", "hi", "mean_diff")]
    value_axis(total, extent(extent_total, padding=.10), 0)
    for i, (last, old) in enumerate(zip(selected, legacy, strict=True)):
        a, b = -last["first_lm_mean_diff"], -old["first_lm_mean_diff"]
        pre.plot([a, b], [i, i], color=GRAY, lw=1.3)
        point(pre, a, i, BLUE, "o")
        point(pre, b, i, GRAY, "x")
        text_cell(route, i, f"{last['selector_candidate_mean']:.2f}", ORANGE)
        saving = -last['decode_mean_diff']
        text_cell(decode, i, f"{saving:+.2f}" if abs(saving) >= .005 else "0.00", MUTED)
        v = -last["e2e_mean_diff"]
        point(total, v, i, TEAL if v >= 0 else ORANGE, "o", (-last["e2e_hi"], -last["e2e_lo"]))
    for color, marker, name in ((BLUE, "o", "末位投影"), (GRAY, "x", "全序列投影")):
        pre.plot([], [], linestyle="", marker=marker, color=color, label=name)
    fig.legend(*pre.get_legend_handles_labels(), loc="center right", bbox_to_anchor=(.95, .885),
               ncol=2, frameon=False, fontsize=10, columnspacing=.9, handletextpad=.2)
    finish(plt, fig, dest, "stage-savings.png")


def export(source, expected, output, fonts):
    require(__debug__ and not output.exists(), "Expected assertions and a new output path")
    groups = accepted_groups(json.loads(pinned(source, expected)))
    cohort = Cohort()
    used, rows = set(), []
    for arm, projection in product(ARMS, PROJECTIONS):
        rows.extend(recover(groups, arm, projection, cohort, used))
    require(len(used) == 736 and len(rows) == 138 and sha(source) == expected, "Changed source or arm count")
    from curve_figures import FONT
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory)/"release"
        stage.mkdir()
        with (stage/"costs.csv").open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        plot(rows, stage, fonts)
        summary = dict(schema="e001-instrumented-costs-v1", design_sha256=DESIGN_SHA,
                       source_summary_sha256=expected, provenance="local-measurement", diagnostic_only=True,
                       requests_per_arm=284, distinct_jobs=len(used), rows=len(rows), bootstrap_draws=DRAWS,
                       seed=SEED, paired_difference="candidate minus Full", unit="ms unless output_ids",
                       source_code={p.name: sha(p) for p in
                                    (Path(__file__), Path(ts.__file__), Path(__file__).with_name("time_figures.py"))},
                       font_sha256=FONT, selector_stages=SELECT, additive_fields=STAGES,
                       files={f.name: sha(f) for f in sorted(stage.iterdir())})
        (stage/"summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2)+"\n", encoding="utf8")
        stage.rename(output)
    return sha(output/"summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("expected")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fonts", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.summary, args.expected, args.output, args.fonts))
