"""Audit fixed-K row coverage against original Real-IAD development answers."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from diagnostics import editplan, geometry
from ivt import audit, estimates, spec
from real_eval import paired, scoring, stimuli


RUN_LIST_SHA = "7b38879fcf1a075badbf24cc3525f2a1aee40e63f0d9c128ad0152221a129909"
SCORE_SHA = "ff0202086556f14bb093f46c006b1edef1d478eb0c66493e2993a48258af9f61"
METHODS = (("uniform", "Uniform"), ("norm", "Token Norm"), ("div", "DIV"),
           ("vs", "VisionSelector"), ("balanced", "Balanced"), ("AP192", "AP192"),
           ("P61-160510", "P61-160510"), ("merger-only", "仅 merger"))
ARM_K = {"full": 576, **{f"{method}-{d}": 576 // d for method, _ in METHODS for d in (3, 8)}}
STATES = ("all", "complete", "partial", "none")
RULES = {"type": ("generated", "period"), "location": ("generated", "period"), "binary": scoring.RULES}


@dataclass(frozen=True)
class Exposure:
    target: int
    d: int
    c1: int
    c2: int
    other: int
    hit: bool
    intact: bool
    recall: float
    area: float

    @property
    def state(self):
        return "complete" if self.intact else "partial" if self.hit else "none"


def exposure(regions, keep):
    """Use E002's positive-mask D, Chebyshev rings, and area-weighted overlap."""
    rows = geometry.indices(keep, editplan.GRID.n)
    scoring.require(len(rows) in ARM_K.values(), "Expected a fixed Real-IAD row budget")
    chosen = set(rows)
    target, near1, near2 = regions.target, regions.near1, regions.near2
    coverage = np.asarray(regions.coverage)
    scoring.require(coverage.shape == (editplan.GRID.n,) and np.isfinite(coverage).all()
                    and np.all((0 <= coverage) & (coverage <= 1))
                    and target and set(np.flatnonzero(coverage)) == target
                    and len(target | near1 | near2) == len(target) + len(near1) + len(near2)
                    and all(0 <= i < editplan.GRID.n for i in near1 | near2),
                    "Mask support and disjoint grid regions disagree")
    d, c1, c2 = (len(chosen & zone) for zone in (target, near1, near2))
    area = math.fsum(coverage[i] for i in rows) / math.fsum(coverage)
    return Exposure(len(target), d, c1, c2, len(rows) - d - c1 - c2,
                    d > 0, d == len(target), d / len(target), area)


def read_locked(runs):
    """Verify the published run list and score provenance before opening artifacts."""
    score_dir = spec.RUNS / "E001/scoring"
    proof_file = score_dir / "design-v1/provenance.json"
    calibration = spec.RUNS / "E002/calibration.json"
    expected = ((runs, RUN_LIST_SHA), (proof_file, SCORE_SHA))
    scoring.require(all(spec.sha(p) == h for p, h in expected), "Expected the frozen E001 design run list and score provenance")
    proof = spec.read(proof_file)
    jobs = scoring.resolve_runs([], [runs])
    locked_ids = {r["run_id"] for r in proof["source_runs"]}
    scoring.require(len(jobs) == len(locked_ids) == 22
                    and all(p.parent == scoring.JOBS.resolve() for p in jobs)
                    and {p.name for p in jobs} == locked_ids
                    and spec.sha(calibration) == proof["calibration_sha256"],
                    "Unexpected run location, run IDs or calibration")
    cohort = stimuli.Cohort()
    cut, band = scoring.read_calibration(calibration, cohort)
    scoring.require((cut, band, cohort.sha) == (proof["threshold"], proof["noise_band"], proof["cohort_sha256"]),
                    "Frozen threshold or design lock differs")
    answers, receipts = scoring.collect(jobs, cohort, {"original", "control"})
    scoring.require(receipts == proof["source_runs"] and len(answers) == 25892, "Quality receipts or rows changed")
    questions, _, _ = paired.roster(cohort)
    readings = {arm: {} for arm in ARM_K}
    for (qid, variant, edge, arm, projection), row in answers.items():
        if variant == "original" and edge == 672 and projection == "last" and arm in ARM_K:
            readings[arm][qid] = paired.Reading.from_row(row, cut)
    scoring.require(all(arm.keys() == questions.keys() for arm in readings.values()) and len(questions) == 566,
                    "Incomplete original same-question design coverage")
    return cohort, questions, readings, proof


def geometry_tables(cohort, questions, readings):
    images, pairs, count = editplan._design(cohort.root, cohort.sha)
    scoring.require(count == 96, "Expected 96 distinct design pairs")
    regions = {view: editplan._visible_regions(cohort.root, image)
               for view, image in images.items() if image["visibility"] == "visible"}
    by_view = defaultdict(list)
    for qid, q in questions.items():
        by_view[q.view].append(qid)
    fieldnames = ("visual_hash", "selected", "selected_sha", "n", "k", "grid")
    by_arm, table = {}, []
    for arm, k in ARM_K.items():
        by_arm[arm] = details = {}
        for view, ids in by_view.items():
            rows = [readings[arm][qid].row for qid in ids]
            first = rows[0]
            scoring.require(all(all(row[f] == first[f] for f in fieldnames) for row in rows)
                            and (first["n"], first["k"], first["grid"]) == (576, k, [[1, 48, 48]]),
                            "Visual row selection changes across questions or disagrees with the 24x24 grid")
            keep = first["selected"]
            if keep is None:
                scoring.require(arm == "full", "Only Full may omit a selection")
                keep = range(576)
            else:
                scoring.require(audit.tensor_sha(keep) == first["selected_sha"], "Selected row SHA-256 mismatch")
            if view in regions:
                details[view] = exposure(regions[view], keep)
        for scope in ("all", "tiny", "larger"):
            pool = [x for view, x in details.items() if scope in ("all", images[view]["area_bin"])]
            means = {f: math.fsum(getattr(row, f) for row in pool) / len(pool)
                     for f in ("target", "d", "c1", "c2", "other", "recall", "area")}
            scoring.require(math.isclose(sum(means[f] for f in ("d", "c1", "c2", "other")), k),
                            "Allocation does not sum to K")
            table.append(dict(arm=arm, k=k, scope=scope, views=len(pool),
                              hit=sum(x.hit for x in pool), intact=sum(x.intact for x in pool),
                              partial=sum(x.state == "partial" for x in pool), none=sum(not x.hit for x in pool),
                              **{f"{f}_mean": x for f, x in means.items()}))
    return by_arm, table, {view: pair["visible_area_bin"] for view, pair in pairs.items()}


def transitions(before, after):
    pairs = Counter(zip(before, after, strict=True))
    both, lost, gained, neither = (pairs[x] for x in ((True, True), (True, False), (False, True), (False, False)))
    return dict(n=both + lost + gained + neither, full=both + lost, original=both + gained,
                both=both, lost=lost, gained=gained, neither=neither)


def question_counts(ref, use, kind, rule, ids, questions, event):
    guesses = [getattr(use[qid], rule) for qid in ids]
    baseline = [getattr(ref[qid], rule) for qid in ids]
    truth = [questions[qid].truth for qid in ids]
    if event == "correct":
        before = [a == b for a, b in zip(baseline, truth, strict=True)]
        after = [a == b for a, b in zip(guesses, truth, strict=True)]
    else:
        before = [a == "Yes" for a in baseline]
        after = [a == "Yes" for a in guesses]
    out = transitions(before, after)
    out.update(full_invalid=baseline.count(None), invalid=guesses.count(None))
    if kind == "binary":
        counts = Counter(zip(truth, guesses, strict=True))
        out.update(tp=counts["Yes", "Yes"], fn=counts["Yes", "No"],
                   fp=counts["No", "Yes"], tn=counts["No", "No"],
                   invalid_positive=counts["Yes", None], invalid_negative=counts["No", None])
    return out


def outcome_table(questions, readings, regions, pair_area):
    table = []
    for arm, use in readings.items():
        for visibility, states in (("visible", STATES), ("normal", ("all",))):
            for scope in ("all", "tiny", "larger"):
                for state in states:
                    groups = defaultdict(list)
                    for qid, q in questions.items():
                        if q.visibility == visibility and scope in ("all", pair_area[q.view]):
                            if state == "all" or regions[arm][q.view].state == state:
                                groups[q.kind].append(qid)
                    for kind, rules in RULES.items():
                        event = "false_alarm" if kind == "binary" and visibility == "normal" else "correct"
                        for rule in (rules if kind == "binary" else ("generated",)):
                            summary = question_counts(readings["full"], use, kind, rule, groups[kind], questions, event)
                            table.append(dict(arm=arm, k=ARM_K[arm], visibility=visibility, scope=scope,
                                              d_state=state, kind=kind, rule=rule, event=event,
                                              eligible_views=len(groups["binary"]),
                                              failed=summary["lost"] + summary["neither"] if event == "correct" else None,
                                              **summary))
    return table


def check_partitions(outcomes):
    by_metric = defaultdict(dict)
    for row in outcomes:
        if row["visibility"] == "visible":
            key = tuple(row[f] for f in ("arm", "scope", "kind", "rule"))
            by_metric[key][row["d_state"]] = row
    for key, rows in by_metric.items():
        scoring.require(set(rows) == set(STATES), f"Incomplete exposure levels for {key}")
        for f in ("eligible_views", "n", "full", "original", "gained", "lost", "failed", "invalid"):
            scoring.require(rows["all"][f] == sum(rows[s][f] for s in STATES[1:]),
                            f"Exposure levels fail to partition {key}: {f}")


def check_export(questions, readings):
    from real_quality_figures import BASE, PROOF, keyed, table

    proof = spec.read(BASE / "provenance.json")
    scoring.require(spec.sha(BASE / "provenance.json") == PROOF, "Published quality provenance changed")
    aggregate = {}
    for name, dimensions in (
        ("coverage", ("variant",)), ("visual-budget", ()), ("quality", ("kind", "slice", "rule")),
        ("binary", ("slice", "rule")), ("paired", ("kind", "slice", "rule")),
        ("paired-alerts", ("slice", "rule")),
    ):
        rows = (r for r in table(BASE, proof, name) if r["arm"] in ARM_K)
        if name.startswith("paired"):
            rows = (r for r in rows if r["ref"] == "full" and r["ref_projection"] == "")
        aggregate[name] = keyed(rows, "arm", *dimensions)

    checked = Counter()

    def confirm(name, key, **expected):
        row = aggregate[name][key]
        scoring.require(all(int(row[f]) == val for f, val in expected.items()),
                        f"Published {name} count differs for {key}")
        checked[name] += 1

    slices = paired.matched_slices(questions, questions)
    for arm, use in readings.items():
        k = ARM_K[arm]
        confirm("visual-budget", (arm,), processed_edge_px=672, merger_grid_side=24, visual_n=576, visual_k=k,
                uses_bank=int(arm.rsplit("-", 1)[0] in spec.BANKS))
        budget = aggregate["visual-budget"][arm,]
        scoring.require(budget["selection_divisor"] == ("" if arm == "full" else arm.rsplit("-", 1)[1])
                        and float(budget["requested_scale"]) == 1
                        and all(math.isclose(float(budget[f]), k / 576, abs_tol=1e-9)
                                for f in ("retained_of_grid", "retained_of_full")), "Published budget fractions differ")
        confirm("coverage", (arm, "original"), n=566, expected=566)
        scoring.require(aggregate["coverage"][arm, "original"]["status"] == "complete", "Incomplete released original run")
        for (kind, scope), ids in slices.items():
            for rule in RULES[kind]:
                r = question_counts(readings["full"], use, kind, rule, ids, questions, "correct")
                n = r["n"]
                confirm("quality", (arm, kind, scope, rule), expected=n, n=n,
                        correct=r["original"], invalid=r["invalid"])
                if kind == "binary":
                    confirm("binary", (arm, scope, rule), expected=n, n=n,
                            positives=r["tp"] + r["fn"] + r["invalid_positive"],
                            negatives=r["fp"] + r["tn"] + r["invalid_negative"],
                            **{f: r[f] for f in ("tp", "fn", "fp", "tn", "invalid_positive", "invalid_negative")})
                if rule == "period" or arm == "full":
                    continue
                confirm("paired", (arm, kind, scope, rule), expected=n, n=n,
                        before=r["full"], after=r["original"], wrong_to_right=r["gained"], right_to_wrong=r["lost"],
                        both_right=r["both"], both_wrong=r["neither"])
                if kind == "binary" and scope in ("visible", "normal"):
                    a = question_counts(readings["full"], use, kind, rule, ids, questions, "alarm")
                    confirm("paired-alerts", (arm, scope, rule), n=n,
                            before=a["full"], after=a["original"], new_yes=a["gained"], removed_yes=a["lost"],
                            both_yes=a["both"], both_other=a["neither"])
    return dict(provenance_sha256=PROOF, matched_rows=dict(checked))


def render_coverage(output, geometries):
    from real_quality_figures import BLUE, GREEN, GRID, INK, MUTED, base, finish
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    all_rows = {r["arm"]: r for r in geometries if r["scope"] == "all"}
    tiny = {r["arm"]: r for r in geometries if r["scope"] == "tiny"}
    fig = base("路由把视觉行留在哪里", "每种配置使用相同的 96 张可见缺陷图，其中 52 张属微小缺陷。",
               "D 为与掩码相交的格。邻域为距 D 一格、两格的格。逐图等权。每根横条合计为 K 行。", 8.4)
    fig.legend(handles=[Patch(color=c, label=t) for c, t in (
        (GREEN, "缺陷格 D"), (BLUE, "一环 C1"), ("#8CB6D2", "二环 C2"), ("#DCE7EE", "其他"),
    )], loc="upper left", bbox_to_anchor=(.222, .827), ncols=4, frameon=False,
               fontsize=9.3, columnspacing=.72, handlelength=1)
    fig.legend(handles=[Line2D([], [], marker=m, color=c, linestyle="none", label=t) for m, c, t in (
        ("o", BLUE, "至少保住一格"), ("s", GREEN, "保住全部 D"), ("x", INK, "微小组保住全部 D"),
    )], loc="upper left", bbox_to_anchor=(.609, .827), ncols=3, frameon=False,
               fontsize=9.3, columnspacing=.7, handletextpad=.18)
    layout = fig.add_gridspec(1, 3, left=.043, right=.964, bottom=.095, top=.769,
                             width_ratios=(.18, .38, .35), wspace=.10)
    labels, cells, hits = [fig.add_subplot(layout[0, i]) for i in range(3)]
    labels.axis("off")
    labels.set_xlim(0, 1)
    labels.set_title("方法", loc="left", fontsize=12.3, weight="bold")
    labels.set_title("K", loc="right", fontsize=12.3, weight="bold")
    cells.set_title("选中视觉行的分配（%）", loc="left", fontsize=12.3, weight="bold")
    hits.set_title("有缺陷格入选的视角比例（%）", loc="left", fontsize=12.3, weight="bold")
    methods = dict(METHODS)
    for ax in (labels, cells, hits):
        ax.set_ylim(len(all_rows)-.5, -.58)
        ax.set_yticks([])
        for i in range(1, len(all_rows), 4):
            ax.axhspan(i-.5, min(i+1.5, len(all_rows)-.5), color="#F4F7FA", zorder=-2)
    for ax in (cells, hits):
        ax.set_xlim(0, 101)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", color=GRID, linewidth=.7)
        ax.set_axisbelow(True)
    for idx, (arm, row) in enumerate(all_rows.items()):
        method = arm.rsplit("-", 1)[0]
        if arm == "full" or arm.endswith("-3"):
            labels.text(0, idx if arm == "full" else idx+.48, methods.get(method, "Full"), va="center",
                        color=GREEN if method in spec.BANKS else INK, size=10.8, weight="bold")
        labels.text(.96, idx, str(row["k"]), va="center", ha="right", color=MUTED, size=10)
        left = 0
        for field, color in (("d_mean", GREEN), ("c1_mean", BLUE), ("c2_mean", "#8CB6D2"), ("other_mean", "#DCE7EE")):
            width = 100 * row[field] / row["k"]
            cells.barh(idx, width, height=.49, left=left, color=color, linewidth=0)
            left += width
        hit = 100 * row["hit"] / row["views"]
        intact = 100 * row["intact"] / row["views"]
        small = 100 * tiny[arm]["intact"] / tiny[arm]["views"]
        hits.plot([intact, hit], [idx, idx], color="#A1BDCA", linewidth=1.2)
        hits.plot(hit, idx-.12, marker="o", color=BLUE, ms=5.1, linestyle="none", clip_on=False)
        hits.plot(intact, idx+.12, marker="s", color=GREEN, ms=4.7, linestyle="none", clip_on=False)
        hits.plot(small, idx+.12, marker="x", color=INK, ms=5.0, linestyle="none", clip_on=False)
    finish(fig, output / "row-coverage.png")


def render_outcomes(output, geometries, outcomes):
    from real_quality_figures import BLUE, GREEN, GRID, MUTED, base, finish
    from matplotlib.lines import Line2D

    coverage = {r["arm"]: 100*r["area_mean"] for r in geometries if r["scope"] == "all"}
    metrics = {(r["arm"], r["visibility"], r["kind"], r["rule"]): r for r in outcomes
               if r["scope"] == r["d_state"] == "all"}
    fig = base("同一批图的缺陷面积保留与自动题表现",
               "蓝色为无库，绿色为有库。实心留 192 行，空心留 72 行。虚线为同题 Full，保留全部视觉行。",
               "横轴始终来自 96 张可见图。正常误报来自另外 96 张配对正常图。图中每个点是一种路由与预算。", 7.7)
    marks = "o^sD*vPp"
    styles = {method: (marker, GREEN if method in spec.BANKS else BLUE)
              for (method, _), marker in zip(METHODS, marks, strict=True)}
    fig.legend(handles=[Line2D([], [], marker=styles[m][0], color=styles[m][1], linestyle="none", label=label)
                        for m, label in METHODS], loc="upper center", bbox_to_anchor=(.5, .834), ncols=8,
               frameon=False, fontsize=10, columnspacing=1.1, handletextpad=.22)
    grid = fig.add_gridspec(2, 2, left=.079, right=.962, bottom=.124, top=.738, hspace=.54, wspace=.19)
    for i, (who, kind, rule, title) in enumerate((
        ("visible", "type", "generated", "可见类型答对"),
        ("visible", "location", "generated", "可见定位答对"),
        ("visible", "binary", "common", "可见缺陷检出 · 共同阈值"),
        ("normal", "binary", "common", "正常误报 · 共同阈值"),
    )):
        axes = fig.add_subplot(grid[i // 2, i % 2])
        full = metrics["full", who, kind, rule]
        n = full["n"]
        axes.set_title(f"{title}（%）   Full {full['original']}/{n}", loc="left", weight="bold", fontsize=12.5, pad=10)
        axes.axhline(100*full["original"]/n, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
        axes.set_xlim(0, 102)
        axes.set_xticks([0, 25, 50, 75, 100])
        largest = max(100*metrics[arm, who, kind, rule]["original"]/n for arm in ARM_K)
        axes.set_ylim(-1, 10*math.ceil((largest+2)/10))
        axes.grid(color=GRID, linewidth=.7)
        axes.set_axisbelow(True)
        if i >= 2:
            axes.set_xlabel("逐图平均掩码面积保留（%）", labelpad=5)
        for arm in list(ARM_K)[1:]:
            method, ratio = arm.rsplit("-", 1)
            marker, color = styles[method]
            current = metrics[arm, who, kind, rule]
            axes.scatter(coverage[arm], 100*current["original"]/current["n"], marker=marker,
                         facecolors=color if ratio == "3" else "white", edgecolors=color, s=54, lw=1.2, zorder=3)
    finish(fig, output / "coverage-and-outcomes.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="published E001/scoring/design-v1-runs.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fonts", type=Path, help="render both PNGs with the frozen E003 fonts")
    args = parser.parse_args(argv)
    scoring.require(__debug__ and not args.output.exists(), "Use Python assertions and a new output directory")
    cohort, questions, readings, proof = read_locked(args.runs)
    export = check_export(questions, readings)
    per_view, geometries, pair_area = geometry_tables(cohort, questions, readings)
    outcomes = outcome_table(questions, readings, per_view, pair_area)
    check_partitions(outcomes)
    with TemporaryDirectory(dir=spec.RUNS / "tmp", prefix="e001-coverage.") as scratch:
        stage = Path(scratch)
        estimates.csv_write(stage / "coverage.csv", geometries)
        estimates.csv_write(stage / "outcomes.csv", outcomes)
        fonts = {}
        if args.fonts:
            from curve_figures import FONT, configure
            configure(args.fonts)
            fonts = {f"NotoSansCJKsc-{weight}.otf": digest for weight, digest in FONT.items()}
            render_coverage(stage, geometries)
            render_outcomes(stage, geometries, outcomes)
        entries = (editplan, geometry, audit, estimates, spec, paired, scoring, stimuli)
        experiments = spec.E1.parent
        source_paths = [Path(__file__).resolve(), *(Path(m.__file__).resolve() for m in entries),
                        spec.E1 / "real_quality_figures.py", experiments / "E003-real-iad-scorer/curve_figures.py"]
        spec.put(stage / "evidence.json", dict(
            schema="e001-real-iad-route-coverage-v1", provenance="local-measurement",
            scope="design/original/672/last", cohort_sha256=cohort.sha, calibration_sha256=proof["calibration_sha256"],
            score_provenance_sha256=SCORE_SHA, run_list_sha256=RUN_LIST_SHA, quality_jobs=len(proof["source_runs"]),
            quality_records=sum(row["requests"] for row in proof["source_runs"]), original_questions=len(questions),
            analyzed_records=len(questions)*len(readings), arms=ARM_K, export=export,
            common_threshold=proof["threshold"], zero_threshold=0, defect_masks_checked=len(per_view["full"]),
            cohort_file_sha256={name: cohort.files[name] for name in (
                "design_images.jsonl", "design_pairs.jsonl", "questions.jsonl", "model_requests.jsonl")},
            figure_fonts_sha256=fonts,
            code={str(path.relative_to(experiments)): spec.sha(path) for path in source_paths},
            files={p.name: dict(bytes=p.stat().st_size, sha256=spec.sha(p)) for p in sorted(stage.iterdir())},
        ))
        shutil.copytree(stage, args.output)
    print(f"{len(geometries)} coverage rows, {len(outcomes)} outcome rows. {export['matched_rows']}")
    print("evidence", spec.sha(args.output / "evidence.json"))


if __name__ == "__main__":
    main()
