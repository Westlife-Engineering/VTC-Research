"""Export pinned wall-time health sensitivity comparisons and one Chinese figure."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from health_sensitivity import METRICS, PARTITIONS, POINT, point_comparison, source_summary
from ivt.spec import sha
from real_eval.stimuli import DESIGN_SHA
from real_eval.time_export import ARMS, LENGTHS, digest, fingerprint
from real_eval.time_inputs import expected
from real_eval.timewave import DIRECTIONS, ROLES
from time_figures import BANDS, GRAY, LABELS, MUTED, ORANGE, TEAL, canvas, extent, finish, value_axis
from timed_tables import pinned, require

SCHEMA = "realiad-e001-health-sensitivity-v1"
FIELDS = ("scope", "edge", "candidate", "projection", "suite")
BATCH_COUNTS = {"main": (36, 36, 35, 35), "quick": (24,)}
ATTEMPT_TYPES = ("accepted", "health-rejected", "failed-or-incomplete", "non-health-pair-defect")
NATURAL_REASONS = ("timed-request-flagged", "warmup-flag-or-counter", "rejected-by-other-length")
ROUTE_ORDER = {arm: i for i, arm in enumerate(ARMS)}


def indexed(rows, key):
    result = {key(row): row for row in rows}
    require(len(rows) == len(result), "duplicate health evidence row")
    return result


def group(row):
    return tuple(row[key] for key in FIELDS)


def arms(attempt):
    paired = {arm["role"]: arm for arm in attempt["arms"]}
    require(tuple(paired) == ROLES[attempt["direction"]] and len(attempt["arms"]) == 2,
            "complete attempt changed its arm order")
    full, candidate = (paired[role] for role in ("full", "candidate"))
    require(full["device"] == candidate["device"] and full["device"].startswith("GPU-"),
            "complete attempt used different physical cards")
    for arm in paired.values():
        require(arm["launcher_status"] == "complete" and set(arm["health"]) == set(map(str, LENGTHS)),
                "complete attempt is missing retained lengths")
        fingerprint(arm["exit_sha256"])
    return full, candidate


def rejected_lengths(pair):
    return tuple(n for n in LENGTHS if any(not arm["health"][str(n)]["clean"] for arm in pair))


def selection(entry, direction):
    attempts = [a for a in entry["attempts"] if a["direction"] == direction]
    first = next((a for a in attempts if a["classification"] in ATTEMPT_TYPES[:2]), None)
    accepted = [a for a in attempts if a["classification"] == "accepted"]
    state = entry["directions"][direction]
    require(len(accepted) <= 1 and state["first_complete_diagnostic_only"] is True
            and state["first_complete_attempt"] == (first["number"] if first else None)
            and state["accepted_attempt"] == (accepted[0]["number"] if accepted else None),
            "the first complete or accepted attempt disagrees with the ledger")
    closed = arms(accepted[0]) if accepted else None
    initial = arms(first) if first else None
    require(not closed or (accepted[0]["status"] == "accepted" and not rejected_lengths(closed)),
            "health-rejected batch cannot be counted as accepted")
    lengths = indexed(state["lengths"], lambda row: row["fixed"])
    require(lengths.keys() == set(LENGTHS), "incomplete direction lengths")
    same_card = bool(initial and closed and initial[0]["device"] == closed[0]["device"])
    for row in lengths.values():
        a, b = row["first_complete_diagnostic"], row["accepted"]
        require(bool(a) == bool(first) and bool(b) == bool(accepted)
                and (not row["comparable"] or same_card)
                and row["point_comparison"] == (point_comparison(a, b) if row["comparable"] else None),
                "inconsistent comparison or cross-card selection")
        for stats in (a, b):
            if stats:
                require(stats["requests"] == BATCH_COUNTS[entry["unit"]["scope"]][entry["unit"]["shard"]],
                        "direction request denominator differs from the frozen shard")
    return closed, lengths


def unit_rows(report, quick):
    units = report["units"]
    coverage = {tuple(entry["unit"][key] for key in ("scope", "edge", "shard", *FIELDS[2:]))
                for entry in units}
    needed = expected("quick" if quick else "wall")
    require(len(coverage) == len(units) and bool(units) and coverage <= needed and (quick or coverage == needed),
            "health evidence does not cover the required wall panel")
    directed, cards = defaultdict(dict), defaultdict(Counter)
    counted = Counter()
    devices, selected_paths = {}, set()
    paths_in_wave = {row["path"] for row in report["waves"]}
    for entry in units:
        unit = entry["unit"]
        attempts = entry["attempts"]
        require(set(entry["directions"]) == set(DIRECTIONS) and unit["lengths"] == list(LENGTHS)
                and [a["number"] for a in attempts] == list(range(1, len(attempts) + 1))
                and all(a["direction"] in DIRECTIONS and a["classification"] in ATTEMPT_TYPES for a in attempts)
                and unit["gpu"] in range(8)
                and (quick or entry["state"] == "complete"),
                "unit is incomplete or its attempt ledger disagrees")
        fingerprint(entry["state_sha256"])
        card = cards[unit["edge"], unit["gpu"], unit["projection"]]
        card["expected_directions"] += len(DIRECTIONS)
        card["attempts"] += len(attempts)
        for row in attempts:
            require(row["wave"] in paths_in_wave, "attempt points outside the pinned leaf ancestry")
            fingerprint(row["unit_state_sha256"])
            kind = row["classification"]
            card[kind] += 1
            counted[kind] += 1
            if kind == "health-rejected":
                batch = arms(row)
                bad = rejected_lengths(batch)
                reason = ("timed-request-flagged" if any(a["health"]["0"]["warning_rows"]["timed"] for a in batch)
                          else "warmup-flag-or-counter" if 0 in bad else "rejected-by-other-length")
                require(row["status"] == "failed" and bad and set(bad) == set(row["observed_unhealthy_lengths"])
                        and row["natural_health"] == reason, "health rejection classification differs from its arms")
                card.update(f"unhealthy_{fixed}" for fixed in bad)
                card[reason] += 1
        for direction in DIRECTIONS:
            accepted, lengths = selection(entry, direction)
            require(quick or accepted, "main has an unaccepted wall direction")
            if accepted:
                device = accepted[0]["device"]
                require(devices.setdefault(unit["gpu"], device) == device, "physical card differs across accepted directions")
                for arm in accepted:
                    require(arm["path"] not in selected_paths, "reused accepted launcher output")
                    selected_paths.add(arm["path"])
            card["first_complete_directions"] += bool(lengths[0]["first_complete_diagnostic"])
            card["comparable_natural_directions"] += bool(lengths[0]["comparable"])
            card["accepted_requests_per_arm_per_length"] += lengths[0]["accepted"]["requests"] if accepted else 0
            directed[group(unit)][unit["shard"], direction] = (accepted, lengths)
    require(counted == report["attempt_counts"], "attempt totals disagree with the health evidence")
    natural = {reason: sum(card[reason] for card in cards.values()) for reason in NATURAL_REASONS}
    require({key: n for key, n in natural.items() if n} == report["natural_health_of_rejected"],
            "natural rejection total differs from the health evidence")
    for n in LENGTHS:
        require(int(report["health_rejected_by_length"].get(str(n), 0)) ==
                sum(card[f"unhealthy_{n}"] for card in cards.values()), "unhealthy workload total differs")
    return directed, cards


def check_receipts(source, slots, key):
    pairs = []
    for (shard, direction), (batch, _) in sorted(slots.items()):
        if batch:
            full, candidate = batch
            pairs.append(dict(shard=shard, direction=direction, gpu=["gpu41", full["device"]],
                              full=full["path"], candidate=candidate["path"],
                              full_exit_sha256=full["exit_sha256"], candidate_exit_sha256=candidate["exit_sha256"]))
    require(source["complete"] is True and not source["missing"]
            and len(pairs) == len(slots) == len(source["pairs"])
            and pairs == [{k: row[k] for k in pair} for row, pair in zip(source["pairs"], pairs, strict=True)],
            f"accepted paths, receipts or cards differ from timescore at {key}")
    return digest(source)


def check_points(accepted, source, part, key):
    expected = source["subsets"][part]["all"]
    match = {k: expected[k] for k in ("requests", "unique_questions", "objects", "categories")}
    for metric in METRICS:
        match[metric] = {field: expected[metric][field] for field in ("p50_ratio", "p95_ratio")}
        match[metric].update({role: expected[role][metric] for role in ("full", "candidate")})
    match["output_ids"] = {role: expected[role]["output_ids"] for role in ("full", "candidate")}
    require(accepted == match, f"accepted points or denominators differ from timescore at {key}/{part}")
    if key[0] == "main" and key[3] == "last" and key[-1] == 0 and part == "both":
        require(source["provisional_latency_checks"]["p50_at_least_10pct"] ==
                (accepted["e2e"]["p50_ratio"] <= POINT), "timescore point threshold differs")


def comparison_rows(report, official, directed):
    aggregated = indexed(report["aggregates"], lambda row: (*group(row), row["fixed"]))
    require(aggregated.keys() == {(*g, fixed) for g, fixed in product(directed, LENGTHS)},
            "missing aggregate projection or generation length")
    rows = []
    for key, record in sorted(aggregated.items()):
        g, fixed = key[:-1], key[-1]
        slots = directed[g]
        accepted_count = sum(bool(batch) for batch, _ in slots.values())
        source = official[key] if accepted_count else None
        receipt = check_receipts(source, slots, key) if source else None
        require(set(record["point_comparison"]) == set(PARTITIONS)
                and set(record["accepted"]) == (set(PARTITIONS) if source else set())
                and set(record["first_complete_diagnostic"]) in (set(PARTITIONS), set()),
                "aggregate partitions or accepted coverage disagree")
        for part in PARTITIONS:
            a, b = (record[field].get(part) for field in ("first_complete_diagnostic", "accepted"))
            pairs = [(batch, lengths[fixed]) for (_, d), (batch, lengths) in slots.items() if part in ("both", d)]
            comparable = sum(bool(row["comparable"]) for _, row in pairs)
            official_pairs = sum(bool(batch) for batch, _ in pairs)
            diagnostic_pairs = sum(bool(row["first_complete_diagnostic"]) for _, row in pairs)
            check = record["point_comparison"][part]
            if b:
                check_points(b, source, part, key)
            if a:
                require(diagnostic_pairs == len(pairs) and
                        a["requests"] == sum(row["first_complete_diagnostic"]["requests"] for _, row in pairs),
                        "first complete aggregate denominator differs from its directions")
            require(check == point_comparison(a, b) and (check is None or comparable == len(pairs)),
                    "aggregate crossing labels include unmatched or cross-card directions")
            base = dict(zip(FIELDS, g, strict=True), fixed=fixed, direction=part, expected_directions=len(pairs),
                        diagnostic_directions=diagnostic_pairs, accepted_directions=official_pairs,
                        comparable_directions=comparable, same_card_comparison=check is not None,
                        defects=" | ".join(record["defects"]), timescore_group_sha256=receipt)
            for prefix, data in (("diagnostic", a), ("accepted", b)):
                base.update(point_columns(prefix, data))
            base.update(crossed_0_90=check["crossed_10pct_point"] if check else None,
                        accepted_p50_at_most_0_90=b["e2e"]["p50_ratio"] <= POINT if b else None,
                        p50_ratio_delta_pp=(b["e2e"]["p50_ratio"] - a["e2e"]["p50_ratio"]) * 100 if check else None)
            rows.append(base)
    return rows


def point_columns(prefix, data):
    result = {f"{prefix}_requests_per_arm": data["requests"] if data else None}
    for metric in METRICS:
        for quantile in ("p50", "p95"):
            ratio = f"{quantile}_ratio"
            if data:
                metrics = data[metric]
                f, c, value = metrics["full"][quantile], metrics["candidate"][quantile], metrics[ratio]
                require(all(math.isfinite(n) and n > 0 for n in (f, c, value))
                        and math.isclose(value, c / f, rel_tol=1e-12), "invalid timing quantile or ratio")
            result[f"{prefix}_{metric}_{ratio}"] = data[metric][ratio] if data else None
            if metric == "e2e":
                for role in ("full", "candidate"):
                    result[f"{prefix}_{role}_{metric}_{quantile}_ms"] = data[metric][role][quantile] if data else None
    return result


def card_rows(cards):
    totals = defaultdict(Counter)
    for (edge, gpu, _), counts in cards.items():
        totals[edge, gpu, "both"].update(counts)
    fields = ("expected_directions", "first_complete_directions", "comparable_natural_directions",
              "accepted_requests_per_arm_per_length", "attempts", *ATTEMPT_TYPES, *NATURAL_REASONS,
              *(f"unhealthy_{fixed}" for fixed in LENGTHS))
    return [dict(edge=edge, gpu_index=gpu, projection=proj,
                 **{key.replace("-", "_"): counts[key] for key in fields})
            for (edge, gpu, proj), counts in sorted((cards | totals).items())]


def focused(rows):
    selected = [row for row in rows if (row["projection"], row["fixed"], row["direction"]) == ("last", 0, "both")]
    require(bool(selected), "no natural last-projection comparison")
    return sorted(selected, key=lambda row: (row["edge"], ROUTE_ORDER[row["candidate"]]))


def coverage_summary(rows):
    comparable = [r for r in rows if r["same_card_comparison"]]
    crossed = [r for r in comparable if r["crossed_0_90"]]
    return dict(candidates=len(rows), accepted_candidates=sum(bool(r["accepted_directions"]) for r in rows),
                comparable_candidates=len(comparable), crossed_0_90=len(crossed),
                crossed_toward_at_or_below_0_90=sum(r["accepted_p50_at_most_0_90"] for r in crossed),
                crossed_toward_above_0_90=sum(not r["accepted_p50_at_most_0_90"] for r in crossed),
                max_abs_p50_ratio_delta_pp=max((abs(r["p50_ratio_delta_pp"]) for r in comparable), default=None),
                accepted_at_or_below_0_90=sum(r["accepted_p50_at_most_0_90"] is True for r in rows),
                accepted_directions=sum(r["accepted_directions"] for r in rows),
                expected_directions=sum(r["expected_directions"] for r in rows),
                accepted_requests_per_arm=sum(r["accepted_requests_per_arm"] or 0 for r in rows))


def candidate_label(row):
    arm = row["candidate"]
    if arm in LABELS and row["edge"] == 672:
        method, kept = LABELS[arm]
        return f"{method} · {kept}"
    if arm.startswith("resize-"):
        return f"缩图 ×{arm.removeprefix('resize-')}"
    return arm.replace("prefix-", "Prefix 1/")


def draw(rows, out, fonts, quick):
    from curve_figures import configure
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    configure(fonts)
    counts = coverage_summary(rows)
    summary = (f'跨 0.90 线 {counts["crossed_0_90"]} / {counts["comparable_candidates"]} 个可比候选  ·  '
               f'正式接受 {counts["accepted_directions"]} / {counts["expected_directions"]} 个分片方向')
    height = max(3.75, 2.7 + .295 * len(rows))
    fig = canvas(plt, "健康筛选与自然生成时延", summary,
                 "首次完整值仅用于诊断  ·  连接线表示同卡同题对照  ·  ≤0.90 对应 E2E P50 至少下降 10%",
                 height, tag="快检验证" if quick else "主墙钟 · 末位投影")
    ax = fig.add_axes([.245, .83 / height, .54, (height - 2.37) / height])
    sizes = [r[k] for r in rows for k in ("diagnostic_e2e_p50_ratio", "accepted_e2e_p50_ratio") if r[k] is not None]
    value_axis(ax, extent([POINT, *sizes]), ref=POINT)
    ax.set(xlabel="E2E P50 比值（候选 / Full）", ylim=(len(rows)-.45, -.56),
           yticks=range(len(rows)), yticklabels=[candidate_label(r) for r in rows])
    ax.tick_params(axis="y", pad=8)
    fig.legend(handles=[
        Line2D([], [], marker="o", linestyle="", color=ORANGE, markerfacecolor="white", label="首次完整 · 诊断"),
        Line2D([], [], marker="o", linestyle="", color=TEAL, label="正式接受"),
        Line2D([], [], linestyle="--", color=GRAY, label="0.90 参考线"),
    ], loc="upper left", bbox_to_anchor=(.046, 1 - 1.15 / height), ncol=3, frameon=False)
    ax.text(1.08, 1.02, "正式 − 诊断", transform=ax.transAxes, ha="left", color=MUTED, weight="bold")
    for i, row in enumerate(rows):
        a, b = (row[f"{v}_e2e_p50_ratio"] for v in ("diagnostic", "accepted"))
        if i % 2 == 0:
            ax.axhspan(i-.47, i+.47, color=BANDS, lw=0, zorder=0)
        if row["same_card_comparison"]:
            ax.plot([a, b], [i, i], color=ORANGE if row["crossed_0_90"] else GRAY, lw=1.6, zorder=2)
        if a is not None:
            ax.scatter(a, i, s=41, facecolor="white", edgecolor=ORANGE, linewidth=1.4, zorder=3)
        if b is not None:
            ax.scatter(b, i, s=17, color=TEAL, zorder=4)
        delta = row["p50_ratio_delta_pp"]
        ax.text(1.12, i, "—" if delta is None else f"{delta:+.2f} pp", transform=ax.get_yaxis_transform(),
                ha="left", va="center", color=ORANGE if row["crossed_0_90"] else MUTED, size=10)
    finish(plt, fig, out, "natural-p50.png")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(health_file, health_sha, timescore, timescore_sha, output, fonts, *, quick=False):
    report = json.loads(pinned(health_file, health_sha))
    require((report["schema"], report["diagnostic_only"], report["design_sha256"]) == (SCHEMA, True, DESIGN_SHA)
            and report["source"]["sha256"] == timescore_sha, "invalid or mismatched health and timescore receipts")
    for key in ("leaf_sha256", "analyzer_sha256"):
        fingerprint(report[key])
    waves = indexed(report["waves"], lambda row: row["path"])
    require(report["waves"][0] == {"path": report["leaf"], "sha256": report["leaf_sha256"]},
            "health evidence leaf receipt differs from its ancestry")
    for wave in waves.values():
        fingerprint(wave["sha256"])
    official, issues = source_summary(timescore, timescore_sha, SimpleNamespace(sha=DESIGN_SHA))
    require(report["source"]["issues"] == issues, "timescore issues differ from the health evidence")
    directed, cards = unit_rows(report, quick)
    rows = comparison_rows(report, official, directed)
    on_cards, natural = card_rows(cards), focused(rows)
    require(output.parent.is_dir() and not output.exists(), "use a new output directory in an existing parent")
    from curve_figures import FONT

    with TemporaryDirectory(prefix=".health-tables-", dir=output.parent) as scratch:
        stage = Path(scratch) / "publication"
        stage.mkdir()
        write_csv(stage / "comparisons.csv", rows)
        write_csv(stage / "card-health.csv", on_cards)
        draw(natural, stage, fonts, quick)
        files = {path.name: dict(sha256=sha(path), bytes=path.stat().st_size) for path in sorted(stage.iterdir())}
        proof = dict(schema="realiad-e001-health-publication-v1", diagnostic_only=True, scope=natural[0]["scope"],
                     design_sha256=report["design_sha256"], health_sha256=health_sha, timescore_sha256=timescore_sha,
                     leaf_sha256=report["leaf_sha256"], analyzer_sha256=report["analyzer_sha256"],
                     exporter_sha256=sha(Path(__file__)), font_sha256=FONT, files=files,
                     natural_last=coverage_summary(natural), rows=dict(comparisons=len(rows), card_health=len(on_cards)))
        with (stage / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(proof, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        require(not output.exists(), "use a new output directory")
        stage.rename(output)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("health", type=Path)
    parser.add_argument("health_sha256")
    parser.add_argument("--timescore-summary", required=True, nargs=2, metavar=("SUMMARY", "SHA256"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fonts", required=True, type=Path)
    parser.add_argument("--quick", action="store_true", help="export an explicitly selected closed Quick leaf")
    args = parser.parse_args()
    source, source_sha = args.timescore_summary
    export(args.health, args.health_sha256, Path(source), source_sha, args.output, args.fonts, quick=args.quick)


if __name__ == "__main__":
    main()
