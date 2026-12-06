"""Generate the portfolio, experiment indexes and Run summaries from their records."""

import argparse
from repository import repository_lock
import csv
from io import StringIO
import json
from pathlib import Path

from repository import (CATEGORIES, METRIC_COLUMNS, ROOT, STATUSES, experiments, run_records,
                        topics)


INDEX_START = "<!-- BEGIN GENERATED INDEX -->"
INDEX_END = "<!-- END GENERATED INDEX -->"
METRICS_START = "<!-- BEGIN GENERATED METRICS -->"
METRICS_END = "<!-- END GENERATED METRICS -->"


def cell(value):
    return str(value).replace("|", r"\|").replace("\r", "").replace("\n", " ")


def linked(title, url):
    label = cell(title).replace("[", r"\[").replace("]", r"\]")
    return f"[{label}]({url})"


def table(headers, rows):
    def row(values):
        return "| " + " | ".join(values) + " |"

    return "\n".join([row(headers), row(["---"] * len(headers)), *(row(values) for values in rows)])


def update_block(path, start, end, body):
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    if lines.count(start) != 1 or lines.count(end) != 1 or lines.index(start) > lines.index(end):
        raise ValueError(f"{path}: expected a single ordered block {start} … {end}")
    return "\n".join([*lines[:lines.index(start) + 1], "", body, "", *lines[lines.index(end):]]) + "\n"


def portfolio(records):
    sections = []
    for category, (_, title) in CATEGORIES.items():
        rows = []
        for topic, item in records.values():
            if item["category"] != category:
                continue
            target = topic.relative_to(topic.parents[1]).as_posix()
            rows.append([linked(item.get("title", topic.name), f"{target}/README.md"),
                         STATUSES[item["status"]], item.get("started", "—"), item["updated"],
                         item["execution_milestone"], cell(item.get("next_step") or "—"),
                         linked("STATUS", f"{target}/STATUS.md")])
        sections.append(f"## {title}（{len(rows)}）\n\n" + (table(
            ["课题", "处置", "立项", "更新", "实验里程碑", "下一步", "依据"], rows) if rows else "暂无课题。"))
    return "\n\n".join(sections)


def summaries(root, experiment, identifier, run_paths):
    results = experiment / "results"
    runs = []
    metric_rows = []
    acceptance = {}
    for path, run in run_records(root, experiment, identifier):
        run_id = run["run_id"]
        if run_id in run_paths:
            raise ValueError(f"{path}: Run ID already used by {run_paths[run_id][0]}")
        run_paths[run_id] = (path, run)
        runs.append(run)
        metric_rows.extend(dict(metric, run_id=run_id) for metric in run.get("metrics", []))
        if "acceptance" in run:
            acceptance[run_id] = run["acceptance"]

    outputs = {}
    if runs or results.is_dir():
        csv_buffer = StringIO(newline="")
        writer = csv.DictWriter(csv_buffer, METRIC_COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(metric_rows)
        outputs.update({
            results / "runs.jsonl": "".join(json.dumps(run, ensure_ascii=False, sort_keys=True,
                                                    allow_nan=False) + "\n" for run in runs),
            results / "metrics.csv": csv_buffer.getvalue(),
            results / "acceptance.json": json.dumps(acceptance, ensure_ascii=False, sort_keys=True,
                                                   indent=2, allow_nan=False) + "\n",
        })

    report = experiment / "REPORT.md"
    if report.is_file():
        content = report.read_text(encoding="utf-8")
        if METRICS_START in content or METRICS_END in content:
            columns = METRIC_COLUMNS[:-1]
            rows = [[cell(metric.get(column, "")) for column in columns] for metric in metric_rows]
            metric_table = table(list(columns), rows) if rows else "暂无登记指标。"
            outputs[report] = update_block(report, METRICS_START, METRICS_END, metric_table)
    return outputs


def generated_files(root):
    records = topics(root)
    index = root / "topics" / "README.md"
    outputs = {index: update_block(index, INDEX_START, INDEX_END, portfolio(records))}
    run_paths = {}
    for topic, _ in records.values():
        group = experiments(topic)
        index = topic / "experiments" / "README.md"
        if not index.is_file():
            continue
        rows = [[identifier, linked(info["title"], experiment.name + "/README.md"),
                 cell(info.get("stage") or "待填写"), cell(info.get("finding") or "—"),
                 cell(info.get("next_step") or "—")]
                for identifier, (experiment, info) in group.items()]
        listing = table(["ID", "实验", "状态", "核心结论", "下一步"], rows) if rows else "暂无实验。"
        outputs[index] = update_block(index, INDEX_START, INDEX_END, listing)
        for identifier, (experiment, _) in group.items():
            outputs.update(summaries(root, experiment, identifier, run_paths))
    for path, run in run_paths.values():
        for parent in run["parent_run_ids"]:
            if parent not in run_paths:
                raise ValueError(f"{path}: unknown parent Run {parent}")
    return outputs


def build(root, check=False):
    changed = []
    for path, expected in generated_files(root).items():
        if path.is_file() and path.read_text(encoding="utf-8") == expected:
            continue
        changed.append(path.relative_to(root).as_posix())
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(expected, encoding="utf-8", newline="\n")
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        root = args.root.resolve()
        with repository_lock(root):
            changed = build(root, args.check)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    for path in changed:
        print(("Out of date: " if args.check else "Generated: ") + path)
    return int(args.check and bool(changed))


if __name__ == "__main__":
    raise SystemExit(main())
