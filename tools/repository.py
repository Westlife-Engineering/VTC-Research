"""Shared record formats for the repository maintenance commands."""

from contextlib import contextmanager
import os
import subprocess
from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
import re
from uuid import uuid4

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode


ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = {"project": ("projects", "正式项目"), "candidate": ("candidates", "候选方向"),
              "survey": ("surveys", "专题调研"), "archive": ("archive", "历史归档")}
STATUSES = {"active": "进行中", "pending": "待拍板", "paused": "暂缓",
            "completed": "已完成", "terminated": "已终止", "archived": "已归档"}
MILESTONES = {"not-run", "smoke-passed", "small-scale-eval-done", "bounded-repro-verified"}
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
EXPERIMENT_ID = re.compile(r"E[0-9]{3,}")
SHA256 = re.compile(r"[0-9a-f]{64}")
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[a-z0-9-]+-[0-9a-f]{32}")
METRIC_COLUMNS = ("run_id", "task", "split", "arm", "name", "value", "unit", "source")
PROVENANCE = ("git_commit", "config_hash", "command", "model_revision", "dataset_revision",
              "evaluator_revision", "hardware", "environment", "gpu_hours")


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate frontmatter keys instead of silently accepting the last value."""

    def construct_mapping(self, node, deep=False):
        if isinstance(node, MappingNode):
            self.flatten_mapping(node)
            seen = set()
            for key_node, _ in node.value:
                key = self.construct_object(key_node, deep=deep)
                if not isinstance(key, str) or key in seen:
                    raise ConstructorError(None, None, f"non-string or duplicate YAML key {key!r}",
                                           key_node.start_mark)
                seen.add(key)
        return super().construct_mapping(node, deep)


def frontmatter(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        raise ValueError(f"{path}: missing YAML frontmatter")
    end = lines.index("---", 1)
    try:
        metadata = yaml.load("\n".join(lines[1:end]), Loader=UniqueKeyLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError(f"{path}: expected frontmatter mapping")
    return metadata


def markdown(metadata, body):
    return f"---\n{yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True)}---\n\n{body}"


@contextmanager
def repository_lock(root):
    """Serialize metadata changes in this checkout; OS releases the lock on exit."""
    git_dir = subprocess.check_output(
        ["git", "rev-parse", "--absolute-git-dir"], cwd=root, text=True
    ).strip()
    lockfile = Path(git_dir) / "vtc-records.lock"
    with lockfile.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def write_new(path, content):
    """Create a record without overwriting a record from a competing process."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)


def iso_date(value):
    if type(value) is date:
        return value.isoformat()
    return date.fromisoformat(value).isoformat()


def topics(root):
    records = {}
    folders = dict((folder, category) for category, (folder, _) in CATEGORIES.items())
    for folder in sorted((root / "topics").iterdir()):
        if not folder.is_dir():
            continue
        if folder.name not in folders:
            raise ValueError(f"{folder}: unknown Topic category")
        for topic in sorted(folder.iterdir()):
            if not topic.is_dir():
                continue
            if not SLUG.fullmatch(topic.name) or topic.name in records:
                raise ValueError(f"{topic}: invalid or duplicate Topic ID")
            status = topic / "STATUS.md"
            info = frontmatter(status)
            if not (topic / "README.md").is_file():
                raise ValueError(f"{topic}: missing README.md")
            if info.get("topic_id") != topic.name or info.get("category") != folders[folder.name]:
                raise ValueError(f"{status}: topic_id or category disagrees with the directory")
            if info.get("status") not in STATUSES or info.get("execution_milestone") not in MILESTONES:
                raise ValueError(f"{status}: unknown status or execution_milestone")
            for key in ("title", "next_step"):
                if key in info and not isinstance(info[key], str):
                    raise ValueError(f"{status}: {key} must be text")
            for key in ("updated", "started"):
                if key in info or key == "updated":
                    try:
                        info[key] = iso_date(info.get(key))
                    except (TypeError, ValueError) as error:
                        raise ValueError(f"{status}: {key} must be an ISO date") from error
            records[topic.name] = (topic, info)
    return records


def experiments(topic):
    records = {}
    directory = topic / "experiments"
    if not directory.is_dir():
        return records
    for experiment in sorted(directory.iterdir()):
        if not experiment.is_dir():
            continue
        identifier, _, slug = experiment.name.partition("-")
        if not EXPERIMENT_ID.fullmatch(identifier) or not SLUG.fullmatch(slug) or identifier in records:
            raise ValueError(f"{experiment}: invalid or duplicate Experiment directory ID")
        readme = experiment / "README.md"
        info = frontmatter(readme)
        if info.get("experiment_id") != identifier or info.get("topic_id") != topic.name:
            raise ValueError(f"{readme}: experiment_id or topic_id disagrees with the directory")
        if not isinstance(info.get("title"), str) or not info["title"].strip():
            raise ValueError(f"{readme}: title is required")
        if not (experiment / "PLAN.md").is_file():
            raise ValueError(f"{experiment}: missing PLAN.md")
        records[identifier] = (experiment, info)
    if records and not (directory / "README.md").is_file():
        raise ValueError(f"{directory}: missing experiment index")
    return records


def new_run_id(host):
    if not SLUG.fullmatch(host):
        raise ValueError("host must be a lowercase slug such as gpu39")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{host}-{uuid4().hex}"


def json_object(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return record


def verify_run(path, record, experiment_id, root):
    def require(condition, message):
        if not condition:
            raise ValueError(f"{path}: {message}")

    run = record.get("run_id", "")
    legacy = isinstance(run, str) and run.startswith("legacy-")
    require(isinstance(run, str) and run == path.stem
            and (RUN_ID.fullmatch(run) or (legacy and SLUG.fullmatch(run))),
            "invalid run_id or filename")
    require(record.get("experiment_id") == experiment_id, "incorrect experiment_id")
    parents = record.get("parent_run_ids")
    require(isinstance(parents, list) and all(isinstance(parent, str) for parent in parents),
            "parent_run_ids must be a list of IDs")
    require(run not in parents and len(parents) == len(set(parents)), "invalid parent_run_ids")
    kind = record.get("kind")
    require(kind in {"inference", "evaluation", "score-only", "replay", "analysis", "historical"},
            "unknown run kind")
    require(kind != "score-only" or parents, "score-only Run requires a parent")
    require(record.get("status") in {"passed", "failed", "incomplete", "unknown"},
            "unknown run status")
    gap = record.get("historical_gap")
    require(not legacy or (isinstance(gap, str) and bool(gap.strip())),
            "historical registration requires an explicit historical_gap")
    uri = record.get("artifact_uri")
    require((isinstance(uri, str) and bool(uri.strip())) or (legacy and gap),
            "artifact_uri is required")
    for key in PROVENANCE:
        require(legacy or record.get(key) not in (None, ""), f"{key} is required for a new Run")
    if not legacy:
        if "working_tree_hash" in record and record["working_tree_hash"]:
            require(record.get("snapshot_uri"), "dirty Run requires a source snapshot URI")
        for key, pattern in (("git_commit", r"[0-9a-f]{40}"), ("config_hash", SHA256)):
            require(isinstance(record[key], str) and re.fullmatch(pattern, record[key]),
                    f"{key} must be a full Git SHA or SHA-256 respectively")
        hours = record["gpu_hours"]
        require(type(hours) in (int, float) and math.isfinite(hours) and hours >= 0,
                "gpu_hours must be a finite non-negative number")

    sources = record.get("source_records", [])
    require(isinstance(sources, list), "source_records must be a list of repository paths")
    for source in sources:
        require(isinstance(source, str) and source.strip(), "invalid source_records path")
        source_path = (root / source).resolve()
        require(not Path(source).is_absolute() and source_path.is_relative_to(root)
                and source_path.is_file(), f"source record missing or outside checkout: {source}")

    metrics = record.get("metrics", [])
    require(isinstance(metrics, list), "metrics must be a list")
    identities = set()
    for metric in metrics:
        require(isinstance(metric, dict), "metric must be an object")
        require(all(isinstance(metric.get(key, ""), str)
                    for key in ("name", "task", "split", "arm", "unit", "source")),
                "metric labels must be strings")
        number = metric.get("value")
        require(bool(metric.get("name")) and type(number) in (int, float) and math.isfinite(number),
                "metric requires a name and a finite number")
        identity = tuple(metric.get(key, "") for key in ("task", "split", "arm", "name", "unit"))
        require(identity not in identities, f"duplicate metric {identity}")
        identities.add(identity)
    require("acceptance" not in record or isinstance(record["acceptance"], dict),
            "acceptance must be an object")

    evidence = record.get("evidence", [])
    require(isinstance(evidence, list), "evidence must be a list")
    for item in evidence:
        require(isinstance(item, dict), "evidence entry must be an object")
        retention = item.get("retention")
        state = item.get("state")
        require(retention in {"key", "reproducible", "temporary"}, "unknown evidence retention")
        require(state in {"pending", "persisted", "available", "missing", "cleaned"},
                "unknown evidence state")
        require(item.get("uri") or (legacy and gap and state == "missing"), "evidence URI is required")
        require(retention != "key" or state != "cleaned", "key evidence must not be marked cleaned")
        if state == "persisted":
            require(isinstance(item.get("persistent_uri"), str)
                    and item["persistent_uri"].strip(), "persisted evidence requires a durable URI")
            require(isinstance(item.get("sha256"), str) and SHA256.fullmatch(item["sha256"]),
                    "persisted evidence requires a full SHA-256")
            require(type(item.get("size_bytes")) is int and item["size_bytes"] >= 0,
                    "persisted evidence requires its size in bytes")
            try:
                datetime.fromisoformat(item.get("verified_at"))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}: persisted evidence requires an ISO verification date") from error


def run_records(root, experiment, identifier):
    run_dir = experiment / "results" / "runs"
    for path in sorted(run_dir.glob("*.json")):
        record = json_object(path)
        verify_run(path, record, identifier, root)
        yield path, record
