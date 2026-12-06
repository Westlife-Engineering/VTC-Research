"""Shared loaders and native re-scoring for the acceptance audits."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.append(str(HERE))
sys.path.append(str(HERE.parent / "E002-llava-fourier-budget-sweep"))

from protocol import offline

offline()

COUNTS = {"gqa": 12578, "scienceqa_img": 2017, "ocrbench": 1000, "docvqa_val": 5349}
METRIC = {"gqa": "exact_match", "scienceqa_img": "exact_match", "ocrbench": "ocrbench_accuracy",
          "docvqa_val": "anls"}
ARMS = ("vanilla", "f144", "mqt", "tokenpacker", "visionzip", "cdpruner")
OLD = Path("~/vtc-runs/fourier-llava/five-arm-turing-pair-v2").expanduser()
OLD_REFCOCO = Path("~/vtc-runs/fourier-llava/refcoco-val-v1").expanduser()
DEFAULT_OUTPUT = Path("~/vtc-runs/other-algorithms-baselines").expanduser()
OLD_UNITS = {
    "gqa": "calibrate-{arm}-gqa-12578",
    "scienceqa_img": "calibrate-{arm}-scienceqa_img-2017",
    "ocrbench": "extend-{arm}-ocrbench-1000",
    "docvqa_val": "extend-{arm}-docvqa_val-5349",
}
_TASKS = {}


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def one(folder, pattern):
    found = sorted(folder.rglob(pattern))
    if len(found) != 1:
        raise ValueError(f"Expected one {pattern} in {folder}, found {len(found)}")
    return found[0]


def answer(row):
    value = row["filtered_resps"]
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, str):
        raise ValueError(f"Malformed answer for doc {row['doc_id']}")
    return value


def by_doc(rows):
    indexed = {int(row["doc_id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate doc_id")
    return indexed


class Run:
    """One accepted lmms-eval attempt of a single task."""

    def __init__(self, task, done):
        self.task = task
        self.done = done
        self.folder = Path(done["path"])
        self.report = json.loads(one(self.folder, "*_results.json").read_text())
        self.samples = by_doc(lines(one(self.folder, f"*_samples_{task}.jsonl")))
        self.trace = by_doc([row for row in lines(self.folder / "trace.jsonl")
                             if row.get("task", task) == task])
        self.ids = sorted(self.samples)
        if self.ids != sorted(self.trace):
            raise ValueError(f"{self.folder}: trace and sample doc IDs differ")
        if self.ids != list(range(len(self.ids))):
            raise ValueError(f"{self.folder}: doc IDs are not the contiguous native prefix")
        self.reported = {key: float(value) for key, value in self.report["results"][task].items()
                         if key.endswith(",none") and "_stderr" not in key
                         and isinstance(value, (int, float))}

    def inputs(self, i):
        row = self.trace[i]
        budget = row["options"]["max_new_tokens"] if "options" in row else row["max_new_tokens"]
        return [i, self.samples[i]["target"], row["source_rgb"], row["pixels"], row["prompt"],
                row["mask"], budget]

    def signature(self):
        pieces = [self.inputs(i) for i in range(len(self.ids))]
        return hashlib.sha256(json.dumps(pieces, sort_keys=True).encode()).hexdigest()

    def logged_score(self):
        metrics = self.done.get("scores", {}).get(self.task, {}).get("metrics", {})
        return metrics.get(METRIC[self.task] + ",none")


def scorer(task):
    if task not in _TASKS:
        from offline_tasks import native

        obj = native(task)
        docs = obj.test_docs()
        if "image" in docs.column_names:
            docs = docs.remove_columns("image")
        _TASKS[task] = obj, [dict(row) for row in docs]
    return _TASKS[task]


def rescore(task, doc_id, text):
    obj, docs = scorer(task)
    return obj.process_results(docs[doc_id], [text])[METRIC[task]]


def scalar(task, value):
    return float(value["score"]) if task == "ocrbench" else float(value)


def aggregate(task, values):
    return sum(values) / 1000 if task == "ocrbench" else sum(values) / len(values)


def close(a, b):
    return a is not None and b is not None and abs(float(a) - float(b)) < 1e-9
