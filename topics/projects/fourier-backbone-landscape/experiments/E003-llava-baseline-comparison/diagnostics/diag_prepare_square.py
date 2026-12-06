"""ScienceQA input for the 267 square-image questions (CPU only).

The crop run of the first pass reused the archived padding answers of the square images because both
paths feed bit-identical tensors to the vision tower. A run on another attention implementation needs
those questions generated as well, so that a protocol variant can be scored on all 2,017 questions.
Writes ``diag-inputs/scienceqa-square/`` (``subset.parquet``, ``task.yaml``, ``utils.py`` link,
``plan.json``) and ``records/scienceqa-square-prep.json``; the plan is the padding path (mode ``control``).
"""

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "fourier-llava"))

import diag_common as common  # noqa: E402
from protocol import ASSETS, offline  # noqa: E402
from offline_tasks import native  # noqa: E402
from diag_prepare_scienceqa import N, VANILLA_RUN  # noqa: E402

TASK = "scienceqa_img_diag_square"
SOURCE = common.INPUTS / "scienceqa"
DEST = common.INPUTS / "scienceqa-square"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    if DEST.exists() or (common.RECORDS / "scienceqa-square-prep.json").exists():
        raise SystemExit(f"Refusing to overwrite {DEST}")
    offline()
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token
    from transformers import AutoTokenizer

    task = native("scienceqa_img")
    docs = task.test_docs()
    if len(docs) != N:
        raise ValueError("Unexpected ScienceQA-IMG test set")
    record = json.loads((common.RECORDS / "scienceqa-prep.json").read_text())
    square = [i for i in range(N) if record["documents"][i]["shape"] == "square"]
    if len(square) != 267 or any(not record["documents"][i]["pad_equals_crop"] for i in square):
        raise ValueError("The preparation record does not list 267 square questions with identical tensors")
    done = json.loads((VANILLA_RUN / "done.json").read_text())
    trace = {row["doc_id"]: row for row in common.lines(Path(done["path"]) / "trace.jsonl")}
    samples = {row["doc_id"]: row for row in common.lines(common.one(done["path"], "*_samples_*.jsonl"))}
    tokenizer = AutoTokenizer.from_pretrained(ASSETS / "models/liuhaotian/llava-v1.5-7b", use_fast=False)
    if tokenizer.pad_token_id != 0:
        raise ValueError("Unexpected pad token id")
    plan_docs = {}
    for j, i in enumerate(square):
        conv = conv_templates["vicuna_v1"].copy()
        conv.append_message(conv.roles[0], "<image>\n" + task.doc_to_text(docs[i]))
        conv.append_message(conv.roles[1], None)
        ids = tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        info = record["documents"][i]
        if (sha(ids.numpy().tobytes()) != trace[i]["prompt"] or sha(b"\x01" * ids.shape[0]) != trace[i]["mask"]
                or ids.shape[0] != trace[i]["prefill"] - 576 + 1 or info["pad_sha256"] != info["crop_sha256"]
                or samples[i]["input"] != task.doc_to_text(docs[i])):
            raise ValueError(f"Question {i} does not reproduce the archived input")
        plan_docs[str(j)] = dict(
            doc=i, replay=False,
            expect=dict(crop_pixels=info["crop_sha256"], pixels=info["pad_sha256"], prompt=trace[i]["prompt"],
                        mask=trace[i]["mask"], source_rgb=trace[i]["source_rgb"], size=trace[i]["size"],
                        max_new_tokens=trace[i]["max_new_tokens"], selector_text=trace[i]["selector_text"]))
    table = docs.data.table.take(square)
    if table.num_rows != 267 or any(row["question"] != docs[i]["question"] for row, i in zip(table.to_pylist(), square)):
        raise ValueError("The subset does not hold exactly the 267 square questions")
    DEST.mkdir(parents=True)
    parquet, yaml, utils = DEST / "subset.parquet", DEST / "task.yaml", DEST / "utils.py"
    pq.write_table(table, parquet)
    if pq.read_table(parquet).to_pylist() != table.to_pylist():
        raise ValueError("The written parquet differs from the planned documents")
    text = (SOURCE / "task.yaml").read_text()
    for old, new in (('task: "scienceqa_img_diag_crop"', f'task: "{TASK}"'),
                     (f"test: {SOURCE / 'subset.parquet'}", f"test: {parquet}")):
        if text.count(old) != 1:
            raise ValueError(f"Unexpected task file near {old!r}")
        text = text.replace(old, new)
    yaml.write_text(text)
    utils.symlink_to((SOURCE / "utils.py").resolve())
    plan = dict(task=TASK, arm="vanilla", mode="control", generation=common.GENERATION, docs=plan_docs)
    plan_path = DEST / "plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
    out = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), python=platform.python_version(), questions=len(square),
        purpose="the 267 square-image ScienceQA questions on the padding path; for protocol variants that "
                "have to be scored on all 2,017 questions (both paths feed the same tensor to a square image)",
        archived_pad=dict(correct=sum(bool(samples[i]["exact_match"]) for i in square), of=len(square)),
        checks=dict(archived_prompt_and_mask_digests_reproduced=267, tensors_identical_for_every_question=True),
        files=dict(parquet=str(parquet), parquet_sha256=common.digest(parquet), parquet_rows=table.num_rows,
                   task_yaml=str(yaml), task_yaml_sha256=common.digest(yaml),
                   native_utils_sha256=common.digest(utils.resolve()), plan=str(plan_path),
                   plan_sha256=common.digest(plan_path)),
        documents=[dict(question=j, doc_id=d["doc"]) for j, d in plan_docs.items()])
    (common.RECORDS / "scienceqa-square-prep.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    (DEST / "record.json").write_text((common.RECORDS / "scienceqa-square-prep.json").read_text())
    print(json.dumps({k: out[k] for k in ("questions", "archived_pad", "checks")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
