"""ScienceQA official-text input: the 32 whitespace-difference questions on the text of the 2023
evaluation (CPU only).

Writes ``diag-inputs/scienceqa-official/`` (``subset.parquet`` with an ``official_text`` column,
``task.yaml`` whose ``doc_to_text`` returns it, ``utils.py``, ``plan.json``) and
``records/scienceqa-official-prep.json``. The official text is the one the preparation record read from
the official question pack. The plan holds the prompt digest that the same template produces for that
text; the digest routine is checked first by reproducing the archived prompt and mask digests.

The padding and crop tensors of these questions are the verified ones of the preparation record, so
the plan carries both and every question is generated on both paths.
"""

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "fourier-llava"))

import diag_common as common  # noqa: E402
from protocol import ASSETS, offline  # noqa: E402
from offline_tasks import native  # noqa: E402
from diag_prepare_scienceqa import N, VANILLA_RUN  # noqa: E402

TASK = "scienceqa_img_diag_official"
SOURCE = common.INPUTS / "scienceqa"
DEST = common.INPUTS / "scienceqa-official"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    if DEST.exists() or (common.RECORDS / "scienceqa-official-prep.json").exists():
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
    rows = record["whitespace"]["rows"]
    if len(rows) != 32 or len({r["doc_id"] for r in rows}) != 32:
        raise ValueError("The preparation record does not list 32 distinct whitespace questions")
    done = json.loads((VANILLA_RUN / "done.json").read_text())
    trace = {row["doc_id"]: row for row in common.lines(Path(done["path"]) / "trace.jsonl")}
    if sorted(trace) != list(range(N)):
        raise ValueError("Archived trace does not cover the test set")
    # The wrapper builds the attention mask as input_ids.ne(pad_token_id): one byte per token for batch size 1.
    if any(trace[i]["mask"] != sha(b"\x01" * (trace[i]["prefill"] - 576 + 1)) for i in range(N)):
        raise ValueError("The archived attention masks are not all-ones masks of the prefill length")
    samples = {row["doc_id"]: row for row in common.lines(common.one(done["path"], "*_samples_*.jsonl"))}
    tokenizer = AutoTokenizer.from_pretrained(ASSETS / "models/liuhaotian/llava-v1.5-7b", use_fast=False)
    if tokenizer.pad_token_id != 0:
        raise ValueError("Unexpected pad token id")

    def ids_of(text):
        conv = conv_templates["vicuna_v1"].copy()
        conv.append_message(conv.roles[0], "<image>\n" + text)
        conv.append_message(conv.roles[1], None)
        return tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")

    plan_docs, kept, table_rows = {}, [], []
    for j, row in enumerate(rows):
        i = row["doc_id"]
        source = sha(docs[i]["image"].convert("RGB").tobytes())
        if source != record["documents"][i]["source_rgb"] or trace[i]["source_rgb"] != source:
            raise ValueError(f"Image of question {i} is not the archived one")
        native_ids = ids_of(row["native"])
        if (sha(native_ids.numpy().tobytes()) != trace[i]["prompt"]
                or native_ids.shape[0] != trace[i]["prefill"] - 576 + 1):
            raise ValueError(f"The digest routine does not reproduce the archived prompt of question {i}")
        official_ids = ids_of(row["official"])
        info = record["documents"][i]
        plan_docs[str(j)] = dict(
            doc=i, replay=True, official=row["official"],
            expect=dict(crop_pixels=info["crop_sha256"], pixels=info["pad_sha256"],
                        prompt=sha(official_ids.numpy().tobytes()), mask=sha(b"\x01" * official_ids.shape[0]),
                        source_rgb=source, size=[info["width"], info["height"]], max_new_tokens=16,
                        selector_text=None),
            tokens=dict(native=int(native_ids.shape[0]), official=int(official_ids.shape[0])))
        kept.append(i)
        table_rows.append(row["official"])
    table = docs.data.table.take(kept)
    if table.num_rows != 32 or any(row["question"] != docs[i]["question"] for row, i in zip(table.to_pylist(), kept)):
        raise ValueError("The subset does not hold exactly the 32 questions")
    table = table.append_column("official_text", pa.array(table_rows, type=pa.string()))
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
    utils.write_text(
        '"""The native ScienceQA-IMG helpers; the question text is the official one carried by the documents."""\n'
        "import importlib.util\n"
        "from pathlib import Path\n\n"
        'NATIVE = Path.home() / "vtc-envs/fourier-llava/env/lib/python3.10/site-packages/lmms_eval/tasks/scienceqa/utils.py"\n'
        'SPEC = importlib.util.spec_from_file_location("scienceqa_native_utils", NATIVE)\n'
        "NATIVE_MODULE = importlib.util.module_from_spec(SPEC)\n"
        "SPEC.loader.exec_module(NATIVE_MODULE)\n\n\n"
        "def sqa_doc_to_text(doc, lmms_eval_specific_kwargs=None):\n"
        '    return doc["official_text"]\n\n\n'
        "def sqa_doc_to_visual(doc):\n"
        "    return NATIVE_MODULE.sqa_doc_to_visual(doc)\n\n\n"
        "def sqa_doc_to_target(doc):\n"
        "    return NATIVE_MODULE.sqa_doc_to_target(doc)\n\n\n"
        "def sqa_process_results(doc, results):\n"
        "    return NATIVE_MODULE.sqa_process_results(doc, results)\n")
    plan = dict(task=TASK, arm="vanilla", mode="crop", generation=common.GENERATION, docs=plan_docs)
    plan_path = DEST / "plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n")

    # The task as lmms-eval builds it from the new directory: 32 documents on the official text.
    from lmms_eval.tasks import TaskManager, get_task_dict
    built = get_task_dict([TASK], task_manager=TaskManager(include_path=str(DEST), model_name="diag"))[TASK]
    test = built.test_docs()
    texts = [built.doc_to_text(doc) for doc in test]
    if (test.num_rows != 32 or texts != table_rows
            or [built.doc_to_target(doc) for doc in test] != [task.doc_to_target(docs[i]) for i in kept]
            or any(sha(ids_of(t).numpy().tobytes()) != plan_docs[str(k)]["expect"]["prompt"] for k, t in enumerate(texts))):
        raise ValueError("lmms-eval does not build the official text from the new task directory")

    shapes = {s: sum(record["documents"][i]["shape"] == s for i in kept) for s in common.STRATA}
    out = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), python=platform.python_version(),
        purpose="the 32 whitespace-difference questions with the text of LLaVA@ce1aa08d "
                "llava/eval/model_vqa_science.py (--single-pred-prompt), padding and centre crop",
        questions=len(kept), shapes=shapes, square_pad_equals_crop=sum(record["documents"][i]["pad_equals_crop"] for i in kept),
        archived_native=dict(correct=sum(bool(samples[i]["exact_match"]) for i in kept), of=len(kept)),
        tokens=dict(native_min=min(d["tokens"]["native"] for d in plan_docs.values()), native_max=max(d["tokens"]["native"] for d in plan_docs.values()),
                    official_min=min(d["tokens"]["official"] for d in plan_docs.values()), official_max=max(d["tokens"]["official"] for d in plan_docs.values()),
                    official_shorter_than_native=sum(d["tokens"]["official"] < d["tokens"]["native"] for d in plan_docs.values())),
        checks=dict(archived_prompt_digest_reproduced=32, archived_mask_is_all_ones_for_all_documents=N,
                    images_equal_the_archived_source=True, lmms_eval_builds_the_official_text=True),
        official_pack=record["whitespace"]["official"],
        files=dict(parquet=str(parquet), parquet_sha256=common.digest(parquet), parquet_rows=table.num_rows,
                   task_yaml=str(yaml), task_yaml_sha256=common.digest(yaml), utils=str(utils),
                   utils_sha256=common.digest(utils), native_utils_sha256=common.digest(
                       Path.home() / "vtc-envs/fourier-llava/env/lib/python3.10/site-packages/lmms_eval/tasks/scienceqa/utils.py"),
                   plan=str(plan_path), plan_sha256=common.digest(plan_path)),
        documents=[dict(question=j, doc_id=d["doc"], replay=d["replay"], tokens=d["tokens"]) for j, d in plan_docs.items()])
    (common.RECORDS / "scienceqa-official-prep.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    (DEST / "record.json").write_text((common.RECORDS / "scienceqa-official-prep.json").read_text())
    print(json.dumps({k: out[k] for k in ("questions", "shapes", "square_pad_equals_crop", "archived_native", "tokens", "checks")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
