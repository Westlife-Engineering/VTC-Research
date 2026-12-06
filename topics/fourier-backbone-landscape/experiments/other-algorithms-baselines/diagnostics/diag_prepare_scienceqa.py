"""ScienceQA-IMG centre-crop preparation on CPU.

Classifies the 2,017 image questions by image shape, runs the padding path of this round and the
2023-10-11 LLaVA path (``image_processor.preprocess`` on the stored image) for every question, checks
the padding tensors against the archived trace, re-identifies the whitespace-difference questions
against the official question pack, and builds the offline task input for the crop run.

Usage: diag_prepare_scienceqa.py <eval.zip>/scienceqa/llava_test_CQM-A.json
"""

import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import CLIPImageProcessor
from transformers.image_transforms import (center_crop, get_resize_output_image_size, normalize, rescale,
                                           resize)
from transformers.image_utils import to_numpy_array

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "fourier-llava"))

import diag_common as common  # noqa: E402
from protocol import ASSETS, offline  # noqa: E402
from offline_tasks import native  # noqa: E402

TASK = "scienceqa_img_diag_crop"
N = 2017
INSTRUCTION = "\nAnswer with the option's letter from the given choices directly."
VANILLA_RUN = common.RUNS / "full-scienceqa/vanilla/quality-scienceqa_img"
# BENCHMARK-AUDIT-GPU39.md §4 records this SHA-256 for the ScienceQA question book in the official eval.zip.
OFFICIAL_SHA = "a2dc5ea9fba561b0d0d8ecc80e688d3b0e1ff308e06c4f4f94cff86b20ec2f0a"
OFFICIAL_SOURCE = dict(
    pack="scienceqa/llava_test_CQM-A.json",
    container="eval.zip linked from LLaVA@c121f0432da27facab705978f83c4ada465e46fd docs/Evaluation.md",
    obtained="2026-12-06 from the HF dataset mirror Xiaodong/LLaVA-1.5-Eval, revision "
             "50547ed80a7844484d2849431144225841b9e935",
    container_sha256="2df36a33e3d3947d3e351e627449ee7cc7725d69ecc8dcbb2103d90172fbe17a",
    container_bytes=23220729,
    same_member_in=["ej2/llava_eval@feaec1e63992f308182ae404cf3be2e0cdec1774",
                    "snorfyang/llava-eval@0d3eec756d948c0c80ba8af21e3ad49fad44874d"],
    member_sha256=OFFICIAL_SHA)


def sha(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def official_questions(path):
    """Image questions of the official pack in pack order, with the text the 2023 script builds."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != OFFICIAL_SHA:
        raise ValueError("The question book is not the official eval.zip member")
    rows = [row for row in json.loads(data) if "image" in row]
    human = [row["conversations"][0]["value"] for row in rows]
    return [dict(id=row["id"], image=row["image"], label=row["conversations"][1]["value"],
                 # model_vqa_science.py@ce1aa08d: replace('<image>', '').strip(), then --single-pred-prompt
                 text=value.replace("<image>", "").strip() + INSTRUCTION, raw=value)
            for row, value in zip(rows, human)], len(data)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    record_path = common.RECORDS / "scienceqa-prep.json"
    if record_path.exists():
        raise SystemExit(f"Refusing to overwrite {record_path}")
    offline()
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token
    from transformers import AutoTokenizer

    task = native("scienceqa_img")
    docs = task.test_docs()
    if len(docs) != N or docs.column_names[0] != "image":
        raise ValueError("Unexpected ScienceQA-IMG test set")
    clip_dir = ASSETS / "models/openai/clip-vit-large-patch14-336"
    processor = CLIPImageProcessor.from_pretrained(clip_dir)
    config = json.loads((ASSETS / "models/liuhaotian/llava-v1.5-7b/config.json").read_text())
    if config["image_aspect_ratio"] != "pad":
        raise ValueError("The accepted checkpoint does not use padding")
    settings = SimpleNamespace(**config)
    done = json.loads((VANILLA_RUN / "done.json").read_text())
    if done["state"] != "passed" or done["arm"] != "vanilla":
        raise ValueError("Vanilla ScienceQA unit was not accepted")
    trace = {row["doc_id"]: row for row in common.lines(Path(done["path"]) / "trace.jsonl")}
    if sorted(trace) != list(range(N)):
        raise ValueError("Archived trace does not cover the test set")
    samples = {row["doc_id"]: row for row in common.lines(common.one(done["path"], "*_samples_*.jsonl"))}

    fields = ("size", "crop_size", "do_resize", "do_center_crop", "do_normalize", "do_convert_rgb", "resample",
              "image_mean", "image_std", "rescale_factor")
    processor_config = {key: getattr(processor, key, None) for key in fields}
    if processor_config["resample"] == 3:
        processor_config["resample"] = "3 (PIL Image.BICUBIC)"
    rows, affected = [], []
    for i in range(N):
        raw = docs[i]["image"]
        rgb = raw.convert("RGB")
        pad = process_images([rgb], processor, settings).to(torch.float16)
        crop = processor.preprocess(raw, return_tensors="pt")["pixel_values"].to(torch.float16)
        crop_rgb = processor.preprocess(rgb, return_tensors="pt")["pixel_values"].to(torch.float16)
        if tuple(pad.shape) != (1, 3, 336, 336) or tuple(crop.shape) != (1, 3, 336, 336):
            raise ValueError(f"Unexpected pixel shapes for doc {i}")
        if sha(pad) != trace[i]["pixels"]:
            raise ValueError(f"Padding tensor of doc {i} differs from the archived trace")
        width, height = rgb.size
        height_r, width_r = get_resize_output_image_size(to_numpy_array(raw), size=processor.size["shortest_edge"],
                                                         default_to_square=False)
        left, top = (width_r - 336) // 2, (height_r - 336) // 2
        manual = normalize(rescale(center_crop(resize(to_numpy_array(raw), (height_r, width_r), Image.BICUBIC),
                                                (336, 336)), processor.rescale_factor),
                           processor.image_mean, processor.image_std)
        manual = torch.from_numpy(manual.transpose(2, 0, 1).copy()).to(torch.float16)[None]
        row = dict(
            doc_id=i, width=width, height=height, mode=raw.mode,
            shape="square" if width == height else "landscape" if width > height else "portrait",
            resized=[width_r, height_r], crop_box=[left, top, left + 336, top + 336],
            pad_sha256=sha(pad), crop_sha256=sha(crop), crop_rgb_sha256=sha(crop_rgb),
            pad_equals_crop=bool(torch.equal(pad, crop)), crop_equals_crop_rgb=bool(torch.equal(crop, crop_rgb)),
            manual_crop_equal=bool(torch.equal(manual, crop)), source_rgb=trace[i]["source_rgb"],
            archived_answer=common.answer(samples[i]), archived_score=samples[i]["exact_match"])
        if row["shape"] == "square" and not row["pad_equals_crop"]:
            affected.append(i)
        rows.append(row)
    counts = {s: sum(r["shape"] == s for r in rows) for s in common.STRATA}
    square = [r for r in rows if r["shape"] == "square"]
    nonsquare = [r for r in rows if r["shape"] != "square"]
    summary = dict(
        documents=N, shapes=counts, all_rgb=all(r["mode"] == "RGB" for r in rows),
        nonsquare_all_differ=all(not r["pad_equals_crop"] for r in nonsquare),
        square_identical=sum(r["pad_equals_crop"] for r in square), square_differ=len(affected),
        crop_equals_crop_rgb_all=all(r["crop_equals_crop_rgb"] for r in rows),
        manual_crop_equal_all=all(r["manual_crop_equal"] for r in rows),
        shortest_side_resized_to_336=all(min(r["resized"]) == 336 for r in rows),
        archived_correct=int(sum(r["archived_score"] for r in rows)))

    official, official_bytes = official_questions(Path(sys.argv[1]))
    if len(official) != N:
        raise ValueError(f"Official pack has {len(official)} image questions, expected {N}")
    tokenizer = AutoTokenizer.from_pretrained(ASSETS / "models/liuhaotian/llava-v1.5-7b", use_fast=False)

    def token_ids(text):
        conv = conv_templates["vicuna_v1"].copy()
        conv.append_message(conv.roles[0], "<image>\n" + text)
        conv.append_message(conv.roles[1], None)
        return tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").tolist()

    collapse = lambda text: re.sub(r"\s+", " ", text).strip()  # noqa: E731
    whitespace, exact, label_mismatch = [], 0, []
    for i, (row, doc) in enumerate(zip(official, [docs[j] for j in range(N)])):
        if row["label"] != task.doc_to_target(doc):
            label_mismatch.append(i)
        native_text = task.doc_to_text(doc)
        if samples[i]["input"] != native_text:
            raise ValueError(f"Archived prompt of doc {i} is not the native task text")
        if row["text"] == native_text:
            exact += 1
        elif collapse(row["text"]) == collapse(native_text):
            a, b = token_ids(row["text"]), token_ids(native_text)
            whitespace.append(dict(doc_id=i, official_id=row["id"], official=row["text"], native=native_text,
                                   official_tokens=len(a), native_tokens=len(b), token_ids_differ=a != b))
        else:
            raise ValueError(f"Question {i} differs beyond whitespace")

    run = [r["doc_id"] for r in rows if r["shape"] != "square" or not r["pad_equals_crop"]]
    dest = common.INPUTS / "scienceqa"
    dest.mkdir(parents=True, exist_ok=True)
    parquet, yaml = dest / "subset.parquet", dest / "task.yaml"
    if parquet.exists() or yaml.exists():
        raise SystemExit(f"Refusing to overwrite {dest}")
    # .data.table of a selection does not carry the indices: take the run rows explicitly.
    table = docs.data.table.take(run)
    if table.num_rows != len(run):
        raise ValueError("The subset does not hold exactly the run documents")
    pq.write_table(table, parquet)
    native_dir = Path.home() / "vtc-envs/fourier-llava/env/lib/python3.10/site-packages/lmms_eval/tasks/scienceqa"
    text = (native_dir / "scienceqa_img.yaml").read_text()
    swaps = (('task: "scienceqa_img"', f'task: "{TASK}"'),
             ("dataset_path: lmms-lab/ScienceQA\n", f"dataset_path: parquet\n"),
             ("dataset_kwargs:\n  token: True", f"dataset_kwargs:\n  data_files:\n    test: {parquet}"))
    for old, new in swaps:
        if text.count(old) != 1:
            raise ValueError(f"Unexpected native ScienceQA-IMG task definition near {old!r}")
        text = text.replace(old, new)
    (dest / "utils.py").unlink(missing_ok=True)
    (dest / "utils.py").symlink_to(native_dir / "utils.py")
    yaml.write_text(text)
    plan = dict(task=TASK, arm="vanilla", mode="crop", generation=common.GENERATION,
                docs={str(j): dict(doc=i, replay=False, expect=dict(
                    crop_pixels=rows[i]["crop_sha256"], pixels=rows[i]["pad_sha256"],
                    prompt=trace[i]["prompt"], mask=trace[i]["mask"], source_rgb=trace[i]["source_rgb"],
                    size=trace[i]["size"], max_new_tokens=trace[i]["max_new_tokens"],
                    selector_text=trace[i]["selector_text"])) for j, i in enumerate(run)})
    plan_path = dest / "plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
    record = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), python=platform.python_version(),
        archived_vanilla=dict(path=done["path"], cards=done["cards"], uuids=done["uuids"],
                              exact_match=done["scores"]["scienceqa_img"]["metrics"]),
        processor=dict(name=type(processor).__name__, fields=processor_config,
                       config_sha256=common.digest(clip_dir / "preprocessor_config.json")),
        paths=dict(
            padding="llava/mm_utils.py::process_images with image_aspect_ratio=pad: expand2square(mean colour), "
                    "then image_processor.preprocess",
            crop="LLaVA@ce1aa08d129bd7df931a7067bcb79cf3cb3a1af5 llava/eval/model_vqa_science.py: "
                 "image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0], then .half()",
            manual="resize so the shortest edge is 336 (bicubic, aspect ratio kept) -> centre crop 336x336 -> "
                   "x/255 -> (x-mean)/std -> fp16, composed from the transformers primitives"),
        summary=summary, square_differing=affected, run_documents=len(run),
        run_ids=[(j, i) for j, i in enumerate(run)],
        whitespace=dict(count=len(whitespace), exact_equal=exact, label_mismatches=label_mismatch, rows=whitespace,
                        token_ids_all_differ=all(r["token_ids_differ"] for r in whitespace),
                        official=OFFICIAL_SOURCE, official_bytes=official_bytes),
        files=dict(parquet=str(parquet), parquet_sha256=common.digest(parquet), parquet_rows=table.num_rows,
                   task_yaml=str(yaml),
                   task_yaml_sha256=common.digest(yaml), plan=str(plan_path), plan_sha256=common.digest(plan_path),
                   native_yaml_sha256=common.digest(native_dir / "scienceqa_img.yaml"),
                   scorer_sha256=common.digest(native_dir / "utils.py")),
        documents=rows)
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    (dest / "record.json").write_text(record_path.read_text())
    print(json.dumps(dict(summary=summary, run_documents=len(run)), indent=1))
    print(json.dumps({k: v for k, v in record["whitespace"].items() if k != "rows"}, indent=1))
    print(json.dumps(record["processor"]["fields"], indent=1))


if __name__ == "__main__":
    sys.exit(main())
