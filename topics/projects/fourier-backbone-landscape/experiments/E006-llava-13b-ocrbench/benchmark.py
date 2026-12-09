"""Frozen native requests, restartable 13B inference, and paired rescoring."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E002-llava-fourier-budget-sweep"))
from offline_tasks import LOCK as DATASETS, check_revision, native
from protocol import ASSETS, offline

offline()

MODELS = {
    "vanilla": "liuhaotian/llava-v1.5-13b",
    "f144": "whyisverysmart/Fourier-LLaVA-v1.5-13B-144",
}
WEIGHTS = json.loads((HERE / "weights.lock.json").read_text())
CATEGORIES = {"Irregular Text Recognition": 50, "Scene Text-centric VQA": 200}
ANCHORS = {"vanilla": 63.3, "f144": 62.7}
SHARDS = {"smoke": 1, "gqa": 4, "ocrbench": 2}
SMOKE = {"gqa": [0, 6289, 12577], "ocrbench": [50, 300]}
PAIR_FIELDS = ("prompt", "mask", "pixels", "source_rgb", "size", "options", "vit")


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def task_for(name):
    task = native(name)
    task.set_fewshot_seed(seed=1234)
    docs = task.test_docs()
    repo = {"gqa": "lmms-lab/GQA", "ocrbench": "echo840/OCRBench"}[name]
    check_revision(docs, next(row for row in DATASETS if row["repo"] == repo))
    if name == "gqa":
        task.doc_to_visual(docs[0])
        raw = task.config.doc_to_visual.__globals__["GQA_RAW_IMAGE_DATASET"]
        check_revision(raw, next(row for row in DATASETS if row["config"] == "testdev_balanced_images"))
    return task


def manifest(name, task, *, full_ocrbench=False):
    no_media = task.eval_docs_no_media
    expected_count = 12578 if name == "gqa" else 1000
    if len(no_media) != expected_count:
        raise ValueError(f"Unexpected {name} document count: {len(no_media)}")
    rows = []
    for doc_id, doc in enumerate(no_media):
        category = doc.get("question_type")
        if name == "ocrbench" and not full_ocrbench and category not in CATEGORIES:
            continue
        rows.append(dict(doc_id=doc_id, category=category, question=doc["question"],
                         target=task.doc_to_target(doc), image_id=doc.get("imageId"),
                         question_id=doc.get("id"), source=doc.get("dataset")))
    if name == "ocrbench" and not full_ocrbench and Counter(row["category"] for row in rows) != CATEGORIES:
        raise ValueError("OCRBench category population differs from the plan")
    if name == "gqa":
        ids = {row["question_id"] for row in rows}
        if None in ids or len(ids) != expected_count:
            raise ValueError("GQA question IDs are missing or repeated")
    return rows


def slots(root, stage, arm, shard):
    return root / "jobs" / f"{stage}-{arm}-{shard}"


def assignment(selected, stage, shard, task):
    if stage == "smoke":
        ids = set(SMOKE[task])
        rows = [row for row in selected if row["doc_id"] in ids]
        if {row["doc_id"] for row in rows} != ids:
            raise ValueError(f"Smoke IDs differ from locked slice: {task} {ids}")
        return rows
    return selected[shard::SHARDS[stage]]


def connect(path, lock):
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("CREATE TABLE IF NOT EXISTS configuration (id INTEGER PRIMARY KEY CHECK (id = 1), hash TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS predictions (task TEXT, doc_id INTEGER, sample TEXT NOT NULL, PRIMARY KEY (task, doc_id))")
    with db:
        db.execute("INSERT OR IGNORE INTO configuration VALUES (1, ?)", (lock,))
    if db.execute("SELECT hash FROM configuration").fetchone() != (lock,):
        raise ValueError(f"Prediction database belongs to another benchmark configuration: {path}")
    return db


def score(task, name, doc, prediction):
    metrics = task.process_results(doc, [prediction])
    value = metrics["exact_match"] if name == "gqa" else metrics["ocrbench_accuracy"]["score"]
    if value not in (0, 1):
        raise ValueError(f"Expected binary score, got {value}")
    return int(value)


def load_model(arm, attempt):
    import numpy as np
    import torch
    from fourier_compressor.integrations.llava import apply_to_llava
    from llava.model.llava_arch import LlavaMetaForCausalLM
    from llava_entry import FiveArmLlava, Llava
    from llava_compat import apply_llava_compat
    from placement import before_load, fixed_loader, layer_map, snapshot, verify_placement

    random.seed(0)
    np.random.seed(1234)
    torch.manual_seed(1234)
    model_id = MODELS[arm]
    revision = WEIGHTS[model_id]["revision"]
    alias = ASSETS / "models-by-rev" / f"{model_id}@{revision[:12]}"
    if alias.resolve(strict=True).name != revision:
        raise ValueError(f"Unexpected loaded revision: {alias}")
    config = json.loads((alias / "config.json").read_text())
    dims = tuple(config[k] for k in ("num_hidden_layers", "num_key_value_heads", "hidden_size", "num_attention_heads"))
    if dims != (40, 40, 5120, 40):
        raise ValueError(f"Incorrect 13B dimensions: {dims}")
    if getattr(LlavaMetaForCausalLM, "_fourier_compressor_patched", False):
        raise RuntimeError("Start each arm in a fresh process")
    compat = apply_llava_compat()
    if arm == "f144":
        apply_to_llava(reserve=12)
    if bool(getattr(LlavaMetaForCausalLM, "_fourier_compressor_patched", False)) != (arm == "f144"):
        raise ValueError("Fourier activation differs from assigned arm")

    model = FiveArmLlava.__new__(FiveArmLlava)
    model.placement = "ampere-pair"
    model.arm = arm
    loading = {}
    layers = dims[0]
    with fixed_loader(model.placement, layers=layers, loading_info=loading):
        uuids, free_before = before_load(model.placement, arm)
        Llava.__init__(model, pretrained=str(alias), device="cuda:0", device_map="auto",
                       batch_size=1, conv_template="vicuna_v1", attn_implementation="sdpa")
    verify_placement(model.model, model.placement, layers=layers)
    detail = dict(loading=loading, config=dims, revision=revision, checkpoint=str(alias.resolve()),
                  compat=compat, gpu_uuids=uuids, free_before=free_before, memory=snapshot(model.placement),
                  device_map=model.model.hf_device_map, dtype=str(model.model.dtype),
                  attention=model.config._attn_implementation, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                  cudnn_tf32=torch.backends.cudnn.allow_tf32, torch_version=torch.__version__, cuda=torch.version.cuda)
    write_json(attempt / "model.json", detail)
    if (model.config.image_aspect_ratio != "pad" or model.config._attn_implementation != "sdpa"
            or model.model.hf_device_map != layer_map(model.placement, layers=layers)
            or model.model.get_vision_tower().config.image_size != 336):
        raise ValueError("Loaded model differs from expected configuration")
    for part in ("llm", "clip"):
        keys = loading[part]
        if any(keys.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Incomplete {part} load, see {attempt / 'model.json'}")
        if part == "llm":
            extra = [key for key in keys["unexpected_keys"]
                     if not key.startswith("model.vision_tower.") and not key.endswith(".rotary_emb.inv_freq")]
        else:
            extra = [key for key in keys["unexpected_keys"]
                     if not key.startswith("text_model.") and not key.startswith("text_projection.")
                     and key not in ("logit_scale", "visual_projection.weight")]
        if extra:
            raise ValueError(f"Unexpected {part} keys: {extra}")
    return model


def prepare(root):
    for name in ("gqa", "ocrbench"):
        selected = manifest(name, task_for(name))
        assignment(selected, "smoke", 0, name)
        target = root / f"{name}-samples.json"
        if target.exists() and json.loads(target.read_text()) != selected:
            raise ValueError(f"Existing sample manifest differs: {target}")
        write_json(target, selected)
        print(name, len(selected), json_hash(selected), flush=True)


def infer(root, stage, arm, shard, attempt):
    from lmms_eval.api.instance import Instance
    from placement import snapshot
    import torch

    os.environ["VTC_ATTEMPT"] = str(attempt)
    os.environ["FOURIER_NATIVE_SMOKE"] = "1" if stage == "smoke" else "0"
    trace = attempt / "current-trace.jsonl"
    os.environ["VTC_TRACE"] = str(trace)
    stages = ("gqa", "ocrbench") if stage == "smoke" else (stage,)
    lock = json_hash([stage, arm, shard, (root / "config.json").read_text(),
                      [(root / f"{name}-samples.json").read_text() for name in stages]])
    db = connect(attempt.parent / "predictions.sqlite3", lock)
    model = None
    for name in stages:
        selected = assignment(json.loads((root / f"{name}-samples.json").read_text()), stage, shard, name)
        existing = {i for (i,) in db.execute("SELECT doc_id FROM predictions WHERE task = ?", (name,))}
        if not existing.issubset({row["doc_id"] for row in selected}):
            raise ValueError("Committed IDs exceed assignment")
        print(f"{name} resume {len(existing)}/{len(selected)}", flush=True)
        if len(existing) == len(selected):
            continue
        if model is None:
            model = load_model(arm, attempt)
        task = task_for(name)
        model.task_dict[name] = task.dataset
        docs = task.eval_docs_no_media
        generators = task.config.generation_kwargs
        if (generators["max_new_tokens"], generators["temperature"], generators["num_beams"]) != (
            16 if name == "gqa" else 128, 0, 1
        ):
            raise ValueError("Native decode configuration changed")
        if task.config.num_fewshot not in (None, 0) or task.config.repeats != 1:
            raise ValueError("Expected native zero-shot and exactly one response")
        last = time.monotonic()
        for row in selected:
            i = row["doc_id"]
            if i in existing:
                continue
            doc = docs[i]
            request = task.construct_requests(
                doc_id=i, ctx=task.fewshot_context(doc=doc, num_fewshot=0),
                metadata=dict(task=name, doc_id=i, repeats=1, split=task.config.test_split),
            )
            if not isinstance(request, Instance):
                raise TypeError("Expected one native generation request")
            with torch.inference_mode():
                (prediction,) = model.generate_until([request])
            request.resps.append(prediction)
            for filter_ensemble in task._filters:
                filter_ensemble.apply([request], task.task_docs)
            filtered = request.filtered_resps["none"]
            (record,) = [json.loads(line) for line in trace.read_text().splitlines()]
            if record["doc_id"] != i or (stage == "smoke" and (
                not prediction.strip() or record.get("verified_steps", 0) != 2
            )):
                raise ValueError(f"Generation trace or smoke check failed for {name}/{i}")
            record.update(row, input=request.args[0], answer=prediction, filtered=filtered,
                          score=score(task, name, doc, filtered))
            with db:
                db.execute("INSERT INTO predictions VALUES (?, ?, ?)", (name, i, json.dumps(record, ensure_ascii=False)))
            trace.unlink()
            existing.add(i)
            if time.monotonic() - last >= 30:
                print(f"{name} committed {len(existing)}/{len(selected)}", flush=True)
                last = time.monotonic()
        print(f"{name} committed {len(existing)}/{len(selected)}", flush=True)
    if model is not None:
        write_json(attempt / "memory.json", snapshot(model.placement))
    db.close()


def read_samples(root, stage, arm, name):
    result = {}
    selected = json.loads((root / f"{name}-samples.json").read_text())
    for shard in range(SHARDS[stage]):
        path = slots(root, stage, arm, shard) / "predictions.sqlite3"
        expected = [r["doc_id"] for r in assignment(selected, stage, shard, name)]
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            rows = list(db.execute("SELECT doc_id, sample FROM predictions WHERE task = ? ORDER BY doc_id", (name,)))
        if [i for i, _ in rows] != expected or result.keys() & set(expected):
            raise ValueError(f"Wrong shard coverage: {path}")
        result.update({i: json.loads(row) for i, row in rows})
    return result


def accept(root, stage):
    stages = ("gqa", "ocrbench") if stage == "smoke" else (stage,)
    summary = {}
    for name in stages:
        task = task_for(name)
        manifest_by_id = {row["doc_id"]: row for row in manifest(name, task, full_ocrbench=True)}
        docs = task.eval_docs_no_media
        pairs = {arm: read_samples(root, stage, arm, name) for arm in MODELS}
        if not pairs["vanilla"].keys() == pairs["f144"].keys():
            raise ValueError("Paired IDs differ")
        path = root / f"{stage}-{name}-paired.jsonl"
        tmp = path.with_suffix(".tmp")
        counts = {}
        with tmp.open("w") as stream:
            for i, a in sorted(pairs["vanilla"].items()):
                b = pairs["f144"][i]
                doc = docs[i]
                for row in (a, b):
                    if (any(row[k] != v for k, v in manifest_by_id[i].items())
                            or row["score"] != score(task, name, doc, row["filtered"])):
                        raise ValueError(f"Independent native score or provenance check failed for {name}/{i}")
                if name == "ocrbench":
                    (image,) = task.doc_to_visual(task.test_docs()[i])
                    if a["source_rgb"] != hashlib.sha256(image.tobytes()).hexdigest() or tuple(a["size"]) != image.size:
                        raise ValueError(f"Frozen OCRBench image differs for {i}")
                if any(a[key] != b[key] for key in (*PAIR_FIELDS, "input", "target")):
                    raise ValueError(f"Paired inputs differ for {name}/{i}")
                if (a["projected"], b["projected"], a["vit"]) != (576, 144, 576):
                    raise ValueError(f"Visual token mismatch for {name}/{i}")
                if stage == "smoke" and (a["verified_steps"] != 2 or b["verified_steps"] != 2):
                    raise ValueError("Cached decode smoke evidence missing")
                cohort = a["category"] or "all"
                c = counts.setdefault(cohort, Counter())
                c.update({"n": 1, "vanilla": a["score"], "f144": b["score"],
                          "wrong_to_right": int(a["score"] < b["score"]),
                          "right_to_wrong": int(a["score"] > b["score"]),
                          "empty_vanilla": int(not a["answer"].strip()),
                          "empty_f144": int(not b["answer"].strip())})
                stream.write(json.dumps(dict(doc_id=i, vanilla=a, f144=b), ensure_ascii=False) + "\n")
        tmp.replace(path)
        summary[name] = dict(counts)
    summary["passed"] = True
    if stage == "gqa":
        c = summary["gqa"]["all"]
        summary["gqa"]["delta_to_anchor_pp"] = {arm: 100 * c[arm] / c["n"] - anchor for arm, anchor in ANCHORS.items()}
        summary["passed"] = all(abs(delta) <= 2 for delta in summary["gqa"]["delta_to_anchor_pp"].values())
    write_json(root / f"{stage}-acceptance.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    worker = commands.add_parser("infer")
    worker.add_argument("stage", choices=SHARDS)
    worker.add_argument("arm", choices=MODELS)
    worker.add_argument("shard", type=int)
    worker.add_argument("attempt", type=Path)
    reconcile = commands.add_parser("accept")
    reconcile.add_argument("stage", choices=SHARDS)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root)
    elif args.command == "infer":
        infer(args.root, args.stage, args.arm, args.shard, args.attempt)
    else:
        accept(args.root, args.stage)
