"""Independent B1-raw audit of the frozen gpu41 batch. No model calls or scorer imports."""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch


ROOT = Path(os.environ["LT_ROOT"])
PROV = ROOT / "provenance"
MODEL = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
SOURCE = "7959bf59fae46ae6b4e8929fd25219b1175674dca9d022819970c4bb88c1e852"
DEV = "688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc"
FIELDS = ["vis", "type", "loc", "binding"]
TILES = range(256)
RUNS = ROOT / "runs"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def panel(name):
    return [json.loads(line) for line in (ROOT / "manifests" / f"{name}.jsonl").read_bytes().splitlines()]


def check_inputs(dev):
    groups = {r["group_id"] for r in dev}
    assert len(groups) == len(dev) == 192
    assert all(r["role"] == "design" and r["support_role"] == "bank" for r in dev)
    references = {r["support_group_ids"][0] for r in dev}
    assert len(references) == 24 and groups.isdisjoint(references)
    for name in ("warm", "route", "tune", "dev2"):
        other = panel(name)
        assert (groups | references).isdisjoint(r["group_id"] for r in other)
        assert groups.isdisjoint(g for r in other for g in r["support_group_ids"])
    streams = list(RUNS.glob("20261227T21224[67]Z-gpu41-*/stream.json"))
    assert len(streams) == 4 and len(set(map(digest, streams))) == 1
    for item, row in zip(read(streams[0]), panel("warm"), strict=True):
        assert item["view_id"] == row["view_id"] and item["supports"] == row["support_view_ids"][:1]
        assert item["qids"] == [row["questions"][f]["question_id"] for f in FIELDS[:3]]
    actual = []
    for stream in streams:
        d = stream.parent
        assert read(d / "exit.json")["status"] == "passed"
        assert read(d / "result.json")["stream"] == digest(stream)
        sig = sha256()
        with gzip.open(d / "inputs.jsonl.gz") as log:
            for i, (raw, item) in enumerate(zip(log, read(stream), strict=True)):
                step = json.loads(raw)
                assert all(step[k] == v for k, v in item.items()) and step["step"] == i // 8
                sig.update(json.dumps(step["slots"], sort_keys=True).encode())
        actual.append(sig.hexdigest())
    assert len(set(actual)) == 1
    print("A1 input order", digest(streams[0]), "actual slots", actual[0], flush=True)
    receipt = read(PROV / "model.json")
    assert receipt["revision"] == MODEL
    model = Path.home() / "vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct"
    for path, (_, size, modified) in receipt["files"].items():
        st = Path(path).stat()
        assert Path(path).parent == model and (size, modified) == (st.st_size, st.st_mtime_ns)
    return Tokenizer.from_file(str(model / "tokenizer.json"))


def tokenize(tok, q):
    image = "<|vision_start|><|image_pad|><|vision_end|>"
    text = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            f"Normal reference:\n{image}\nInspection image:\n{image}\n" + q["prompt"] +
            "<|im_end|>\n<|im_start|>assistant\n")
    ids = tok.encode(text, add_special_tokens=False).ids
    assert ids.count(151655) == 2
    assert list(q["option_ids"]) == q["letters"]
    assert q["letters"][q["target"]] == q["answer"]
    assert q["semantic_answer"] == q["option_ids"][q["answer"]]
    for letter in q["letters"]:
        seq = tok.encode(text + letter, add_special_tokens=False).ids
        assert seq == ids + [tok.token_to_id(letter)]
    return tuple(i for i, value in enumerate(ids) if value == 151655), len(ids)


def position_signature(sequence, slots):
    """Rebuild M-RoPE coordinates from raster indices without using the model or its helper."""
    offsets, size = sequence
    parts = []
    start = 0
    for j, offset in enumerate((*offsets, size)):
        # A full 16 x 16 grid advances the text position counter by 16 instead of 1.
        parts.append(np.tile(np.arange(start, offset) + 15 * j, (3, 1)))
        if j < 2:
            idx = np.array(slots[j]["idx"])
            parts.append(np.stack([0 * idx, idx // 16, idx % 16]) + offset + 15 * j)
        start = offset + 1
    positions = np.concatenate(parts, axis=1).astype("<i8")
    return sha256(positions.tobytes()).hexdigest(), positions.shape[1]


def bins(side):
    return [[(y + dy) * 16 + x + dx for dy in range(side) for dx in range(side)]
            for y in range(0, 16, side) for x in range(0, 16, side)]


def layout(slots, name):
    ref, query = slots
    idx, groups, meta = query["idx"], query["sources"], query["meta"]
    assert ref["sources"] == bins(4) and ref["idx"] == [g[0] for g in bins(4)]
    assert ref["meta"] == dict(name="pool", hw=[16, 16], k=16, grid=[4, 4])
    assert meta["name"] == name and meta["hw"] == [16, 16]
    assert len(idx) == meta["k"] == (256 if name == "full" else 64)
    assert idx == sorted(set(idx)) == [g[0] for g in groups] and set(idx) <= set(TILES)
    if name == "pool":
        assert groups == bins(2)
    elif name.startswith("detail"):
        assert sorted(i for g in groups for i in g) == list(TILES)
        assert Counter(map(len, groups)) == {1: 16, 4: 44, 16: 4}
        if name == "detail_peak":
            assert all(i in g for i, g in zip(meta["value_rows"], groups, strict=True))
        if name == "detail_normal":
            assert meta["value_support"] == 0
        if name == "detail_repeat":
            for g, v in zip(groups, meta["value_groups"], strict=True):
                assert (v == g if len(g) != 1 else v in bins(2) and g[0] in v)
    else:
        assert groups == [[i] for i in idx]
        if name == "partition":
            assert len({(i // 32, i % 16 // 2) for i in idx}) == 64


@lru_cache(maxsize=8)
def cached(vid, sha):
    key = dict(view=vid, sha256=sha, model=MODEL, image_processor="RGB+PIL-bicubic-square-v1",
               side=448, precision="bf16", backend="sdpa", batch=1, taps=[16], merger="native",
               layout="window-inverse-once-v1", pillow="10.4.0", transformers="4.49.0", torch="2.4.1+cu121")
    ident = sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    obj = torch.load(ROOT / "cache/vision-448" / (ident + ".pt"), map_location="cpu", weights_only=True)
    assert obj["key"] == key and obj["id"] == ident
    return obj["data"]["z"]


def signature(tensor):
    return sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def check_values(dev, by_view):
    exact = Counter()
    for row in dev:
        traces = by_view[row["view_id"]]
        z = cached(row["view_id"], row["image_sha256"])
        ref = cached(row["support_view_ids"][0], row["support_sha256s"][0])
        support = traces["global"][0]
        assert all(s == support for s, _ in traces.values())
        pooled = ref[torch.tensor(support["sources"])].float().mean(1).bfloat16()
        exact["reference_pool"] += int(signature(pooled) == support["feature_sha256"])
        for name, (_, q) in traces.items():
            if name in ("enhance", "enhance_shuffle", "residual"):
                assert q["idx"] == traces["global"][1]["idx"]
                matches = q["meta"]["support_matches"]
                reference = traces["enhance"][1]["meta"]["support_matches"]
                assert matches == (reference[32:] + reference[:32] if name == "enhance_shuffle" else reference)
                for idx, (j,) in zip(q["idx"], reference, strict=True):
                    assert 0 <= j < 256 and abs(j // 16 - idx // 16) <= 1 and abs(j % 16 - idx % 16) <= 1
                continue
            if name.startswith("detail"):
                assert q["sources"] == traces["detail"][1]["sources"]
            if name == "pool":
                value = z[torch.tensor(q["sources"])].float().mean(1).bfloat16()
            elif name.startswith("detail") and name != "detail_peak":
                src = ref if name == "detail_normal" else z
                groups = q["meta"].get("value_groups", q["sources"])
                value = torch.stack([src[g].float().mean(0) for g in groups]).bfloat16()
            else:
                value = z[q["meta"].get("value_rows", q["idx"])]
            exact[name] += int(signature(value) == q["feature_sha256"])
    print("Exact feature checks (out of 192)", dict(exact))
    assert all(count == 192 for count in exact.values())


def audit_run(d, c, dev, tok, sequences, traces, answers):
    assert read(d / "exit.json")["status"] == "passed"
    assert c["action"] == "eval" and c["adapter"] == "none" and not c.get("init")
    assert c["manifests"] == {str(ROOT / "manifests/dev1.jsonl"): DEV}
    assert c["dataset_revision"] == "6713deac4c5fb286c2139b2d674258a25af5ddde"
    assert c["slots"] == [0] and c["side"] == 448 and c["ref_k"] == [16] and c["k"] == 64
    assert c["fields"] == FIELDS and c["model_revision"] == MODEL and c["require_cache"]
    assert c["source_hash"] == SOURCE and c["env_hash"] == digest(PROV / "pip.freeze")
    src = Path(c["source_dir"])
    assert digest(src / "sha256.json") == SOURCE
    assert all(digest(src / path) == value for path, value in read(src / "sha256.json").items())
    request, result = read(d / "request.json"), read(d / "result.json")
    assert request["config_sha256"] == digest(d / "config.json") and str(src) in request["command"]
    assert digest(PROV / "model.json") in (d / "stdout.log").read_text()
    assert result["complete"] and result["weights"] == "none" and result["processed"] == len(dev)
    assert result["cache_hits"] == 384 and result["cache_writes"] == 0
    assert result["layouts"] * 4 == result["predictions"] == 768 * len(c["routes"])
    print(d.name, c["label"], request["gpu"], digest(d / "pred.jsonl"), digest(d / "layouts.jsonl.gz"))
    hits = defaultdict(Counter)
    with gzip.open(d / "layouts.jsonl.gz") as logs, (d / "pred.jsonl").open() as preds:
        for i, row in enumerate(dev):
            vid = row["view_id"]
            for j, name in enumerate(c["routes"]):
                trace = json.loads(next(logs))
                assert trace["id"] == i * len(c["routes"]) + j and trace["view_id"] == vid
                assert name == trace["route"] and name not in traces[vid]
                slots = trace["slots"]
                layout(slots, name)
                traces[vid][name] = slots
                for field, position in zip(FIELDS, trace["positions"], strict=True):
                    p = json.loads(next(preds))
                    q = row["questions"][field]
                    qid = q["question_id"]
                    assert all(p[k] == row[k] for k in ("group_id", "view_id", "object_id"))
                    assert p["support_view_ids"] == row["support_view_ids"][:1]
                    assert p["field"] == field and p["target"] == q["target"] and p["question_id"] == qid
                    assert p["option_order"] == [q["option_ids"][letter] for letter in q["letters"]]
                    assert p["prompt_sha256"] == sha256(q["prompt"].encode()).hexdigest()
                    assert p["layout_id"] == trace["id"] and p["run_id"] == d.name
                    assert p["adapter"] == "none" and p["route"] == name and qid not in answers[name]
                    assert p["kq"] == len(slots[1]["idx"]) and p["kr"] == [16] and p["kextra"] == 0
                    assert position_signature(sequences[qid], slots) == (position, p["length"])
                    assert tok.decode([p["first_id"]], skip_special_tokens=False) == p["pred"]
                    values = p["logits"]
                    assert len(values) == len(q["letters"]) and all(map(math.isfinite, values))
                    top = q["letters"][values.index(max(values))]
                    if p["pred"] in q["letters"]:
                        assert values[q["letters"].index(p["pred"])] == max(values)
                    answers[name][qid] = p["pred"], top
                    hits[name][field] += int(p["pred"] == q["answer"])
        assert not logs.read() and not preds.read() and hits == result["correct"]


def recount(dev, answers):
    for name, records in answers.items():
        assert len(records) == 768
        per_metric = defaultdict(Counter)
        invalid = Counter()
        for row in dev:
            vis = row["visibility"]
            for field, q in row["questions"].items():
                qid = q["question_id"]
                raw, top = records[qid]
                if raw not in q["letters"]:
                    invalid[raw] += 1
                base = answers["global"][qid][0]
                right, was = raw == q["answer"], base == q["answer"]
                counts = per_metric[f"{vis}_{field}"]
                if vis == "visible" and field in ("loc", "type"):
                    negative = "no-visible-defect"
                    was_negative = q["option_ids"].get(base) == negative
                    counts.update(from_negative=int(right and was_negative),
                                  from_wrong=int(right and not was and base in q["letters"] and not was_negative),
                                  to_negative=int(was and q["option_ids"].get(raw) == negative))
                counts.update(n=1, hit=int(right), constrained=int(top == q["answer"]),
                              rescued=int(right and not was), lost=int(was and not right),
                              changed=int(raw != top), invalid=int(raw not in q["letters"]),
                              yes=int(q["option_ids"].get(raw) == "Yes"))
        print(json.dumps(dict(route=name, invalid=invalid, metrics=per_metric), ensure_ascii=False))


def main():
    assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(2)
    assert digest(ROOT / "manifests/dev1.jsonl") == DEV
    dev = panel("dev1")
    tok = check_inputs(dev)
    sequences = {q["question_id"]: tokenize(tok, q) for row in dev for q in row["questions"].values()}
    assert len(sequences) == 768
    traces, answers = defaultdict(dict), defaultdict(dict)
    jobs = {}
    for d in RUNS.glob("20261227T212247Z-gpu41-*"):
        c = read(d / "config.json")
        if c["label"].startswith("B1-raw-"):
            assert c["label"] not in jobs
            jobs[c["label"]] = d, c
    assert set(jobs) == {f"B1-raw-{i}" for i in range(4)}
    for label in sorted(jobs):
        audit_run(*jobs[label], dev, tok, sequences, traces, answers)
    assert len(answers) == 16
    check_values(dev, traces)
    recount(dev, answers)
    print("Audit complete")


if __name__ == "__main__":
    main()
