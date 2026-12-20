"""CPU checks independent of model execution, including prompt and M-RoPE reconstruction."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from .spec import BASELINE, E1, ROOT, RUNS, MODEL, PROMPT, OLD, digest, read, sha
from .ledger import verify_files

QA_TREE = "e0c1b84deb7a3384f6ef77e41cd5f5de7ef47dcf"
TIME_TREE = "24ad5d7e65a52ee235d3001682ae0c3bb0e5ffff"
OLD_TREE = "90b95d25b5bfc282080299dcdbd16354c1fedc32"
GENERATION = ("ivt/model.py", "ivt/route.py", "ivt/spec.py", "ivt/__init__.py",
              "mmad/__init__.py", "visionselector/__init__.py")
UPSTREAM = ("common.py", "vision.py", "features.py", "select.py", "kernel.cpp")


@lru_cache(None)
def revision_sha(commit, src):
    data = subprocess.check_output(["git", "show", commit + ":" + str(src.relative_to(ROOT))], cwd=ROOT)
    return hashlib.sha256(data).hexdigest()


def verify_job(folder, mode):
    request, end, snap = (read(folder / name) for name in ("request.json", "exit.json", "snapshot.json"))
    assert request["run_id"] == end["run_id"] == folder.name and end["rc"] == 0
    assert request["mode"] == mode and request["model"] == BASELINE
    assert request["source"] == digest(snap)
    assert end["seconds"] > 0 and end["end"] - request["start"] == end["seconds"]
    verify_files(folder, end)
    mandatory = list(GENERATION)
    if mode == "quality":
        mandatory.append("ivt/quality.py")
    elif mode in ("timing", "ablate", "implicit", "bisection"):
        mandatory.extend(["ivt/quality.py", "ivt/timing.py"])
        if request["args"][1].startswith(("AP192-", "P61-", "merger-only-")):
            mandatory.extend(f"bank/{k}.py" for k in ("__init__", "assets", "policy", "router", "native"))
            mandatory.append("bank/trajectory.cpp")
            cpp = OLD / "E006-diversity-anomaly-suppression/extension/cross_routes.cpp"
            assert sha(cpp) == revision_sha(OLD_TREE, cpp)
    else:
        raise ValueError(mode)
    for f in mandatory:
        name = str((E1 / f).relative_to(ROOT))
        expected = revision_sha(QA_TREE if mode == "quality" else TIME_TREE, E1 / f)
        if f == "bank/router.py":
            # The only permitted source delta is a timer label; the former label
            # collided with uninstrumented time in the timing writer.
            assert expected == "6c2c14de2f809b054d9daa030ce2d1f806b2887a78b5426612172eaf291c8db2"
            if snap[name] == "626d6661a86763eff1413f8770d79be32e1c708a17556694f21d23cb30f2f9fb":
                code = (folder / "code" / name).read_bytes()
                assert code.count(b'with segment("residual_gram"):') == 1
                original = code.replace(b'with segment("residual_gram"):', b'with segment("residual"):')
                assert hashlib.sha256(original).hexdigest() == expected
                expected = snap[name]
        assert snap[name] == sha(folder / "code" / name) == expected, (folder, f)
        assert revision_sha(request["git"], E1 / f) == expected, (folder, request["git"], f)
    if mode == "bisection":
        from .bisection import protocol
        f = E1/"ivt/bisection.py"
        name = str(f.relative_to(ROOT))
        assert snap[name] == sha(folder / "code" / name) == revision_sha(request["git"],f) == sha(f)
        assert read(folder/"bisection.json") == protocol([mode,*request["args"]])
    if mode in ("ablate", "implicit"):
        for file in (["ivt/ablate.py", "ivt/implicit.py"] if mode == "implicit" else ["ivt/ablate.py"]):
            name = str((E1 / file).relative_to(ROOT))
            assert snap[name] == sha(folder / "code" / name) == revision_sha(request["git"], E1 / file)
            assert snap[name] == sha(E1 / file)
        if mode == "implicit":
            control = read(folder / "attention.json")
            assert control["spec"] == [mode, *request["args"]]
            assert control["backend"] == "sdpa" and control["initialized"] == "s2prune.qwen"
            assert control["full"] and control["candidate"] and control["torch"] == "2.4.1+cu121"
    for f in UPSTREAM:
        src = OLD / "E007-native-resolution-routing/e007" / f
        assert sha(src) == revision_sha(OLD_TREE, src) == revision_sha(request["git"], src)
    for f in ("assets.json", "historical.json", "pip.freeze", "s2prune.diff"):
        assert snap[f] == sha(RUNS / "provenance" / f)
    return request


def tensor_sha(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes(order="C")).hexdigest()


@lru_cache(None)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)


@lru_cache(maxsize=8192)
def detokenize(generated):
    return tokenizer().decode(generated, skip_special_tokens=True)


@lru_cache(maxsize=2048)
def reconstruct(text, grids):
    """Expand a fixed chat string and derive temporal, row and column coordinates in NumPy."""
    from importlib import import_module
    mm = import_module("mmad")
    token = "<|vision_start|><|image_pad|><|vision_end|>"
    if len(grids) == 2:
        payload = (mm.INSTRUCTION + mm.ANSWER_INSTRUCTION + mm.REFERENCE_INSTRUCTION + token
                   + mm.QUERY_INSTRUCTION + token + mm.QUESTION_INSTRUCTION + text)
    else:
        assert len(grids) == 1
        payload = token + text
    template = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
                + payload + "<|im_end|>\n<|im_start|>assistant\n")
    raw = tokenizer().encode(template, add_special_tokens=False)
    positions, expanded = [], []
    offset = 0
    image = 0
    qstart = None
    for word in raw:
        if word != 151655:
            positions.append(np.full((3, 1), offset, dtype=np.int64))
            offset += 1
            expanded.append(word)
            continue
        t, ph, pw = grids[image]
        assert t == 1 and ph % 2 == pw % 2 == 0
        h, w = ph // 2, pw // 2
        qstart = len(expanded)
        grid = np.indices((1, h, w), dtype=np.int64).reshape(3, -1)
        positions.append(grid + offset)
        expanded.extend([word] * (h * w))
        offset += max(h, w)
        image += 1
    pos = np.concatenate(positions, axis=1)
    assert image == len(grids) and qstart is not None
    return tensor_sha(expanded), pos, qstart


def check_result(r, prompt, options, k, *, public, fixed=0, place=None, resize=False):
    """All questions must align including samples with invalid answers and ties."""
    n = r["n"]
    grids = tuple(map(tuple, r["grid"]))
    assert len(grids) == 1 + int(public)
    assert r["reference_n"] == (576 if public else 0)
    assert n == math.prod(grids[-1]) // 4 and r["k"] == k
    if public:
        assert grids[0] == (1, 48, 48) and (resize or grids[1] == grids[0])
    inp, pos, start = reconstruct(prompt, grids)
    assert inp == r["input_hash"] and r["length"] == r["text_n"] + k + r["reference_n"]
    assert r["length"] == pos.shape[1] - n + k
    if r["selected"] is None:
        assert n == k and r["selected_sha"] is None
        after = pos
    else:
        idx = np.array(r["selected"], dtype=np.int64)
        assert n > k and len(idx) == k and idx[0] >= 0 and idx[-1] < n and (idx[1:] > idx[:-1]).all()
        if place is not None:
            assert np.array_equal(idx, place)
        assert tensor_sha(idx) == r["selected_sha"]
        after = np.concatenate((pos[:, :start], pos[:, start + idx], pos[:, start+n:]), axis=1)
    assert tensor_sha(after) == r["position_hash"]
    if "pre_position_hash" in r:
        assert tensor_sha(pos) == r["pre_position_hash"]
    ids = r["generated_ids"]
    assert 0 < len(ids) == r["nt"] <= (fixed or (8 if public else 32))
    assert r["first_id"] == ids[0] and r["raw_response"] == detokenize(tuple(ids))
    if fixed:
        assert r["stop"] == "fixed" and len(ids) == fixed
    else:
        assert not set(ids[:-1]).intersection({151643, 151645})
        ended = ids[-1] in (151643, 151645)
        assert r["stop"] == ("eos" if ended else "limit")
        assert ended or len(ids) == (8 if public else 32)
    target_ids = list(range(32, 32 + len(options))) if public else [9454, 2753]
    assert r["option_ids"] == target_ids
    assert len(r["option_logits"]) == len(options) and all(map(math.isfinite, r["option_logits"]))
    if ids[0] in target_ids:
        assert max(r["option_logits"]) == r["option_logits"][target_ids.index(ids[0])]
    if not public:
        assert r["s"] == r["yes"] - r["no"]
        assert abs(r["s"] - (r["option_logits"][0] - r["option_logits"][1])) < 1e-4


def public_jobs():
    from .queue import successful
    from .quality import SHARDS
    jobs = successful("mmad")
    assert set(jobs) == {f"mmad-{j:03d}" for j in range(SHARDS)}, (len(jobs), SHARDS)
    return [RUNS / "jobs" / jobs[f"mmad-{j:03d}"] for j in range(SHARDS)]


def public_check(shard, path, images):
    """Stream all projections/arms side by side and enforce original question order."""
    from .quality import ARMS, COLUMNS, MANIFEST_SHA, SHARDS
    from importlib import import_module
    jsonl = import_module("mmad.score").jsonl
    req = verify_job(path, "quality")
    assert req["args"] == [str(shard)]
    batch = images[shard::SHARDS]
    qids = [q["id"] for image in batch for q in image["questions"]]
    assert len(set(qids)) == len(qids)
    summary = read(path / "summary.json")
    expected = dict(shard=shard, shards=SHARDS, images=len(batch), questions=len(qids),
                    arms=[a.name for a in ARMS], columns=list(COLUMNS), sha256=MANIFEST_SHA, ids=digest(qids))
    assert read(path / "selection.json") == expected
    assert all(summary[k] == v for k, v in expected.items())
    assert summary["generations"] == len(qids) * len(ARMS) * len(COLUMNS)
    records = {(a.name, c): iter(jsonl(path / f"{c}-{a.name}.jsonl.gz")) for a in ARMS for c in COLUMNS}
    for sample in batch:
        selections, visual = {}, None
        for q in sample["questions"]:
            for a in ARMS:
                prev = None
                for c in COLUMNS:
                    r = next(records[a.name, c])
                    assert (r["arm"], r["projection"], r["id"], r["image_id"], r["reference_id"]) == (
                        a.name, c, q["id"], sample["id"], sample["reference_id"])
                    assert visual is None or visual == r["visual_hash"]
                    visual = r["visual_hash"]
                    check_result(r, q["prompt"], q["options"], a.count(576), public=True)
                    assert selections.setdefault(a.name, r["selected_sha"]) == r["selected_sha"]
                    if a.method != "full":
                        assert sorted(r["route"]["selection_order"]) == r["selected"]
                    if a.method in ("uniform", "balanced"):
                        h, w = {("uniform", 3): (8, 24), ("uniform", 8): (3, 24),
                                ("balanced", 3): (12, 16), ("balanced", 8): (8, 9)}[a.method, a.divisor]
                        positions = [(int((y+.5) * 24/h) * 24 + int((x+.5) * 24/w))
                                     for y in range(h) for x in range(w)]
                        assert r["selected"] == positions
                    if prev is not None:
                        assert r["position_hash"] == prev["position_hash"]
                        assert 0 <= r["changed_logits"] <= 152064 and math.isfinite(r["logit_max_abs"])
                        assert max(abs(i - j) for i, j in zip(
                            r["option_logits"], prev["option_logits"], strict=True)) <= r["logit_max_abs"]
                    prev = r
    assert all(next(stream, None) is None for stream in records.values())
    return dict(shard=shard, run=path.name, gpu=req["index"], images=len(batch), n=len(qids),
                generations=summary["generations"], peak=summary["peak"], ids=digest(qids))
