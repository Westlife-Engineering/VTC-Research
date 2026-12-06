"""Shared loaders for the gpu39 diagnostics (CPU only)."""

import hashlib
import importlib.util
import json
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
RECORDS = EXP / "diagnostics/records"
RUNS = Path.home() / "vtc-runs/other-algorithms-baselines"
OLD_REFCOCO = Path.home() / "vtc-runs/fourier-llava/refcoco-val-v1"
ACCEPTANCE = RUNS / "acceptance/refcoco/refcoco.json"
INPUTS = RUNS / "diag-inputs"
GENERATION = {"do_sample": False, "temperature": 0.0, "top_p": None, "num_beams": 1, "use_cache": True,
              "pad_token_id": 0}
STRATA = ("landscape", "portrait", "square")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def one(folder, pattern):
    found = sorted(Path(folder).rglob(pattern))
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


def accepted_chunk(arm, key):
    """Accepted attempt folder of one RefCOCO chunk from the strict acceptance record."""
    record = json.loads(ACCEPTANCE.read_text())["arms"][arm]["chunks"][key]
    if record["n"] <= 0:
        raise ValueError(f"Chunk {arm}/{key} was not accepted")
    return Path(record["path"])


def archive(arm, keys):
    """Archived inputs and answers of one arm for the given chunks, by (chunk, doc_id)."""
    out = {}
    for key in sorted(set(keys)):
        folder = accepted_chunk(arm, key)
        trace = {row["doc_id"]: row for row in lines(folder / "trace.jsonl")}
        samples = {row["doc_id"]: row for row in lines(one(folder, "*_samples_*.jsonl"))}
        if trace.keys() != samples.keys():
            raise ValueError(f"Trace and samples disagree in {folder}")
        for idx in trace:
            out[key, idx] = dict(trace=trace[idx], sample=samples[idx])
    return out


def pinned_scorer():
    """The pinned RefCOCO REC scorer (same file every chunk task symlinks to)."""
    path = INPUTS / "refcoco/utils_rec.py"
    if path.resolve() != (Path.home() / "vtc-envs/fourier-llava/env/lib/python3.10/site-packages/"
                          "lmms_eval/tasks/refcoco/utils_rec.py").resolve():
        raise ValueError("The subset task does not use the pinned scorer")
    spec = importlib.util.spec_from_file_location("diag_pinned_utils_rec", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def size_groups():
    """The 955 RefCOCO expressions in three groups by the referent's share of the image area (terciles), with the
    largest share of the first two groups; and the two shares that separate the groups."""
    expressions = json.loads((RECORDS / "refcoco-sample.json").read_text())["expressions"]
    share = {e["subset_id"]: 100 * (e["bbox_raw"][2] * e["bbox_raw"][3]) / (e["width"] * e["height"]) for e in expressions}
    order = sorted(share, key=lambda i: share[i])
    third = len(order) // 3
    return (("小目标", order[:third]), ("中目标", order[third:2 * third]), ("大目标", order[2 * third:])), \
        [share[order[third - 1]], share[order[2 * third - 1]]]


def size_borders():
    """How the three referent-size groups are cut: the shares that separate them, and whether two expressions
    with the same share sit on opposite sides of a border (the groups are cut by rank, so a tie is split)."""
    expressions = json.loads((RECORDS / "refcoco-sample.json").read_text())["expressions"]
    share = {e["subset_id"]: 100 * (e["bbox_raw"][2] * e["bbox_raw"][3]) / (e["width"] * e["height"]) for e in expressions}
    groups, borders = size_groups()
    return dict(low=borders[0], high=borders[1], sizes=[len(g[1]) for g in groups],
                split_ties=[dict(share=share[groups[k][1][-1]], count=sum(abs(v - share[groups[k][1][-1]]) < 1e-9 for v in share.values()))
                            for k in (0, 1) if share[groups[k][1][-1]] == share[groups[k + 1][1][0]]])


def restore(box, width, height):
    """Map a box predicted on the padded square back to the original image (audit §3)."""
    side = max(width, height)
    offset_x, offset_y = (side - width) // 2, (side - height) // 2
    return [(box[0] * side - offset_x) / width, (box[1] * side - offset_y) / height,
            (box[2] * side - offset_x) / width, (box[3] * side - offset_y) / height]
