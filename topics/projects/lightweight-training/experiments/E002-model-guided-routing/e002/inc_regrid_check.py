"""CPU acceptance of Z2. Reconstruct the two grids, routing, four votes and all issued answers.

The accepted S5 taps and N5 pixels tie the new control to the original images.
Only the primary 24x24 coordinate system enters the language model. For c,
the twelve positions and the 48 physical source cells are separate objects.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np
import torch

from . import inc_cascade_check as c, inc_score as score
from .cohort import Sample, view_key
from .config import EOS, digest
from .features import TAPS
from .inc_account import table
from .inc_attend_check import positions, tokenizer
from .inc_fuse import read, sha
from .inc_native import same
from .inc_order_check import validate_answer
from .main_table import candidates
from .runlog import tensor_digest, write_json


MODES = ("a", "b", "c")
SIDES = {"a": 24, "b": 24, "c": 12}
ANCHORS = [24*y+x for y in range(0, 24, 6) for x in range(0, 24, 6)]
QUADS = ("upper-left", "upper-right", "lower-left", "lower-right")
TAGS = ("dev", "match_cell", "match_sub", "top5_cos", "top5_pos")


def name(s, mode):
    assert s in c.SUPPORTS and mode in MODES
    return c.ARM + ("" if mode == "a" else "-"+mode) + (".r2" if s == "R2" else "")


def footprint(mode, selected):
    """Map merger addresses to physical top-left anchors and the union of input cells."""
    n = SIDES[mode]
    assert len(selected) == 12 and selected == sorted(set(selected)) and 0 <= selected[0] <= selected[-1] < n*n
    scale = 24//n
    anchors = [scale*(24*(i//n) + i%n) for i in selected]
    cells = sorted(i + 24*y + x for i in anchors for y in range(scale) for x in range(scale))
    assert len(set(cells)) == 12*scale**2 and max(cells) < 576
    return anchors, cells


@lru_cache(maxsize=2)
def layout(n):
    # Traverse complete 4x4 windows first, then the 2x2 subpatches of each cell.
    windows = [y*n+x for top in range(0, n, 4) for left in range(0, n, 4)
               for y in range(top, top+4) for x in range(left, left+4)]
    xy = [(2*(i//n)+dy, 2*(i%n)+dx) for i in windows for dy in (0, 1) for dx in (0, 1)]
    return tensor_digest(torch.tensor(windows)), tensor_digest(torch.tensor(xy))


def tower(proof, old, phases):
    """Check real per-layer counts, shared mean bytes, inverse-map checks and the dose."""
    dose, modes = proof["dose"], proof["modes"]
    assert set(modes) == set(MODES) and np.isfinite(list(dose.values())).all()
    assert type(dose["changed_rows"]) is int and 0 <= dose["changed_rows"] <= 2304 and dose["original_norm"] > 0
    assert np.isclose(dose["norm_ratio"], dose["mean_norm"]/dose["original_norm"], rtol=1e-6)
    assert 0 < dose["norm_ratio"] <= 1.004 and 0 < dose["rms_ratio"] <= 1.004
    # Means are rounded to BF16 before broadcast, so the residual need not be exactly orthogonal.
    assert dose["relative_l2"] >= 0 and abs(dose["relative_l2"]**2+dose["rms_ratio"]**2-1) < .01
    assert (dose["relative_l2"] == 0) == (dose["changed_rows"] == 0)
    base = modes["a"]["hashes"]
    assert all(base[k] == old[k] for k in ("h16", "h24", "z"))
    result = {}
    for mode, n in SIDES.items():
        d = modes[mode]
        rows, h = 4*n*n, d["hashes"]
        assert d["grid"] == [1, 2*n, 2*n] and d["patch"] == 2304 and d["merger"] == rows
        assert d["blocks"] == [rows]*32 and d["full"] == [8, 16, 24, 32]
        assert d["windows"] == list(range(0, rows+1, 64))
        assert set(h) == {"patch", "mean", "recovered", "h0", "window", "xy", "cos", "sin", "h16", "h24", "z"}
        assert all(re.fullmatch("[0-9a-f]{64}", v) for v in h.values())
        assert (h["window"], h["xy"]) == layout(n)
        assert phases.setdefault(n, (h["cos"], h["sin"])) == (h["cos"], h["sin"])
        assert h["patch"] == base["patch"] and h["mean"] == base["mean"]
        assert h["recovered"] == base["patch" if mode == "a" else "mean"]
        result[mode] = dict(**dose, patch=d["patch"], layer_inputs=sum(d["blocks"]), blocks=len(d["blocks"]),
                            block_rows=rows, merger=d["merger"], h0_norm=dose["original_norm" if mode == "a" else "mean_norm"])
    assert phases[12] != phases[24]
    # A locally constant image can have zero dose. Keep it in the denominator.
    if dose["changed_rows"]:
        assert modes["a"]["hashes"]["h0"] != modes["b"]["hashes"]["h0"]
    assert all(modes["c"]["hashes"]["h0"] != modes[m]["hashes"]["h0"] for m in ("a", "b"))
    return result


def geometry(mode, arrays):
    """Independent FP32 consensus and g16, h16, g24, h24 votes with stable tie resolution."""
    n = SIDES[mode]
    count = n*n
    ranks, result = [], {}
    assert set(arrays) == {"16", "24"}
    for k, raw in arrays.items():
        dev, cos = [np.asarray(raw[key], np.float32) for key in ("dev", "cos")]
        assert dev.shape == cos.shape == (count,) and np.isfinite([dev, cos]).all()
        g = np.float32(1)-cos
        assert np.min(dev-g) >= -.0001 and min(g.min(), dev.min()) >= -.0001 and dev.max() <= 2.0001
        rank = np.empty(count, dtype=np.float32)
        rank[np.argsort(-dev, kind="stable")] = np.arange(count, 0, -1, dtype=np.float32)/np.float32(count)
        ranks.append(rank)
        for tag, x in (("g", g), ("h", dev)):
            cells = np.argsort(-x, kind="stable")[:4].tolist()
            quad = [QUADS[2*(i//n >= n//2)+(i%n >= n//2)] for i in cells]
            result[tag+k] = dict(cells=cells, score=float(x[cells].astype(float).mean()),
                                 quadrant=max(quad, key=quad.count))
    votes = [result[k]["quadrant"] for k in c.ORDER]
    selected = sorted(np.argsort(-np.sqrt(ranks[0]*ranks[1]), kind="stable")[:12].tolist())
    return result, max(votes, key=votes.count), selected


def route(mode, d, cache):
    raw = d["arrays"]
    measured, vote, selected = geometry(mode, raw)
    assert d["geometry"] == measured and d["vote"] == vote and d["selected"] == selected
    anchors, cells = footprint(mode, selected)
    assert d["cells"] == anchors and d["anchors"] == ANCHORS
    rows = d["rows"]
    assert len(rows) == 4 and all(re.fullmatch("[0-9a-f]{64}", h) for h in rows)
    assert rows[1] == tensor_digest(torch.tensor(ANCHORS)) and rows[3] == tensor_digest(torch.tensor(anchors))
    assert set(d["layers"]) == set(raw)
    for k, x in raw.items():
        layer = d["layers"][k]
        assert all(re.fullmatch("[0-9a-f]{64}", layer[key]) for key in TAGS)
        assert layer["dev"] == tensor_digest(torch.tensor(x["dev"], dtype=torch.float32))
        assert layer["cos"] == tensor_digest(torch.tensor(x["cos"], dtype=torch.float32))
        if mode == "a":
            t = TAPS.index(int(k))
            assert all(layer[key] == tensor_digest(cache[key][t]) for key in TAGS)
            assert x["cos"] == cache["top5_cos"][t, :, 0].tolist()
    if mode == "a":
        assert rows[2] == tensor_digest(cache["z"][selected])
    return dict(g=measured["g16"]["score"], vote=vote, cells=cells, anchors=anchors)


def controls(root, manifest, questions, hashes):
    """Join accepted native responses, full control taps and BF16 images by immutable IDs."""
    short = c.load(root/"summary/short/audit.json", hashes)
    crop = c.load(root/"summary/crop/audit.json", hashes)
    assert short["manifest"] == crop["manifest"] == manifest and short["n"] == crop["n"] == 360
    assert short["source"] == str(root/"dataset") and "short01" in short["waves"]
    old, taps, pixels = {}, {}, {}
    for folder, ids, s, files, cmd in c.jobs(root, "short01", manifest, hashes, "e002.inc_context"):
        meta = folder/"provenance/native.json"
        cfg = c.load(meta, hashes)
        assert cfg["support"] == s and cfg["manifest"] == manifest and not cfg["shift"]
        assert c.ARM in cfg["arms"] and cfg["routes"] == files["e002/inc_context.py"]
        path = folder/"answers/native.jsonl"
        raw = read(path, hashes)
        assert sha(raw) == short["shards"][str(path)]["sha256"]
        for line in raw.splitlines():
            z = json.loads(line)
            if z["arm"] != c.ARM:
                continue
            key = z["question_id"]
            variant = "base" if s == "R1" else "r2"
            assert z["key"] == [c.ARM, variant, key] and z["variant"] == variant
            assert z["support"] == s and z["pair_id"] in ids and z["fingerprint"] == hashes[str(meta)]
            assert (s, key) not in old and z["test"] == "inc-native"
            old[s, key] = z
    assert set(old) == {(s, key) for s in c.SUPPORTS for key in questions}
    for file, h in crop["inputs"].items():
        if not file.endswith("/provenance/crop-items.jsonl"):
            continue
        path = Path(file)
        assert path.resolve().is_relative_to(root/"work/crop01")
        raw = read(path, hashes)
        assert sha(raw) == h
        for r in map(json.loads, raw.splitlines()):
            key = r["support"], r["view_id"]
            assert key not in taps and r["status"] == "passed"
            taps[key] = r
    assert len(taps) == 1440
    for r in c.rows(root/"summary/tone-float", manifest, hashes):
        for tag, field in (("Q", "query_id"), ("R", "support_id")):
            h = r[tag+"_O_bf16_sha256"]
            assert pixels.setdefault(r[field], h) == h
    assert len(pixels) == 900
    return old, taps, pixels, crop["inputs"]


def features(root, z, item, pair, ctrl, pixels, locked, hashes):
    s, view, ref = z["support"], z["view_id"], z["support_view"]
    assert ref == pair["support"][s] and z["image"] == item["image_sha256"]
    assert z["pixels_sha256"] == z["query"]["pixels_sha256"] == pixels[view]
    assert z["ref"]["pixels_sha256"] == pixels[ref]
    assert all(z[k] == ctrl[k] for k in ("pair_id", "role", "support", "support_view", "image", "view_id", "pixels_sha256"))
    path = root/"cache"/("features" if s == "R1" else "features-r2")/"qwen"/(view_key(view)+".pt")
    h = hashes[str(path)] = digest(path)
    assert h == locked[str(path)]
    old = torch.load(path, map_location="cpu", weights_only=True)
    assert tuple(old["taps"]) == TAPS and old["manifest"] == c.X_MANIFEST
    assert old["support_view_id"] == ref and old["ref_z"] == ctrl["ref"]["z"]
    assert all(z[k] == old[k] for k in ("view_id", "support", "pixels_sha256", "image"))
    assert tensor_digest(old["z"]) == ctrl["feature_hashes"]["z"]
    base = z["modes"]["a"]
    assert all(base[k] == ctrl[k] for k in ("geometry", "vote"))
    return old, str(path), h


@lru_cache(maxsize=1024)
def template(lm, body):
    ids = lm.ids_for(lm.template(body), [576, 576])
    assert lm.layout(ids) == [(15, 591), (593, 1169)]
    spans = lm.text_spans(ids, body)
    return tensor_digest(ids), ids.numel()-1152, spans.stem.numel(), spans.options.numel()


def decode(row, q, lm, endpoint):
    validate_answer(row, q)
    z = score.join(row, q)
    a = row["answer"]
    assert a["text"] == lm.tok.decode(a["ids"], skip_special_tokens=True)
    assert a["decode_first"] == (endpoint+1 if a["steps"] > 1 else None)
    eos = a["ids"][-1] in EOS
    assert a["stop"] == ("eos" if eos else "limit") and (eos or a["steps"] == q["max_new_tokens"])
    assert not any(t in EOS for t in a["ids"][:-1]) and a["first_in_candidates"] == (z["first"] in candidates(q))
    tokens, logits = a["top"]
    assert len(set(tokens)) == len(tokens) == len(logits) == 5 and np.isfinite(logits).all()
    assert logits == sorted(logits, reverse=True)
    if logits[0] > logits[-1]:
        tied = {t for t, value in zip(tokens, logits) if value == logits[0]}
        labels = ("Yes", "No") if q["kind"] == "binary" else list(q["options"])
        ranked = {t:z["scores"][k] for t, k in zip(candidates(q), labels, strict=True) if t in tied}
        assert z["library"] == min(tied) and z["tie"] == (len(ranked) > 1)
        assert z["first"] == (max(ranked, key=ranked.get) if z["tie"] else z["library"])
    return dict(z, budget=(16, 12))


def answer(row, parent, q, lm, mode, proof, source, cache_hash, ref):
    """Every a, including a reuse, must reconstruct the parent input and complete key."""
    key, s = q["question_id"], parent["support"]
    assert q["prefix"] == lm.prefix and row["question_id"] == row["asked_id"] == key
    assert row["arm"] == c.ARM and row["support"] == s and row["variant"] == parent["variant"]
    assert all(row[k] == q[k] for k in ("small_batch", "defect_code"))
    if row is not parent:
        assert row["test"] == "inc-regrid" and row["mode"] == mode and "reused_from" not in row
        assert row["key"] == [c.ARM, mode, key] and 0 <= row["seconds"] < np.inf
    template_hash, text, stem, opts = template(lm, q["body"])
    cells = torch.tensor(proof["cells"])
    ri, pos = positions(16, cells, text)
    trace = dict(template_sha256=template_hash, pos_sha256=tensor_digest(pos))
    assert proof["questions"][key] == trace
    assert row["input"] == dict(rows_query=12, rows_ref=16, length=text+28, text_tokens=text,
                                stem_tokens=stem, option_tokens=opts, query_index=(593+cells).tolist())
    expected = dict(**trace, row_hashes=proof["rows"], ref_anchors=ri.tolist(), query_cells=cells.tolist(), support=s)
    assert all(row["selection"][k] == v for k, v in expected.items())
    if mode == "a":
        old = parent["selection"]
        assert old["support_view_id"] == ref and old["source"] == source and old["source_hash"] == cache_hash
        assert all(old[k] == v for k, v in expected.items())
        assert same(row, parent) and row["answer"] == parent["answer"] and row["margin"] == parent["margin"]
    else:
        assert row is not parent and trace["template_sha256"] == parent["selection"]["template_sha256"]
    return decode(row, q, lm, int(pos.max()))


def shard(root, folder, s, files, cmd, hashes):
    config = folder/"provenance/regrid.json"
    meta = c.load(config, hashes)
    fp = hashes[str(config)]
    assert cmd[cmd.index("--pairs")+1] == str(folder/"pairs.json")
    assert meta["input"] == hashes[str(folder/"pairs.json")] and meta["manifest"] == c.X_MANIFEST
    assert meta["source"] == str(root/"dataset") and meta["support"] == s
    assert meta["arm"] == c.ARM and meta["modes"] == list(MODES)
    assert meta["short"] == hashes[str(root/"summary/short/audit.json")]
    for key, file in (("module", "inc_regrid.py"), ("vision", "inc_regrid_vision.py")):
        assert meta[key] == files["e002/"+file] == digest(Path(__file__).with_name(file))
    last = json.loads(read(folder/"logs/timing.jsonl", hashes).splitlines()[-1])
    assert last["event"] == "end" and last["status"] == "passed" and last["fingerprint"] == fp
    raw = read(folder/"answers/regrid.jsonl", hashes)
    cert = read(folder/"provenance/regrid-items.jsonl", hashes)
    assert last["notes"]["sha"] == sha(raw) and last["notes"]["certificates"] == sha(cert)
    actual = {}
    for row in map(json.loads, raw.splitlines()):
        key = tuple(row["key"])
        assert key == (c.ARM, row["mode"], row["question_id"]) and key not in actual
        assert row["support"] == s and row["fingerprint"] == fp and row["status"] == "passed"
        actual[key] = row
    assert len(actual) == last["notes"]["rows"] == last["counts"]["answers"]
    return actual, map(json.loads, cert.splitlines()), last["counts"], fp


def process(root, stage):
    hashes = {}
    pairs, groups, manifest = c.cohort(root/"dataset/data", hashes)
    assert manifest == c.X_MANIFEST and len(groups) == 720 and len(pairs) == 360
    sample = Sample(root/"dataset")
    qs = sample.by_question
    assert sample.manifest_sha256 == manifest
    assert Counter(q["kind"] for q in qs.values()) == {"binary":720, "type":720, "location":688}
    parents, taps, pixels, locked = controls(root, manifest, qs, hashes)
    lm = tokenizer()
    phases, images, pooled, signals = {}, {}, {}, {}
    preds = defaultdict(dict)
    costs, counts, seen = [], Counter(), set()
    for folder, ids, s, files, cmd in c.jobs(root, stage, manifest, hashes, "e002.inc_regrid"):
        actual, records, expected, fp = shard(root, folder, s, files, cmd, hashes)
        assert ids and set(ids) <= pairs.keys()
        cnt = Counter(pairs=len(ids), supports=len({pairs[i]["support"][s] for i in ids}))
        order = [(pid, role, pairs[pid][role]["view_id"]) for pid in ids for role in c.SIDES]
        for z, (pid, role, view) in zip(records, order, strict=True):
            assert z["status"] == "passed" and z["fingerprint"] == fp and z["support"] == s
            assert (z["pair_id"], z["role"], z["view_id"]) == (pid, role, view) and z["key"] == [view]
            assert (s, view) not in seen and set(z["modes"]) == set(MODES)
            seen.add((s, view))
            pair, ref = pairs[pid], z["support_view"]
            ctrl = taps[s, view]
            cache, source, h = features(root, z, sample.items[view], pair, ctrl, pixels, locked, hashes)
            cost = {}
            for tag, image, prior in (("query", view, ctrl["feature_hashes"]), ("ref", ref, ctrl["ref"])):
                assert images.setdefault(image, z[tag]) == z[tag]
                cost[tag] = tower(z[tag], prior, phases)
            cnt["queries"] += 1
            questions = sample.questions_of(view)
            for mode in MODES:
                arm, d = name(s, mode), z["modes"][mode]
                assert set(d["questions"]) == {q["question_id"] for q in questions}
                signals[arm, view] = route(mode, d, cache)
                assert pooled.setdefault((ref, mode), d["rows"][:2]) == d["rows"][:2]
                costs.append(dict(pair_id=pid, role=role, support=s, mode=mode, arm=arm, view_id=view,
                                  product=pair["product"], camera=pair["camera"], batch=pair["batch"], support_view=ref,
                                  **{tag+"_"+k:v for tag, values in cost.items() for k,v in values[mode].items()}))
                for q in questions:
                    key = q["question_id"]
                    parent = parents[s, key]
                    if mode == "a" and pid != ids[0]:
                        row = parent
                        cnt["reuse"] += 1
                    else:
                        row = actual.pop((c.ARM, mode, key))
                        cnt["replays"] += int(mode == "a")
                        cnt["answers"] += 1
                        cnt["generated"] += row["answer"]["steps"]
                    assert key not in preds[arm]
                    preds[arm][key] = answer(row, parent, q, lm, mode, d, source, h, ref)
        assert not actual and Counter(expected) == cnt, (folder, expected, cnt)
        counts.update(cnt)
    assert len(seen) == 1440 and seen == taps.keys() and images.keys() == pixels.keys()
    assert len(costs) == len(signals) == 4320 and len(preds) == 6
    assert all(rows.keys() == qs.keys() for rows in preds.values())
    assert counts["answers"]-counts["replays"] == 4*len(qs)
    assert counts["reuse"]+counts["replays"] == 2*len(qs)
    return hashes, counts, costs, preds, pairs, sample, signals


def save(root, stage, out):
    if not __debug__:
        raise RuntimeError("CPU acceptance requires Python assertions")
    assert not out.exists()
    root = root.resolve(strict=True)
    hashes, counts, costs, preds, pairs, sample, signals = process(root, stage)
    manifest = sample.manifest_sha256
    results = defaultdict(list)
    results["cost"] = costs
    previous = {x["arm"]:x for x in c.rows(root/"summary/short", manifest, hashes, "main.csv")}
    for s in c.SUPPORTS:
        base, ref = {}, name(s, "a")
        for mode in MODES:
            arm = name(s, mode)
            cells = {v:signals[arm, v]["cells"] for v in sample.items}
            main, rows, products = score.metrics(arm, preds[arm], pairs, sample.items, cells)
            assert main["budget"] == "16+12"
            results["main"].append(main)
            results["products"].extend(products)
            if mode == "a":
                for k in ("within_auc", "hits", "fp", "V_location", "N_type", "V_joint", "pair_wins", "mean_coverage"):
                    assert np.isclose(float(previous[ref][k]), main[k])
                base = rows
            else:
                for change in score.compare(base, rows):
                    results["flips"].append(dict(reference=ref, arm=arm, **change))
            for pid, row in rows.items():
                pair = pairs[pid]
                detail = dict(batch=pair["batch"], support=s, mode=mode)
                for role, side in c.SIDES.items():
                    v = pair[role]["view_id"]
                    info = signals[arm, v]
                    detail["location_"+side] = sample.by_question.get(v+"::location", {}).get("truth_semantic")
                    for k, x in info.items():
                        detail[k+"_"+side] = json.dumps(x) if isinstance(x, list) else x
                results["cases"].append(dict(row, **detail))
    out.mkdir(exist_ok=False, parents=True)
    signs = {}
    for key, data in results.items():
        f = out/(key+".csv")
        table(f, data)
        signs[f.name] = digest(f)
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), root=str(root), stage=stage,
        manifest=manifest, inputs=hashes, counts=counts, sha=signs, module=digest(__file__),
        scorer=digest(score.__file__), n=len(pairs),
        scope="X only. cost.csv repeats each support per query. Dose compares projected original to broadcast mean. "
              "Layer inputs are row counts, not latency. cases coverage is physical union on the 24x24 grid. "
              "inc_score hit10/fp10 and hit5/fp5 pool batches for calibration. Use separate by-batch analysis for Z2."))
    print(out, {k:len(v) for k,v in results.items()}, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", default="regrid01")
    parser.add_argument("--out", type=Path, required=True)
    save(**vars(parser.parse_args()))
