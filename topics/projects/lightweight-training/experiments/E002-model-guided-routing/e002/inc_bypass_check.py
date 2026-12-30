"""CPU acceptance for Z3. Verify both local bypass spans, routes, answers and costs.

The native-grid checks and the independent historical sources are shared
with Z2. No reduced-resolution coordinates reach the question template.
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

from . import inc_cascade_check as c, inc_score as score, inc_regrid_check as native
from .cohort import Sample
from .config import digest
from .inc_account import table
from .inc_attend_check import positions, tokenizer
from .inc_fuse import read, sha
from .inc_native import same
from .inc_regrid_check import controls, features, template, decode
from .runlog import tensor_digest, write_json


MODES = ("a", "i", "s", "b", "c", "d")
ROWS = dict(a=2304, i=0, s=2304, b=2304, c=576, d=576)
DOSE = ("original_norm", "mean_norm", "norm_ratio", "rms_ratio", "relative_l2", "changed_rows",
        "quant_max_abs", "quant_relative_l2", "exit_quant_max_abs", "exit_quant_relative_l2",
        "update_relative_l2", "update_changed_rows", "detail_relative_l2", "remaining_detail_l2")


def name(s, mode):
    assert s in c.SUPPORTS and mode in MODES
    return c.ARM + ("" if mode == "a" else "-"+mode) + (".r2" if s == "R2" else "")


@lru_cache(maxsize=1)
def layout():
    """Independent native traversal. Every compact cell keeps only its physical top-left phase."""
    xy = [(8*y+2*dy, 8*x+2*dx) for y in range(6) for x in range(6)
          for dy in range(4) for dx in range(4)]
    window, full = native.layout(24)
    return dict(window=window, xy=full, compact=tensor_digest(torch.arange(0,2304,4)),
                compact_xy=tensor_digest(torch.tensor(xy)))


def _hashes(h, keys):
    assert set(h) == set(keys) and all(re.fullmatch("[0-9a-f]{64}", v) for v in h.values())


def _span(mode, proof):
    h, dose = proof["hashes"], proof["dose"]
    fields = {"entry", "mu", "broadcast", "y", "exit"}
    _hashes(h, fields if mode == "i" else fields | {"start", "raw"})
    assert set(dose) == set(DOSE) and all(np.isfinite(v) and v >= 0 for v in dose.values())
    for k in ("changed_rows", "update_changed_rows"):
        assert type(dose[k]) is int and 0 <= dose[k] <= 2304
    assert dose["original_norm"] > 0 and 0 <= dose["rms_ratio"] <= 1.004
    assert np.isclose(dose["norm_ratio"], dose["mean_norm"]/dose["original_norm"], rtol=1e-6)
    assert abs(dose["relative_l2"]**2+dose["rms_ratio"]**2-1) < .01
    assert (dose["relative_l2"] == 0) == (dose["changed_rows"] == 0)
    assert (dose["update_relative_l2"] == 0) == (dose["update_changed_rows"] == 0)
    if dose["changed_rows"]:
        assert h["entry"] != h["broadcast"]
    if dose["update_changed_rows"]:
        assert h["entry"] != h["exit"]
    for prefix in ("", "exit_"):
        assert dose[prefix+"quant_relative_l2"] <= .004
    if mode == "i":
        assert h["mu"] == h["y"] and h["entry"] == h["exit"]
        assert dose["update_changed_rows"] == dose["detail_relative_l2"] == 0
        assert all(dose[k] == dose["exit_"+k] for k in ("quant_relative_l2", "quant_max_abs"))
    else:
        source = {"a":"entry", "s":"entry", "b":"broadcast", "c":"mu", "d":"mu"}[mode]
        assert h["start"] == h[source]
        if mode == "a":
            assert h["exit"] == h["raw"]
        if mode in ("c", "d"):
            assert h["y"] == h["raw"] and dose["exit_quant_max_abs"] == dose["exit_quant_relative_l2"] == 0
        if mode in ("s", "b", "c") and h["mu"] == h["y"]:
            assert h["entry"] == h["exit"]
        if mode == "d":
            assert dose["remaining_detail_l2"] == 0
            if h["mu"] == h["y"]:
                assert h["exit"] == h["broadcast"]
    return dose


def tower(proof, old, phases):
    modes = proof["modes"]
    assert set(modes) == set(MODES)
    base = modes["a"]["hashes"]
    assert all(base[k] == old[k] for k in ("h16", "h24", "z"))
    fixed = layout()
    angles = ("cos", "sin", "compact_cos", "compact_sin")
    result = {}
    for mode, n in ROWS.items():
        p = modes[mode]
        h, spans = p["hashes"], p["spans"]
        _hashes(h, (*fixed, *angles, "patch", "h0", "h16", "h24", "z"))
        assert p["grid"] == [1, 48, 48] and p["patch"] == p["merger"] == 2304
        assert p["blocks"] == [2304]*8 + [n]*7 + [2304] + [n]*7 + [2304]*9
        assert p["full"] == [8, 16, 24, 32] and p["windows"] == list(range(0,2305,64))
        assert p["compact_windows"] == (list(range(0,577,16)) if n == 576 else [])
        assert all(h[k] == v for k,v in fixed.items())
        assert all(phases.setdefault(k, h[k]) == h[k] for k in angles)
        assert h["cos"] != h["compact_cos"] and h["sin"] != h["compact_sin"]
        assert h["patch"] == base["patch"] and h["h0"] == base["h0"]
        assert set(spans) == {"8", "16"}
        cost = dict(patch=p["patch"], layer_inputs=sum(p["blocks"]), blocks=sum(v > 0 for v in p["blocks"]),
                    block_rows=n, merger=p["merger"])
        for k in ("8", "16"):
            measured = _span(mode, spans[k])
            cost.update({f"h{k}_"+field: measured[field] for field in DOSE})
        assert set(p["vs_a"]) == {"h16", "h24", "z"}
        for key, drift in p["vs_a"].items():
            assert set(drift) == {"changed_rows", "relative_l2"}
            changed, rel = drift["changed_rows"], drift["relative_l2"]
            assert type(changed) is int and 0 <= changed <= (576 if key == "z" else 2304)
            assert np.isfinite(rel) and rel >= 0 and (changed == 0) == (rel == 0)
            if changed:
                assert h[key] != base[key]
            cost.update({key+"_vs_a_"+field: value for field,value in drift.items()})
        result[mode] = cost
    # First stage has identical inputs. The second stage depends on each intervention.
    starts = {m: p["spans"]["8"] for m,p in modes.items()}
    for field in ("entry", "mu", "broadcast"):
        assert len({s["hashes"][field] for s in starts.values()}) == 1
    for field in DOSE[:8]:
        assert len({s["dose"][field] for s in starts.values()}) == 1
    for left, right in (("a","s"), ("c","d")):
        for field in ("raw", "y"):
            assert starts[left]["hashes"][field] == starts[right]["hashes"][field]
    return result


def route(mode, d, cache):
    """Apply Z2's 24x24 validator with or without the native-cache identity check."""
    assert mode in MODES
    return native.route("a" if mode == "a" else "b", d, cache)


def answer(row, parent, q, lm, mode, proof, source, cache_hash, ref):
    """Every a, including a reuse, must reconstruct the parent input and complete key."""
    key, s = q["question_id"], parent["support"]
    assert q["prefix"] == lm.prefix and row["question_id"] == row["asked_id"] == key
    assert row["arm"] == c.ARM and row["support"] == s and row["variant"] == parent["variant"]
    assert mode in MODES and all(row[k] == q[k] for k in ("small_batch", "defect_code"))
    if row is not parent:
        assert row["test"] == "inc-bypass" and row["mode"] == mode and "reused_from" not in row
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
    config = folder/"provenance/bypass.json"
    meta = c.load(config, hashes)
    fp = hashes[str(config)]
    assert cmd[cmd.index("--pairs")+1] == str(folder/"pairs.json")
    assert meta["input"] == hashes[str(folder/"pairs.json")] and meta["manifest"] == c.X_MANIFEST
    assert meta["source"] == str(root/"dataset") and meta["support"] == s
    assert meta["arm"] == c.ARM and meta["modes"] == list(MODES)
    assert meta["short"] == hashes[str(root/"summary/short/audit.json")]
    for key, file in (("module", "inc_bypass.py"), ("vision", "inc_bypass_vision.py"),
                      ("prefix", "vision.py"), ("geometry", "inc_regrid_vision.py"), ("routing", "inc_regrid.py")):
        assert meta[key] == files["e002/"+file] == digest(Path(__file__).with_name(file))
    last = json.loads(read(folder/"logs/timing.jsonl", hashes).splitlines()[-1])
    assert last["event"] == "end" and last["status"] == "passed" and last["fingerprint"] == fp
    raw = read(folder/"answers/bypass.jsonl", hashes)
    cert = read(folder/"provenance/bypass-items.jsonl", hashes)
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
    for folder, ids, s, files, cmd in c.jobs(root, stage, manifest, hashes, "e002.inc_bypass"):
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
    assert len(costs) == len(signals) == 1440*len(MODES) and len(preds) == 2*len(MODES)
    assert all(rows.keys() == qs.keys() for rows in preds.values())
    assert counts["answers"]-counts["replays"] == 2*(len(MODES)-1)*len(qs)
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
        scorer=digest(score.__file__), native_check=digest(native.__file__), n=len(pairs),
        scope="X only. cost.csv repeats each support per query. block_rows counts each of 14 intervened blocks. "
              "h8/h16 dose compares each entrance to its rounded broadcast mean. Updates compare exit to entry. "
              "detail_relative_l2 measures the change in centered rows relative to full entry L2. "
              "vs_a checks all 2304 rows at H16/H24 and all 576 merger rows. "
              "Layer inputs are row counts, not latency. cases coverage is physical union on the 24x24 grid. "
              "inc_score hit10/fp10 and hit5/fp5 pool batches for calibration. Use separate by-batch analysis for Z3."))
    print(out, {k:len(v) for k,v in results.items()}, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", default="bypass01")
    parser.add_argument("--out", type=Path, required=True)
    save(**vars(parser.parse_args()))
