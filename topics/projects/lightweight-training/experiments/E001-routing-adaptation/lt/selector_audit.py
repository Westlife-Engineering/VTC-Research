"""CPU checks for frozen VS1 and optional all-crossed VS2. Masks are strictly post hoc."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from . import field_order as fo, reference_score as rs, selection_audit as sa
from .control_score import digest, load_panels, read, run_predictions, stable
from .resolution import LOW, pool_groups
from .score import slices
from .score_io import FIELDS, check

DEVS = ("dev1", "dev2")
POINT = ("selector", "wide", "div", "r69-1s")
ROUTES = {16: (*POINT, "pool"), 64: (*POINT, "pool", "full")}
TRAIN = {16: (*POINT, "pool", "full"), 64: (*POINT, "full")}
TAPS = [8, 16, 24]
TUNE = "05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d"
STREAM = "6fd5f1c5bb35beea149d83a05b71cb87e192700d24f08878f78715716397d680"
SELECTOR = "9f3ec1daa58a979acea2f4e2ff9818c9c6989428e1491661ffbee86b195a4cc5"
GATE = "be6f2d6ade79f867afe39bccbe2480304b5af3521afab87f3bafa54767e9e352"
VS0 = "43124dd591f5716663e2c5d8ac18267bc3bd233da00be6afa72f2590d8a4fb60"
# Prior label, run, VS adapter to match, included routes only. Never scan unrelated panels.
PRIOR = (
    ("VS0-16-none", "20261228T015048Z-gpu41-5f7b6d486af14e42b27f8d4526d2e659", "none", ROUTES[16]),
    ("VS0-16-m512", "20261228T015048Z-gpu41-86088ec394a144ddb596c683dff81863", "m512", ROUTES[16]),
    ("VS0-64-none", "20261228T015048Z-gpu41-657afc05668648478beaab67d90846aa", "none", ROUTES[64]),
    ("VS0-64-m512", "20261228T015048Z-gpu41-545cfee6e999453d815b868748211f13", "m512", ROUTES[64]),
    ("B1-raw-0", "20261227T212247Z-gpu41-ce7a4fbf140a43b69812c2e502ff1730", "none", ("div", "pool")),
    ("B1-raw-1", "20261227T212247Z-gpu41-6e16e5a159a84cc7a692063540989655", "none", ("full",)),
    ("B1-m512", "20261227T212737Z-gpu41-7d8bcd2e5e174828acdb0ca14c208d80", "m512", ("div", "pool")),
    ("B1-ext-0", "20261227T212738Z-gpu41-d02ef0ea04b84c5b9e16bf75fbc47372", "m512", ("full",)),
    ("R69-dev-1-none", "20261227T221746Z-gpu41-c5229e5804f74f199880d76eef4cdcd7", "none", ("wide", "r69-1s")),
    ("R69-dev-1-m512", "20261227T221747Z-gpu41-36b5ce81886d454db1986e51c08cdf13", "m512", ("wide", "r69-1s")),
    ("G1-16-m", "20261227T225129Z-gpu41-abf73c15d24f45b49fe19eee0be2370e", "m512", ("wide",)),
    ("C1-dev-wide", "20261227T213946Z-gpu41-4c7dd3fb7e4144779fefda2e82246418", "vs2_64_wide", ("wide",)),
    ("M2-dev-mlp-w", "20261227T223244Z-gpu41-c2f9e86bbf9d4311a1aca7a14af59b2c", "vs2_16_wide", ("wide",)),
)


def registered(d, root, exp, action="eval"):
    """Require the experiment ledger, not just a successful process or local evidence file."""
    path = exp/"results/runs"/(d.name+".json")
    check(d == root/"runs"/d.name and path.is_file(), f"missing registration {d}")
    entry = read(path)
    check(entry["status"] == "passed" and entry["action"] == action and entry["run_id"] == d.name
          and entry["artifact_uri"] == str(d) and entry["acceptance"]["complete"]
          and entry["acceptance"]["rc"] == 0, f"unaccepted {d}")
    index = d/"evidence.json"
    proof, = entry["evidence"]
    check(proof["uri"] == str(index) and proof["sha256"] == digest(index), "registration evidence")
    ledger = read(index)
    for name in ("config.json", "request.json", "exit.json", "result.json"):
        check(digest(d/name) == ledger[name]["sha256"], "receipt "+name)
    c, res = read(d/"config.json"), read(d/"result.json")
    check(entry["config_hash"] == ledger["config.json"]["sha256"] == read(d/"request.json")["config_sha256"]
          and entry["label"] == c["label"] and c["action"] == action and res["complete"]
          and read(d/"exit.json")["status"] == "passed" and entry["split"] == c["panels"], "run identity")
    src = Path(c["source_dir"])
    check(entry["working_tree_hash"] == digest(src/"sha256.json") == c["source_hash"]
          and str(src) == entry["snapshot_uri"], "snapshot identity")
    manifest = read(src/"sha256.json")
    for name, h in manifest.items():
        if name.startswith("lt/") and name.endswith(".py"):
            check(digest(src/name) == h, "source drift "+name)
    check(c["side"] == 448 and c["ref_k"] == [16] and c["slots"] == [0]
          and c["taps"] in ([16], TAPS) and c["model_revision"] == rs.MODEL
          and c["dataset_revision"] == rs.DATA and c["seed"] == 42 and c["deterministic"]
          and c["attention"] == "sdpa" and c["precision"] == "BF16 host / FP32 adapter"
          and not any(c.get(key) for key in ("feature", "control", "route_k", "mass_base", "pool",
                      "scan_order", "pixel_mirror", "map_factor", "reference_factor")), "host protocol")
    if "selector" in c["routes"]:
        check(manifest["lt/vision_selector.py"] == SELECTOR and c["require_cache"], "selector version")
    return c, res, dict(registration=digest(path), evidence=proof["sha256"], config=entry["config_hash"])


def release(exp):
    from . import vision_selector as vs
    spec = exp/"configs/vs0.json"
    check(digest(spec) == VS0, "VS0 config")
    job = read(spec)["jobs"][0]
    head = vs.config()
    check(head == job["selector"] and digest(vs.HEAD) == head["sha256"]
          and digest(vs.UPSTREAM) == vs.SRC_HASH, "unmatched scorer")
    gate = Path(job["gate"])
    check(digest(gate) == GATE, "gate drift")
    return head, str(gate), read(gate)


def training(c, res, train, root, exp, head, gate):
    checkpoint = Path(c["init"])
    d = checkpoint.parent
    t, result, proof = registered(d, root, exp, "train")
    k = 256 if train == "full" else c["k"]
    name = {("wide", 16): "M2-mlp-wide", ("wide", 64): "C1-wide"}.get((train, k), f"VS2-{k}-{train}")
    check(t["label"] == name and t["routes"] == [train] and t["k"] == k
          and t["panels"] == ["tune"] and t["fields"] == list(FIELDS[:3])
          and t["manifests"] == {str(root/"manifests/tune.jsonl"): TUNE}
          and (t["start"], t["stop"], t["stride"]) == (0, None, 1)
          and t["objects_per_step"] == 8 and t["lr"] == .0001 and t["arch"] == c["arch"] == "m512"
          and t["init_sha256"] == rs.INIT and (t["require_cache"] or train == "r69-1s"), "training plan")
    check(checkpoint.name == "step-00048.pt" and result["items"] == 384 and result["step"] == 48
          and result["training_routes"] == {train: 384} and result["teacher_calls"] == 0
          and result["model_hash"] == res["weights"] and result["trainable"] == 3674112
          and c["init_sha256"] == read(d/"evidence.json")[checkpoint.name]["sha256"]
          == digest(checkpoint), "trained checkpoint")
    order = read(d/"stream.json")
    cleaned = [{key: value for key, value in x.items() if key not in ("route", "k")} for x in order]
    check(digest(d/"stream.json") == result["stream"] == read(d/"evidence.json")["stream.json"]["sha256"]
          and sha256(json.dumps(cleaned, sort_keys=True).encode()).hexdigest() == STREAM
          and all(x["route"] == train and x["k"] == k for x in order), "tune stream mismatch")
    if train == "selector":
        check(t["selector"] == head, "train head")
    if train == "r69-1s":
        check(t["gate"] == gate and t["gate_sha256"] == GATE and t["taps"] == TAPS, "train gate")
    return dict(label=name, run_id=d.name, train_k=k, train_route=train, stream=result["stream"],
                matched_order=STREAM,
                taps=t["taps"], cache_writes=result["cache_writes"], weights=result["model_hash"], checkpoint=c["init_sha256"], **proof)


def expected(phase):
    return {f"{phase}-{k}-{w}": (k, w if phase == "VS1" else f"vs2_{k}_{w.replace('-', '_')}", w)
            for k in ROUTES for w in (("none", "m512") if phase == "VS1" else TRAIN[k])}


def frozen(root, exp, paths, vs2):
    head, gate, gate_data = release(exp)
    jobs, train_receipts, shared = [], {}, {}
    for phase, dirs in [("VS1", paths), ("VS2-dev", vs2)]:
        if phase == "VS2-dev" and not dirs:
            continue
        pending = expected(phase)
        for d in dirs:
            c, res, proof = registered(d, root, exp)
            check(c["label"] in pending, "unknown or repeated "+c["label"])
            k, adapter, w = pending.pop(c["label"])
            check(c["k"] == k and c["adapter"] == adapter and c["routes"] == list(ROUTES[k])
                  and c["panels"] == list(DEVS) and c["stop"] is None and c["taps"] == TAPS
                  and c["selector"] == head and c["gate"] == gate and c["gate_sha256"] == GATE
                  and not c.get("selector_check") and res["cache_writes"] == 0
                  and res["cache_hits"] == 768, "VS protocol "+c["label"])
            if phase == "VS1":
                check((w == "none" and c.get("arch") is None and res["weights"] == "none")
                      or (w == "m512" and c["arch"] == "m512" and c["init_sha256"] == rs.INIT
                          and res["weights"] == rs.WEIGHTS), "VS1 checkpoint")
            else:
                linked = training(c, res, w, root, exp, head, gate)
                stable(train_receipts, linked["label"], linked, "checkpoint reuse")
            stable(shared, phase, c["source_hash"], "within-phase snapshot")
            jobs.append((d, c, proof, adapter, ROUTES[k]))
        check(not pending, f"incomplete {phase} {list(pending)}")
    return jobs, train_receipts, head, gate_data


def old_jobs(root, exp, vs2):
    for label, run, adapter, routes in PRIOR:
        if adapter.startswith("vs2_") and not vs2:
            continue
        d = root/"runs"/run
        c, _, proof = registered(d, root, exp)
        check(c["label"] == label and set(routes) <= set(c["routes"]), "prior endpoint")
        if label.startswith("VS0-"):
            check(c["selector_check"] and c["selector"] == read(exp/"configs/vs0.json")["jobs"][0]["selector"]
                  and c["gate_sha256"] == GATE and c["taps"] == TAPS, "VS0 replay")
        yield d, c, proof, adapter, routes


def cutoff(slot):
    m, idx = slot["meta"], slot["idx"]
    values = np.asarray(m["scores"], np.float64)
    k = len(idx)
    check(values.shape == (256,) and np.isfinite(values).all()
          and np.array_equal(values, values.astype(np.float32))
          and not np.any(values.astype(np.float32).view(np.uint32) & 0xffff), "BF16 scores")
    cut = float(np.partition(values, -k)[-k])
    strict = int((values > cut).sum())
    tied = int((values == cut).sum())
    check((cut, strict, tied) == (m["cutoff"], m["strict"], m["tied"])
          and len(set(idx)) == k and np.all(values[idx] >= cut)
          and (values[idx] > cut).sum() == strict, "invalid top-k or tie receipt")
    return dict(cutoff=cut, strict=strict, tied=tied, used=k-strict,
                ambiguous=int(tied > k-strict), slack=min(k-strict, tied-k+strict))


def validate_slot(slot, route, k, vid, trace, gate, official=False):
    k = 256 if route == "full" else k
    idx, src, m = slot["idx"], slot["sources"], slot["meta"]
    check(set(slot) == {"idx", "meta", "sources", "feature_sha256"}
          and len(bytes.fromhex(slot["feature_sha256"])) == 32
          and len(idx) == k and all(type(i) is int and 0 <= i < 256 for i in idx)
          and idx == sorted(set(idx)) and m["name"] == route
          and m["hw"] == [16, 16] and m["k"] == k, "slot identity")
    if route == "pool":
        side = math.isqrt(k)
        check(m["grid"] == [side, side] and src == pool_groups(448, k)
              and idx == [s[0] for s in src], "pool anchors or support")
    else:
        check(route in (*POINT, "full") and src == [[i] for i in idx], "singleton support")
    if route == "selector":
        check(m.get("official_check", False) is official, "unexpected official replay")
        slot = dict(slot, meta={key: v for key, v in m.items() if key != "official_check"})
        stable(trace["cutoff"], (k, vid), cutoff(slot), "tie details")
        stable(trace["scores"], vid, m["scores"], "scores across budgets")
    if route == "r69-1s":
        check(m["shot"] == 1 and m["gate_sha256"] == gate["sha256"]
              and m["cut"] == gate["cut"] and math.isfinite(m["F"])
              and m["branch"] == ("ub" if m["F"] >= m["cut"] else "lf"), "R69 gate")
        stable(trace["gate"], vid, (m["branch"], m["F"]), "gate across budgets")
    return slot


def ingest(job, root, panels, files, tok, trace, gate):
    d, c, proof, adapter, routes = job
    k, label, names = c["k"], c["label"], c["panels"]
    official = label.startswith("VS0-")
    check(names in (["dev1"], list(DEVS)) and c["fields"] == list(FIELDS)
          and c.get("micro_eval", 4) == 4 and c["start"] == 0 and c["stride"] == 1
          and c["stop"] == (8 if official else None)
          and list(c["manifests"]) == [str(root/"manifests"/(p+".jsonl")) for p in names], "panel/B4")
    # run_predictions validates all arms, even those excluded from endpoint comparisons.
    run = run_predictions(d, panels, 1, set(), {}, {}, files)
    for key in ("model_revision", "dataset_revision", "precision", "attention", "side", "template_sha256"):
        stable(trace["host"], key, run["protocol"][key], "host")
    stable(trace["weights"], (k, adapter), (c.get("arch"), c.get("init_sha256"),
           run["protocol"]["weights"]), "matched adapter")
    rows = [r for name in names for r in panels[name]][:c["stop"]]
    pred = {name: {} for name in routes}
    correct = defaultdict(lambda: defaultdict(int))
    vocab = tok.get_vocab_size()
    with gzip.open(d/"layouts.jsonl.gz") as layouts, (d/"pred.jsonl").open("rb") as stream:
        for row in rows:
            vid = row["view_id"]
            for route in c["routes"]:
                t = rs.parse(next(layouts))
                check(t["route"] == route and t["view_id"] == vid, "layout order")
                if route in routes:
                    reference, query = t["slots"]
                    ref = validate_slot(reference, "pool", 16, vid, trace, gate)
                    stable(trace["support"], row["support_view_ids"][0], ref, "reference")
                    slot = validate_slot(query, route, k, vid, trace, gate, official)
                    stable(trace["query"], (k, route, vid), slot, "same-route query")
                for f, observed in zip(FIELDS, t["positions"], strict=True):
                    p = rs.parse(next(stream))
                    q = row["questions"][f]
                    qid = q["question_id"]
                    check(p["question_id"] == qid and p["layout_id"] == t["id"] and p["route"] == route
                          and p["adapter"] == c["adapter"] and type(p["first_id"]) is int
                          and 0 <= p["first_id"] < vocab
                          and tok.decode([p["first_id"]], skip_special_tokens=False) == p["pred"], "first or order")
                    correct[route][f] += int(p["pred"] == q["answer"])
                    if route not in routes:
                        continue
                    pos = trace["position"]
                    key = k, route, qid
                    if key not in pos:
                        pos[key] = fo.positions(fo.tokens(tok, q["prompt"], 1), t["slots"], 16)
                    check(pos[key] == (observed, p["length"]) and qid not in pred[route], "M-RoPE or length")
                    pred[route][qid] = p
        check(not stream.read() and not layouts.read(), "unexpected tail")
    result = read(d/"result.json")
    check(correct == result["correct"], "first answer count mismatch")
    return pred, dict(label=label, match_adapter=adapter, included=routes, k=k,
                      cache_hits=result["cache_hits"], cache_writes=result["cache_writes"], **proof, **run)


def replay_old(old, new, run, route):
    errors = [max(abs(a-b) for a, b in zip(p["logits"], new[q]["logits"], strict=True))
              for q, p in old.items()]
    changed = sum(p["first_id"] != new[q]["first_id"] for q, p in old.items())
    return dict(label=run["label"], adapter=run["match_adapter"], k=run["k"], route=route,
                taps=",".join(map(str, run["protocol"]["taps"])), questions=len(old),
                changed_first=changed, changed_scores=sum(e > 0 for e in errors), max_abs=max(errors))


def collect(root, jobs, prior, gate):
    files, runs, answers, reports, raw = [], [], {}, [], {}
    trace = defaultdict(dict)
    panels = load_panels(root/"manifests", DEVS, 1, files)
    rows = [r for name in DEVS for r in panels[name]]
    check(len(rows) == len({r["group_id"] for r in rows}) == 384
          and all(r["role"] == "design" for r in rows), "development coverage")
    check(digest(fo.TOKENIZER) == rs.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    for job in jobs:
        preds, run = ingest(job, root, panels, files, tok, trace, gate)
        runs.append(run)
        for route, p in preds.items():
            key = run["k"], run["match_adapter"], route
            check(key not in raw, "duplicate evaluation")
            raw[key] = {qid: dict(first_id=v["first_id"], logits=v["logits"]) for qid, v in p.items()}
            answers[key] = {r["group_id"]: sa.outcome(r, p) for r in rows}
    check(len(trace["query"]) == len(rows)*sum(map(len, ROUTES.values())), "crossed selection")
    for job in prior:
        preds, run = ingest(job, root, panels, files, tok, trace, gate)
        runs.append(run)
        for route, old in preds.items():
            new = raw[run["k"], run["match_adapter"], route]
            reports.append(replay_old(old, new, run, route))
    return panels, trace, answers, reports, dict(files=files, runs=runs, tokenizer=rs.TOKENIZER)


def cached(root, vid, sha, taps):
    key = LOW.key(vid, sha, taps)
    ident = LOW.ident(vid, sha, taps)
    path = root/"cache/vision-448"/(ident+".pt")
    obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    data = obj["data"]
    check(obj["key"] == key and obj["id"] == ident and data["hw"] == (16, 16), "cache identity")
    for name, shape in [("z", (256, 3584))] + [(f"h{i}", (256, 4, 1280)) for i in taps]:
        v = data[name]
        check(v.dtype == torch.bfloat16 and v.shape == shape and bool(v.isfinite().all()), "cache data")
    return data, ident, digest(path)


def slot_hash(z, slot):
    if slot["meta"]["name"] == "pool":
        out = z[torch.tensor(slot["sources"])].float().mean(1).bfloat16()
    else:
        out = z[slot["idx"]]
    return rs.signature(out)


def replay(root, rows, trace):
    receipt, seen = [], set()
    for row in rows:
        for role, vid, sha in (("query", row["view_id"], row["image_sha256"]),
                               ("support", row["support_view_ids"][0], row["support_sha256s"][0])):
            if (role, vid) in seen:
                continue
            seen.add((role, vid))
            data, ident, h = cached(root, vid, sha, TAPS)
            older, alt_id, alt_h = cached(root, vid, sha, [16])
            check(all(torch.equal(data[key], older[key]) for key in ("z", "h16")), "tap cache drift")
            if role == "support":
                slots = [trace["support"][vid]]
            else:
                slots = [trace["query"][k, name, vid] for k in ROUTES for name in ROUTES[k]]
            for slot in slots:
                check(slot_hash(data["z"], slot) == slot["feature_sha256"],
                      f"source bytes {vid} {slot['meta']['name']}")
            receipt.append(dict(role=role, view_id=vid, slots=len(slots), image_sha256=sha,
                                taps_id=ident, taps_sha256=h, single_id=alt_id, single_sha256=alt_h))
    return receipt


def tie_envelope(pixels, slot):
    # Bounds only. Never generate a replacement selection or a new prediction.
    scores, cut = np.asarray(slot["meta"]["scores"]), slot["meta"]["cutoff"]
    keep = scores > cut
    count = len(slot["idx"]) - int(keep.sum())
    ties = np.sort(pixels[scores == cut])
    fixed = int(pixels[keep].sum())
    low, high = (fixed + int(x.sum()) for x in (ties[:count], ties[-count:]))
    actual, total = int(pixels[slot["idx"]].sum()), int(pixels.sum())
    check(0 <= low <= actual <= high <= total and total > 0, "tie bounds")
    return dict(min_hit=int(low > 0), max_hit=int(high > 0), hit_sensitive=int(low == 0 < high),
                min_mass=low/total, max_mass=high/total, mass_sensitive=int(low < high))


def area(pixels, slot):
    groups = np.asarray(slot["sources"])
    totals = pixels[groups].sum(1)
    width = groups.shape[1]
    foreground = int(np.count_nonzero(pixels))
    k = len(groups)
    check(pixels.shape == (256,) and foreground and len(set(groups.ravel())) == groups.size,
          "non-overlapping support")
    return dict(foreground_cells=foreground, support_cells=groups.size, cells_per_token=width,
                support_hit=int(totals.sum() > 0), support_mass=float(totals.sum()/pixels.sum()),
                hit_groups=int((totals > 0).sum()), max_occupancy=float(totals.max()/(width*4096)),
                mean_weighted_mass=float(totals.sum()/pixels.sum()/width),
                uniform_point_hit=1-math.comb(256-foreground, k)/math.comb(256, k),
                uniform_point_mass=k/256)


def complement(pixels, before, after):
    a, b = set(before["idx"]), set(after["idx"])
    added, dropped, both = (int(pixels[sorted(x)].sum()) for x in (b-a, a-b, a & b))
    return dict(replaced=len(b-a), common=len(a & b), added_pixels=added,
                dropped_pixels=dropped, shared_pixels=both, union_mass=(added+dropped+both)/pixels.sum())


def layout_tables(panels, trace, mask_fn):
    tab = defaultdict(list)
    points, states = defaultdict(dict), defaultdict(dict)
    for panel, part in panels.items():
        for row in part:
            g, vid = row["group_id"], row["view_id"]
            info = dict(panel=panel, group=g, product=row["category"], visibility=row["visibility"])
            pixels = mask_fn(row) if row["visibility"] == "visible" else None
            small, big = (trace["query"][k, "selector", vid] for k in ROUTES)
            missing = len(set(small["idx"]) - set(big["idx"]))
            check(not missing or small["meta"]["cutoff"] == big["meta"]["cutoff"], "nested top-k")
            for k, routes in ROUTES.items():
                sel = trace["query"][k, "selector", vid]
                tab["ties"].append(dict(**info, k=k, missing16_in64=missing, **trace["cutoff"][k, vid]))
                for base in POINT[1:]:
                    a = trace["query"][k, base, vid]
                    overlap = len(set(a["idx"]) & set(sel["idx"]))
                    tab["overlap"].append(dict(**info, k=k, base=base, common=overlap,
                                               fraction=overlap/k, jaccard=overlap/(2*k-overlap)))
                    states[k, base][g] = "negative"
                if pixels is None:
                    continue
                mask_info = dict(**info, k=k, tiny="tiny" in slices(row), mask_pixels=int(pixels.sum()))
                for route in routes:
                    slot = trace["query"][k, route, vid]
                    kind = "point" if route in POINT else ("mean" if route == "pool" else "dense")
                    q = len(slot["idx"])
                    summary = dict(**mask_info, route=route, kind=kind, actual_k=q, total_k=q+16)
                    tab["support"].append(dict(**summary, **area(pixels, slot)))
                    if route in POINT:
                        foot = sa.footprint(pixels, slot["idx"])
                        points[k, route][g] = foot
                        tab["points"].append(dict(**summary, **foot))
                tab["bounds"].append(dict(**mask_info, **points[k, "selector"][g],
                                           **tie_envelope(pixels, sel)))
                for base in POINT[1:]:
                    prev, curr = points[k, base][g], points[k, "selector"][g]
                    status = sa.state(prev, curr)
                    states[k, base][g] = status
                    tab["changes"].append(dict(**mask_info, base=base, state=status,
                        **complement(pixels, trace["query"][k, base, vid], sel)))
    return tab, points, states


def coverage(tab, rows, panel, subset):
    ids = {r["group_id"] for r in rows}
    # Each table has exactly one entry per eligible group and comparison arm.
    for table in ("support", "points", "bounds", "changes", "ties", "overlap"):
        if table not in ("ties", "overlap") and subset not in ("visible", "tiny", "larger"):
            continue
        grouped = defaultdict(list)
        for v in tab[table]:
            if v["group"] in ids:
                grouped[v["k"], v.get("route", v.get("base", "selector"))].append(v)
        for (k, arm), items in grouped.items():
            check({v["group"] for v in items} == ids and len(items) == len(ids), "coverage denominator")
            skip = {"k", "actual_k", "total_k", "mask_pixels", "tiny"}
            metrics = {m: [v[m] for v in items] for m in items[0] if m not in skip
                       and not (m.startswith("uniform_point") and arm not in POINT)
                       and isinstance(items[0][m], (int, float, np.number))}
            if table == "changes":
                for status in ("new", "lost", "both_more", "both_less", "both_equal", "neither"):
                    metrics[status] = [int(v["state"] == status) for v in items]
            if table in ("support", "points"):
                metrics["mask_pixels"] = [v["mask_pixels"] for v in items]
            for metric, vals in metrics.items():
                tab["coverage"].append(dict(panel=panel, subset=subset, table=table, k=k,
                      actual_k=256 if arm == "full" else k, arm=arm, metric=metric, n=len(vals),
                      total=sum(vals), mean=np.mean(vals), minimum=min(vals), median=np.median(vals),
                      maximum=max(vals)))


def summarize(panels, trace, answers, draws, seed, mask_fn=sa.mask):
    tab, points, states = layout_tables(panels, trace, mask_fn)
    rows = [r for name in DEVS for r in panels[name]]
    row_info = {r["group_id"]: dict(panel=p, product=r["category"], visibility=r["visibility"])
                for p in DEVS for r in panels[p]}
    for (k, ad, route), preds in answers.items():
        for g, flags in preds.items():
            tab["outcomes"].append(dict(k=k, adapter=ad, route=route, group=g, **row_info[g],
                **{m: flags.get(m) for m in ("alarm", "invalid", "loc", "type", "singles", "forced_loc",
                                             "forced_type", "forced_both", "loc_response")}))
    for panel, part in [*panels.items(), ("pooled", rows)]:
        for subset in ("all", "visible", "tiny", "larger", "normal", "invisible"):
            keep = [r for r in part if subset in slices(r) or
                    (subset == "larger" and r["visibility"] == "visible" and "tiny" not in slices(r))]
            if not keep:
                continue
            coverage(tab, keep, panel, subset)
            if subset in ("all", "larger"):
                continue
            for k in ROUTES:
                for base in POINT[1:]:
                    info = dict(panel=panel, k=k, route="selector", base=base, subset=subset)
                    status = states[k, base]
                    if subset in ("visible", "tiny"):
                        prior, current = points[k, base], points[k, "selector"]
                        sa.effect(tab, dict(**info, adapter="layout"), keep, prior, current, status,
                                  list(next(iter(prior.values()))), draws, seed)
                    for key, ad, name in answers:
                        if key == k and name == "selector":
                            a, b = answers[k, ad, base], answers[k, ad, name]
                            sa.effect(tab, dict(**info, adapter=ad), keep, a, b, status,
                                      list(a[keep[0]["group_id"]]), draws, seed)
    return tab


def save(out, tab, summary):
    out.mkdir(exist_ok=True)
    check(not any(out.iterdir()), "output directory must be empty")
    outputs = {}
    for name, rows in tab.items():
        path = out/(name+".csv")
        with path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        outputs[path.name] = digest(path)
    with (out/"summary.json").open("x") as f:
        json.dump(dict(summary, outputs=outputs), f, indent=2, allow_nan=False)
    print(outputs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, nargs="+", required=True)
    cli.add_argument("--vs2", type=Path, nargs="+", default=[])
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--bootstrap", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=20261228)
    a = cli.parse_args()
    root, exp = Path(os.environ["LT_ROOT"]), Path(os.environ["LT_EXP"])
    check(a.out.parent.resolve() == (root/"scores").resolve() and a.out.name.startswith("selector-audit-")
          and not a.out.is_symlink() and a.bootstrap > 0 and a.seed >= 0
          and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU output scope")
    jobs, training_jobs, head, gate = frozen(root, exp, a.runs, a.vs2)
    prior = list(old_jobs(root, exp, bool(a.vs2)))
    panels, trace, answers, reports, meta = collect(root, jobs, prior, gate)
    rows = [r for name in DEVS for r in panels[name]]
    cache = replay(root, rows, trace)
    # Only the complete, registered, validated grid reaches the mask reader.
    tab = summarize(panels, trace, answers, a.bootstrap, a.seed)
    tab.update(cache=cache, endpoints=reports)
    source = {n: digest(Path(__file__).with_name(n+".py")) for n in ("selector_audit", "selection_audit",
              "control_score", "reference_score", "field_order", "score", "score_io", "score_compare",
              "data", "host", "resolution", "vision_selector")}
    summary = dict(**meta, source=source, selector=head, gate=GATE, vs0=VS0, training=training_jobs,
                   command=[sys.executable, "-B", "-m", "lt.selector_audit", *sys.argv[1:]],
                   bootstrap=a.bootstrap, seed=a.seed, groups=len(rows), unique_queries=len(trace["query"]),
                   supports=len(trace["support"]), positions=len(trace["position"]), panel=dict(groups=len(rows)),
                   arms=[dict(k=k, kq=256 if route == "full" else k, kr=[16], adapter=ad, route=route,
                              greedy_conflicts=0) for k, ad, route in answers],
                   endpoint_questions=sum(v["questions"] for v in reports),
                   changed_first=sum(v["changed_first"] for v in reports),
                   changed_scores=sum(v["changed_scores"] for v in reports),
                   masks=sum(r["visibility"] == "visible" for r in rows), tiny=sum("tiny" in slices(r) for r in rows))
    save(a.out, tab, summary)


if __name__ == "__main__":
    main()
