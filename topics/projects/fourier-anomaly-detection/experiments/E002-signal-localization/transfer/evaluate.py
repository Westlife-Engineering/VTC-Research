"""Post-seal CPU join for a single transfer round, category and resolution.

The caller checks the planned set of accepted tasks. Each supplied folder must
contain a complete category for disjoint methods. The frozen roster is keyed
by anonymous ID and includes the trusted per-UID blind frame under 'frame'.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np

from aggregation.grids import decode
from redistribution.pixel import _component_rates
from signalops.pixels import sealed_predictions
from signalops.provenance import ARMS, checked, digest, read, sha
from signalops.score import components, visible_metrics
from signalops.validate import threshold
from signalops.windows import AREAS
from . import pixels, shape
from .pixels import require


def _number(v):
    return type(v) in (int, float) and math.isfinite(v) and v >= 0


def _classes(roster):
    identities = {(v["db"], v["category"], v["fold"]) for v in roster.values()}
    require(len(identities) == 1, "expected a single category and fold")
    roles = {}
    for uid, row in roster.items():
        role, g = row["role"], row["group"]
        require(uid == row["uid"] and (role, row["split"]) in (("cal","train"), ("query","test")),
                "inconsistent UID or role")
        require((role != "cal" or (g not in roles and not row["positive"]))
                and roles.setdefault(g, role) == role, "calibration group reused or abnormal")
    cal, queries = (sorted(uid for uid, row in roster.items() if row["role"] == role)
                    for role in ("cal", "query"))
    require(0 < len(cal) <= 32 and queries, "empty category or invalid calibration size")
    return identities.pop(), cal, queries


def _packet(folder, roster, fold, cal, queries):
    task = folder.parent.name
    accepted = folder.parent/"accepted.json"
    receipt = read(accepted)
    require(receipt == read(folder/"done.json") and receipt["task"] == task
            and receipt["kind"] == "quality" and receipt["attempt"] == folder.name, "wrong active task")
    for name in ("request.json", "seal.json", "pixel.json"):
        checked(folder/name, receipt["files"][name])
    seal = read(folder/"seal.json")
    require(set(seal["files"]) == {"pred.jsonl", "grid.z"}, "incomplete blind seal")
    req, records = sealed_predictions(folder)
    methods, arm = req["methods"], req["arm"]
    require(receipt["request"] == digest(req) and digest(["quality", req]) == task
            and req["round"] in ("A0","A1","A2","B","C")
            and req["round"][0] == fold and arm in tuple(ARMS), "invalid task, fold or arm")
    require(re.fullmatch("[0-9a-f]{64}", req["protocol"]), "invalid protocol fingerprint")
    require(1 <= len(methods) <= 6 and len(set(methods)) == len(methods)
            and all(m and Path(m).name == m for m in methods), "invalid method packet")
    require((seal["methods"], seal["support"], seal["queries"]) == (methods, len(cal), len(queries)),
            "blind seal count or method mismatch")
    for role, expected in (("support",cal), ("queries",queries)):
        require([key["uid"] for key in req[role]] == expected, "incomplete or unordered role")
        for key in req[role]:
            row = roster[key["uid"]]
            pixels._validate_rgb(key, row, row["frame"], arm)
            if arm == "N":
                require(key["effective"] == key["rgb"] and key["size"] == [row["width"],row["height"]],
                        "native geometry mismatch")
    require(req["size"] == [max(k["size"][j] for k in req["support"]+req["queries"]) for j in (0,1)],
            "inconsistent packet bounds")
    support, predictions = records[:len(cal)], records[len(cal):]
    require(all(p["failed"] is False for p in records), "failed prediction")
    for pred in support:
        scores = pred["scores"]
        require(set(scores) == set(methods) and all(map(_number, scores.values())), "invalid calibration")
    cuts = {m: threshold([p["scores"][m] for p in support]) for m in methods}

    # Packed records are emitted in request method order even though JSON keys
    # are sorted on disk. decode replays all three exact greedy selections.
    with (folder/"grid.z").open("rb") as stream:
        for uid, pred in zip(queries, predictions, strict=True):
            row = roster[uid]
            require(set(pred["methods"]) == set(methods), "wrong response methods")
            for method in methods:
                entry = pred["methods"][method]
                start, size = entry["integrals"]
                require(type(start) is int and type(size) is int and start == stream.tell() and size > 0,
                        "noncontiguous integral record")
                require(_number(entry["score"]) and type(entry["empty"]) is bool
                        and re.fullmatch("[0-9a-f]{64}", entry["map_sha256"]), "invalid response")
                for coords in entry["windows"]:
                    require(len(coords) == 11 and all(type(k) is int for k in coords[:7]+coords[9:]),
                            "invalid window record")
                decode(uid, row["width"], row["height"], entry, stream)
                require(stream.tell() == start+size, "truncated integral record")
        require(not stream.read(1), "trailing integral record")

    pixel = read(folder/"pixel.json")
    require(pixel["seal"] == sha(folder/"seal.json") and set(pixel["ap"]) == set(methods)
            and all(_number(x) and x <= 1 for x in pixel["ap"].values()), "invalid AP or seal")
    tiny = [u for u in queries if roster[u]["tiny"]]
    ranking = {m: {} for m in methods}
    with checked(folder/"ranking.jsonl", pixel["ranking"]).open("rb") as stream:
        for method in methods:
            for uid in tiny:
                result = json.loads(stream.readline())
                require((result["uid"],result["method"]) == (uid,method), "wrong ranking order")
                ranking[method][uid] = result["regions"]
        require(not stream.read(1), "unexpected ranking rows")
    return req, pixel, predictions, ranking, cuts


def _ranks(records, descriptions, background):
    """Verify all component ratios from integer counts against a shared background."""
    common = None
    for record, desc in zip(records, descriptions, strict=True):
        values = [record[k] for k in ("pixels","background","bg_above","bg_equal","wins","ties","above","equal")]
        require(all(type(v) is int for v in values), "noninteger ranking evidence")
        n, b, g, d, *counts = values
        cutoff = record["bg_threshold"]
        require(n == desc["pixels"] and b == background and 0 <= g < g+d <= b and _number(cutoff),
                "wrong foreground or background")
        if common is None:
            common = cutoff, g, d
        require(common == (cutoff, g, d), "inconsistent image cutoff")
        expected = _component_rates(n, b, cutoff, g, d, counts)
        require(record == expected, "rank rates differ from counts")


def _image(uid, row, arm, methods, predictions, ranking, cuts, images, regions):
    mask = pixels._mask(row)
    gt = components(mask) if row["positive"] else []
    require(sum(info["pixels"] for info, _ in gt) == row["pixels"], "foreground accounting")
    desc = shape.describe(mask) if row["tiny"] else []
    if desc:
        for d, (info, _) in zip(desc, gt, strict=True):
            require(all(d[k] == info[k] for k in ("component","pixels","edge","thickness")),
                    "inconsistent native component order")
    locations = np.asarray([w[2:7] for m in methods for w in predictions[m]["windows"]], dtype=np.int64)
    values, covered, _ = visible_metrics(gt, locations)
    for i, m in enumerate(methods):
        pred, cut = predictions[m], cuts[m]
        score = pred["score"]
        identity = dict(uid=uid, method=m, arm=arm)
        fields = dict.fromkeys(("coverage","miss","region_miss","cov5","cov20","first","auc_bg","top01"))
        primary = i*len(AREAS)
        if gt:
            for key in ("coverage","miss","region_miss","first"):
                fields[key] = float(values[key][primary])
            for area in (5, 20):
                fields["cov"+str(area)] = float(values["coverage"][primary+AREAS.index((area,10))])
        if desc:
            ranks = ranking[m][uid]
            _ranks(ranks, desc, mask.size-row["pixels"])
            fields["auc_bg"] = math.fsum(r["auc"] for r in ranks)/len(desc)
            fields["top01"] = math.fsum(r["top01"] for r in ranks)/len(desc)
            for d, hit, rank in zip(desc, covered[primary], ranks, strict=True):
                require(0 <= hit <= d["pixels"], "invalid component hit count")
                regions.append(dict(**identity, **d, covered=int(2*hit >= d["pixels"]),
                                    miss=int(hit == 0), auc_bg=rank["auc"], top01=rank["top01"]))
        images.append(dict(**identity, score=score, threshold=cut, empty=int(pred["empty"]),
                           opened=None if cut is None else int(score > cut), **fields))
    return len(desc)


def packets(folders, roster):
    """Return query images, tiny domains and whole-category AP rows as lists.

    Coverage requires at least half a component. Miss means zero foreground
    contact at the relevant level. First uses the first window only. Ranking
    and native coverage average components equally. Unavailable fields are None,
    including the gate when there are fewer than 19 normal calibration groups.
    AP is checked against the sealed pixel receipt, never averaged over shards.
    """
    require(__debug__, "sealed readers require assertions")
    (db, category, fold), cal, queries = _classes(roster)
    methods, receipts, cuts, ranking = [], [], {}, {}
    responses = {u:{} for u in queries}
    run = None
    for folder in folders:
        req, pixel, preds, ranks, thresholds = _packet(folder, roster, fold, cal, queries)
        identity = req["arm"], req["round"], req["protocol"]
        if run is None:
            run = identity
        require(run == identity and not cuts.keys() & thresholds.keys(), "mixed or repeated task")
        methods.extend(req["methods"])
        cuts.update(thresholds)
        ranking.update(ranks)
        receipts.append(pixel)
        for uid, entry in zip(queries, preds, strict=True):
            responses[uid].update(entry["methods"])
    require(run is not None, "no accepted packets")
    arm = run[0]
    images, regions, classes = [], [], []
    for uid in cal:
        pixels._mask(roster[uid])
    gt = sha256()
    total = positive = tiny = domains = 0
    for uid in queries:
        row = roster[uid]
        total += row["width"]*row["height"]
        positive += row["pixels"]
        tiny += int(row["tiny"])
        gt.update(f"{uid}/{row['mask_sha']}/{row['pixels']}\n".encode())
        domains += _image(uid, row, arm, methods, responses[uid], ranking, cuts, images, regions)
    require(0 < positive < total < 2**31 and len(regions) == domains*len(methods),
            "invalid AP or region denominator")
    expected = dict(n=len(queries), pixels=total, positive=positive, tiny=tiny, regions=domains)
    for pixel in receipts:
        require(pixel["gt"] == gt.hexdigest() and all(type(pixel[k]) is int and pixel[k] == n
                for k, n in expected.items()), "invalid full-category pixel receipt")
        for m, ap in pixel["ap"].items():
            classes.append(dict(db=db, category=category, arm=arm, method=m, ap=ap, n=len(queries),
                                pixels=total, positive=positive, threshold=cuts[m]))
    return images, regions, classes
