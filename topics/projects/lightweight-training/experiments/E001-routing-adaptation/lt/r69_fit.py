"""Calibrate the unscaled R69 branch score on the locked route training normals."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import load_rows
from .host import BF, WIDTH, freeze_key, tensor_hash
from .locks import ROOT, digest
from .routes_r69 import TAPS, fit_gate, gate_score

TRAIN = ROOT / "manifests/route.jsonl"
TRAIN_SHA = "0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a"
LAYERS = ("z", *(f"h{t}" for t in TAPS))


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _normals(rows, c):
    _check(c.get("panels", ["route"]) == ["route"] and
           c.get("manifests", {str(TRAIN): TRAIN_SHA}) == {str(TRAIN): TRAIN_SHA}
           and digest(TRAIN) == TRAIN_SHA, "R69 requires the frozen route training manifest")
    panel = load_rows(TRAIN)
    normal = [(i, row) for i, row in enumerate(panel) if row["visibility"] == "normal"]
    _check(rows == panel or rows == [row for _, row in normal],
           "expected the complete route panel or all normals in original order")
    counts = Counter(r["category"] for _, r in normal)
    _check(len(panel) == 768 and len(counts) == 24 and set(counts.values()) == {8},
           "incomplete training population")
    for key, support in (("group_id", "support_group_ids"), ("image_sha256", "support_sha256s"),
                         ("view_id", "support_view_ids")):
        q = {r[key] for r in panel}
        _check(len(q) == len(panel) and q.isdisjoint(v for _, r in normal for v in r[support]),
               f"query/support overlap or duplicates in {key}")
    for _, r in normal:
        _check(r["role"] == r["support_role"] == "train" and r["scope"] == "per-camera"
               and r["object_id"] == r["group_id"] and len(set(r["support_group_ids"])) == 2,
               "invalid normal pair")
        for group, view in zip([r["group_id"], *r["support_group_ids"]],
                               [r["view_id"], *r["support_view_ids"]], strict=True):
            _check(group.startswith(r["category"] + "/OK/") and view.startswith(group + "/")
                   and f"_OK_{r['camera']}_" in view, "product/camera mismatch")
    return normal


def _identity(side, group, view, sha):
    key = freeze_key(side, view, sha, TAPS)
    ident = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return dict(group_id=group, view_id=view, image_sha256=sha, cache_id=ident)


def _example(host, item, identity):
    """Read back the exact stored features. Do not re-encode a support for verification."""
    key = freeze_key(host.side, identity["view_id"], identity["image_sha256"], TAPS)
    ident = identity["cache_id"]
    entry = torch.load(host.cache_dir / (ident + ".pt"), map_location="cpu", weights_only=True)
    _check(entry["id"] == ident and entry["key"] == key and entry["data"]["hw"] == item["hw"],
           "cache identity mismatch")
    layers = {}
    for layer in LAYERS:
        x = item[layer]
        stored = entry["data"][layer]
        _check(stored.dtype == x.dtype and torch.equal(stored, x.cpu()), f"cache order/value mismatch: {layer}")
        layers[layer] = dict(shape=list(x.shape), dtype=str(x.dtype), device=str(x.device),
                             sha256=tensor_hash(stored))
    return dict(key=key, cache_id=ident, layers=layers)


def _write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


@torch.no_grad()
def fit(host, rows, c, out, start):
    """Worker 'prepare' task. Publish gate.json only after scoring every normal query."""
    slots = list(c["slots"])
    shot = len(slots)
    _check(slots in ([0], [0, 1]), "R69 requires ordered training slots [0] or [0,1]")
    _check(tuple(c["taps"]) == tuple(host.taps) == TAPS and c["side"] == host.side,
           "R69 needs matching side and taps [8,16,24]")
    hw = (host.side // 28,) * 2
    _check(host.n == hw[0] * hw[1] and sorted(host.inverse.tolist()) == list(range(host.n)),
           "invalid inverse window permutation")
    normal = _normals(rows, c)
    by_product = defaultdict(list)
    support_views = set()
    out = Path(out)
    _check(not (out / "gate.json").exists(), "gate already exists")
    path = out / "scores.jsonl"
    with path.open("x") as log:
        for i, (index, row) in enumerate(normal):
            if time.monotonic() - start >= c["soft_limit"]:
                return dict(processed=i, complete=False, normals=len(normal))
            query = _identity(host.side, row["group_id"], row["view_id"], row["image_sha256"])
            refs = [_identity(host.side, row["support_group_ids"][j], row["support_view_ids"][j],
                              row["support_sha256s"][j]) for j in slots]
            support_views.update(ref["view_id"] for ref in refs)
            routes = host.images(row, slots, must_hit=c.get("require_cache", False))
            _check(routes.hw == hw and len(routes.refs) == shot, "R69 grid or support count mismatch")
            items = [routes.q, *routes.refs]
            for item in items:
                for layer in LAYERS:
                    shape = (host.n, WIDTH) if layer == "z" else (host.n, 4, 1280)
                    x = item.get(layer)
                    _check(x is not None and x.shape == shape and x.dtype == BF and x.device == host.device,
                           f"R69 missing or misaligned {layer} for {query['view_id']}")
            score = gate_score(routes)
            by_product[row["category"]].append(score)
            maps = routes._r69.maps
            total = maps.sum(0, dtype=np.float64)
            top = np.argsort(-total, kind="stable")[:2]
            _check(float(total[top].sum()) == score, "inconsistent top-two sum")
            record = dict(ordinal=i, route_index=index, product=row["category"], camera=row["camera"],
                          query=query, supports=refs, F=score, top2=top.tolist(), values=total[top].tolist())
            if i == 0:
                features = [_example(host, item, identity)
                            for item, identity in zip(items, [query, *refs], strict=True)]
                _write(out / "example.json", dict(record=record, inputs=features, inverse=host.inverse.tolist(),
                                                  maps=dict(zip(LAYERS, maps.tolist(), strict=True))))
            log.write(json.dumps(record, allow_nan=False) + "\n")
            if i == 0 or (i+1) % 32 == 0:
                log.flush()
                print(json.dumps(dict(normals=i+1, shot=shot, F=score, elapsed=time.monotonic()-start)),
                      flush=True)
    gate = fit_gate(by_product, shot, hw)
    summary = dict(processed=len(normal), complete=True, normals=len(normal), unique_supports=len(support_views),
                   shot=shot, slots=slots, side=host.side, taps=list(TAPS), device=str(host.device),
                   manifest_sha256=TRAIN_SHA, scores_file_sha256=digest(path),
                   example_sha256=digest(out / "example.json"), gate_content_sha256=gate["sha256"],
                   median=gate["median"], mad=gate["mad"], cut=gate["cut"], usable=gate["cut"] is not None)
    _write(out / "gate.json", gate)
    summary["gate_sha256"] = digest(out / "gate.json")
    _write(out / "fit.json", summary)
    return summary
