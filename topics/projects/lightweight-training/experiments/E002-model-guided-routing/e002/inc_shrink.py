"""B4. Contract weak H16 evidence towards a local normal merger row.

--prepare reads verified discovery caches on CPU. The only cross-query input
to the candidate is a frozen normal rank distribution from 17 other P
products. Per-query donor probabilities are for the diagnostic donor arm only.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from . import inc_routes as base
from .cohort import read_lines, view_key
from .config import digest, hkey
from .features import TAPS
from .runlog import write_json
from .signals import near_mask, topk_stable

K = 24
PREFIX = "k24.avg64."
MODES = ("native", "shrink", "permute", "wrong", "fixed", "donor")
ARMS = tuple(PREFIX + m for m in MODES)


def ranked(x):
    dev = x["dev"][TAPS.index(16)].float().reshape(576)
    order = topk_stable(dev, K)
    return order, dev[order].tolist()


def percentiles(values, normals, product):
    """Mid-CDF at each rank, excluding the entire receiving product."""
    pool = [v for c, v in normals if c != product]
    if not pool or any(len(v) != len(values) for v in pool):
        raise ValueError("empty or malformed calibration fold")
    return [sum((v < d) + .5 * (v == d) for v in column) / len(pool)
            for d, column in zip(values, zip(*pool))]


def donors(pairs):
    """Hash-cycle distinct pairs within product, batch and camera, blind to side."""
    groups = defaultdict(list)
    for pair in pairs:
        ids = [pair[side]["view_id"] for side in ("normal", "visible")]
        ids.sort(key=lambda v: hkey(42, "b4-side", v))
        groups[pair["product"], pair.get("batch"), pair["camera"]].append(ids)
    result = {}
    for g in groups.values():
        if len(g) < 2:
            raise ValueError("no distinct donor pair")
        g.sort(key=lambda ids: hkey(42, "b4-pair", ids))
        for own, other in zip(g, g[1:] + g[:1]):
            result.update(zip(own, other))
    if set(result) != set(result.values()) or len(result) != 2 * len(pairs):
        raise ValueError("donor collision")
    return result


def records(src, support, hashes, cache=None, normal_only=False):
    data = src / "data"
    manifest = digest(data/"MANIFEST.sha256")
    files = dict(line.split("  ", 1)[::-1] for line in (data/"MANIFEST.sha256").read_text().splitlines() if line)
    for file in ("pairs.jsonl", "items.jsonl"):
        assert digest(data/file) == files[file]
    pairs = read_lines(data/"pairs.jsonl")
    items = {r["view_id"]: r for r in read_lines(data/"items.jsonl")}
    rows = {}
    for pair in pairs:
        for side in (("normal",) if normal_only else ("normal", "visible")):
            view = pair[side]["view_id"]
            item = items[view]
            assert item["role"] == side and item["camera"] == pair["camera"] and view not in rows
            rel = Path("features" if support == "R1" else "features-r2")/"qwen"/(view_key(view)+".pt")
            path = src/rel
            if cache and not path.exists():
                path = cache/rel
            sha = digest(path)
            assert sha == hashes.get(str(path), hashes.get(str(rel)))
            x = torch.load(path, weights_only=True, map_location="cpu")
            assert x["view_id"] == view and x["support_view_id"] == pair["support"][support]
            assert x["support"] == support and tuple(x["taps"]) == tuple(TAPS)
            if "manifest" in x:
                assert x["manifest"] == manifest and x["image"] == item["image_sha256"]
            cells, values = ranked(x)
            rows[view] = dict(product=pair["product"], sha=sha, cells=cells, values=values)
    return rows, pairs, manifest


def prepare(parent, index, source, support="R1", cache=None, audit=None):
    """Build a deterministic sidecar. Never fit percentiles to X or R2."""
    paths = dict(parent=str(parent), index=str(index), source=str(source), support=support,
                 cache=str(cache) if cache else None, audit=str(audit) if audit else None)
    prior = json.loads(index.read_bytes())
    cal, _, p_manifest = records(parent, "R1", prior, normal_only=True)
    normals = [(r["product"], r["values"]) for r in cal.values()]
    counts = Counter(c for c, _ in normals)
    assert len(counts) == 18 and set(counts.values()) == {10}
    if source == parent:
        assert support == "R1" and not cache and not audit
        hashes = prior
    else:
        assert audit and cache
        proof = json.loads(audit.read_bytes())
        assert proof["support"] == support and proof["source"] == str(source)
        assert proof["manifest"] == digest(source/"data/MANIFEST.sha256")
        hashes = proof["hashes"]
    rows, pairs, manifest = records(source, support, hashes, cache)
    mapping = donors(pairs)
    assert len(pairs) == (180 if source == parent else 360)
    for view, row in rows.items():
        assert row["product"] in counts
        row.update(p=percentiles(row["values"], normals, row["product"]), donor=mapping[view])
    return dict(paths=paths, manifest=manifest, parent_sha=p_manifest, index_sha=digest(index),
                audit_sha=digest(audit) if audit else None, module=digest(__file__),
                calibration=cal, rows=rows)


def redistribute(angle, cap):
    """Maximize sum of absolute changes under per-receiver angular caps.

    Place the largest remaining dose on the smallest eligible original dose.
    An exchange with any other eligible receiver keeps the smaller assigned
    dose feasible and cannot decrease the sum of absolute differences.
    """
    if len(angle) != len(cap) or not all(0 <= a <= b for a, b in zip(angle, cap)):
        raise ValueError("infeasible angle permutation")
    perm = [None] * len(angle)
    for j in sorted(range(len(angle)), key=lambda i: (-angle[i], i)):
        i = min((i for i, v in enumerate(perm) if v is None and cap[i] >= angle[j]),
                key=lambda i: (angle[i], i == j, i))
        perm[i] = j
    return perm


def wrong_sources(matches, seed):
    """Preserve the source multiset and minimize repeated source IDs."""
    order = sorted(range(len(matches)), key=lambda j: (matches[j], hkey(42, "b4-wrong", [seed, str(j)])))
    shift = max(Counter(matches).values())
    out = [None] * len(matches)
    for i, j in zip(order, order[shift:] + order[:shift]):
        out[i] = matches[j]
    return out


def rotate(raw, target, angle):
    """FP32 unit-sphere rotation, with diagnostics measured after the BF16 cast."""
    x = raw.float()
    u = F.normalize(x)
    v = F.normalize(target.float())
    tangent = v - (v*u).sum(-1, keepdim=True)*u
    a = x.new_tensor(angle)[:, None]
    bad = tangent.norm(dim=1, keepdim=True) < 1e-6
    if bool((bad & (a > 0)).any()):
        raise ValueError("nonzero dose has no tangent direction")
    y = (u*a.cos() + F.normalize(tangent)*a.sin()) * x.norm(dim=-1, keepdim=True)
    out = torch.where(a == 0, x, y).to(raw.dtype)
    w = F.normalize(out.float())
    measured = 2*torch.atan2((w-u).norm(dim=-1), (w+u).norm(dim=-1))
    norm_error = (out.float().norm(dim=-1)/x.norm(dim=-1)-1).abs()
    if not bool(torch.isfinite(out).all()) or not bool((norm_error < .01).all()):
        raise ValueError("failed rotation norm check")
    if not bool(((measured - a.flatten()).abs() < .01).all()):
        raise ValueError("failed rotation angle check")
    return out, dict(actual=measured.tolist(), norm_error=norm_error.tolist(),
                     changed=(out != raw).any(dim=1).tolist())


def route(arm, x, z, seed):
    if arm == "q16.pool":  # inc_native --witness
        return base.route(arm, x, z, seed)
    if arm not in ARMS:
        raise ValueError(arm)
    mode = arm[len(PREFIX):]
    r, ri, raw, vi, sel = base.route("k24.avg64", x, z, seed)
    entry, donor_p, bank_sha = x["b4"]
    order, values = ranked(x)
    assert order == entry["cells"] and values == entry["values"] and sorted(order) == vi.tolist()
    rank = [order.index(i) for i in vi.tolist()]
    p = [entry["p"][j] for j in rank]
    if mode == "donor":
        p = [donor_p[j] for j in rank]
    if mode == "fixed":
        p = [.5] * K

    from .deep_ref_followup import match_rows
    hood = near_mask((24, 24)).to(vi.device)[vi]
    match = match_rows(raw, z, hood)
    u, v = F.normalize(raw.float()), F.normalize(z[match].float())
    theta = (2*torch.atan2((v-u).norm(dim=-1), (v+u).norm(dim=-1))).tolist()
    cap = [min(t/2, math.pi/12) for t in theta]
    doses = [(1-q)*c for q, c in zip(p, cap)]
    perm = redistribute(doses, cap) if mode == "permute" else list(range(K))
    angle = [doses[j] for j in perm] if mode != "native" else [0.] * K
    matched = match.tolist()
    source = wrong_sources(matched, seed) if mode == "wrong" else matched
    out, stats = rotate(raw, z[source], angle)
    assert mode != "native" or torch.equal(out, raw)
    sel["expression"] = dict(mode=mode, bank_sha=bank_sha, rank=rank, p=p, theta=theta, angle=angle,
                             source=source, matched=matched, perm=perm, **stats)
    sel["query_stats"] = base.descriptor(out)
    return r, ri, out, vi, sel


def main():
    if "--prepare" in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--prepare", action="store_true")
        for k in ("parent", "index", "source", "cache", "audit", "out"):
            parser.add_argument("--"+k, type=Path, required=k not in ("cache", "audit"))
        parser.add_argument("--support", choices=("R1", "R2"), default="R1")
        args = parser.parse_args()
        bank = prepare(args.parent.resolve(), args.index.resolve(), args.source.resolve(), args.support,
                       args.cache.resolve() if args.cache else None, args.audit.resolve() if args.audit else None)
        if args.out.exists():
            raise FileExistsError(args.out)
        write_json(args.out, bank)
        print(len(bank["rows"]), digest(args.out))
        return

    from . import inc_native as native
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--bank", type=Path, required=True)
    extra, rest = parser.parse_known_args()
    bank_sha = digest(extra.bank)
    bank = json.loads(extra.bank.read_bytes())
    argv, old_load, old_routes = sys.argv, native.load_query, native.routes

    def load(host, sample, item, sup, ref, refid, ledger, cache):
        view = item["view_id"]
        row = bank["rows"][view]
        assert sample.manifest_sha256 == bank["manifest"]
        x, fp = old_load(host, sample, item, sup, ref, refid, ledger, cache)
        assert digest(fp) == row["sha"]
        x["b4"] = row, bank["rows"][row["donor"]]["p"], bank_sha
        return x, fp

    try:
        sys.argv = [argv[0], *rest]
        args = native.arguments()
        sys.argv = argv
        assert args.source.resolve() == Path(bank["paths"]["source"]) and args.support == bank["paths"]["support"]
        assert bank["module"] == digest(__file__) and set(args.arms) <= set(ARMS)
        assert str(args.cache.resolve() if args.cache else "") == (bank["paths"]["cache"] or "")
        native.load_query, native.routes = load, sys.modules[__name__]
        native.run(args)
    finally:
        native.load_query, native.routes, sys.argv = old_load, old_routes, argv


if __name__ == "__main__":
    main()
