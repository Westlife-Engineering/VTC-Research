"""K3. Complementary subsets of H24. CPU-only design audit on X R1."""
from __future__ import annotations

import hashlib
import json
import re
import time

import numpy as np
import torch

from .features import TAPS
from .inc_rank import agree
from .signals import topk_stable

ARMS = ("core", "top", "near0", "near1", "far0", "far1", "hash0", "hash1")
SIDE = "e002/k3/side/v1/"
SPLIT = "e002/k3/split/v1/"

# Fix the first pair's higher-ranked member in A. Bit i-1 set means
# take the lower-ranked member of pair i in A (i = 1,...,11).
_BITS = (2 * np.arange(2048)[:, None] >> np.arange(12)) & 1
_A = np.stack([1 - _BITS, _BITS], axis=-1).reshape(2048, 24)
_A.setflags(write=False)
_DENOM = 12 * 23**2


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _geometry(cells):
    y, x = np.divmod(cells, 24)
    quadrants = np.eye(4, dtype=np.int64)[(y // 12) * 2 + x // 12]
    # Common denominator 23². Sort on exact integers even at the quartile boundary.
    moments = np.stack((23*x, 23*y, x*x, y*y, x*y), axis=1)
    return quadrants, moments


def _candidates(order):
    q, m = _geometry(order)
    signed = 2*_A - 1
    # Balanced orientation exists: regard each pair as an edge joining its
    # quadrants. Join odd vertices in pairs, orient Euler tours, remove added
    # edges, then reverse all edges if necessary to put the first rank in A.
    balanced = np.flatnonzero((np.abs(signed @ q) <= 1).all(axis=1))
    _require(len(balanced), "no balanced split")
    delta = signed[balanced] @ m
    position = (delta**2).sum(axis=1)
    best = np.argsort(position, kind="stable")[:(len(balanced) + 3) // 4]
    return balanced[best], len(balanced), position[best], delta[best]


def _norm(a):
    n = np.sqrt((a*a).sum(axis=-1))
    _require(np.all(n > 0) and np.isfinite(n).all(), "undefined merger direction")
    return n


def _cos(means, full):
    return np.clip((means * full).sum(axis=-1) / (_norm(means) * _norm(full)), -1., 1.)


def _unit(z, cells):
    rows = z[cells].detach().double().numpy()
    norms = _norm(rows)
    return rows / norms[:, None], norms


def _stats(z, d, cells, full):
    unit, norms = _unit(z, cells)
    mean = unit.mean(axis=0)
    i, j = np.triu_indices(12, k=1)
    q, m = _geometry(cells)
    return dict(cos=float(_cos(mean, full)), mean_norm=float(_norm(mean)),
                row_norm=float(norms.mean()), pair_cos=float((unit[i]*unit[j]).sum(axis=1).mean()),
                h24=float(d[cells].double().mean()), quadrants=q.sum(axis=0).tolist(),
                moments=(m.sum(axis=0)/_DENOM).tolist())


def partition(x, seed):
    """Return eight raster-ordered routes and JSON diagnostics for one view.

    Only Qwen CPU z, dev and the query pixel SHA-256 enter the design. Half 0
    uses the same orientation bit across policies. Half 1 is its complement.
    """
    _require(isinstance(seed, str) and re.fullmatch("[a-f0-9]{64}", seed), "pixel SHA-256")
    z, dev = x["z"], x["dev"]
    _require(z.device.type == dev.device.type == "cpu" and z.dtype == torch.bfloat16
             and z.shape == (576, 3584) and dev.shape == (len(TAPS), 576)
             and dev.is_floating_point() and torch.isfinite(dev).all() and torch.isfinite(z).all(),
             "expected finite CPU merger and deviations")
    d = dev[TAPS.index(24)]
    order, core = topk_stable(d, 24), topk_stable(agree(x), 12)
    ids, balanced, sq, delta = _candidates(order)
    unit, _ = _unit(z, order)
    full = unit.mean(axis=0)
    # Both halves are reduced in rank order. No model, RNG or downstream
    # outcome is consulted in scoring or in the hash control.
    a = _A[ids]
    cosines = []
    for half in (a, 1-a):
        means = np.einsum("ij,jk->ik", half.astype(np.float64), unit) / 12
        cosines.append(_cos(means, full))
    scores = (cosines[0] + cosines[1])/2

    side_sha = hashlib.sha256((SIDE + seed).encode("ascii")).hexdigest()
    split_sha = hashlib.sha256((SPLIT + seed).encode("ascii")).hexdigest()
    side, index = int(side_sha, 16) % 2, int(split_sha, 16) % len(ids)
    routes = dict(core=sorted(core), top=sorted(order[:12]))
    split = {}
    for name, i in (("near", int(scores.argmax())), ("far", int(scores.argmin())), ("hash", index)):
        for k in (0, 1):
            mask = a[i] == (1 ^ side ^ k)
            routes[name + str(k)] = sorted(np.asarray(order)[mask].tolist())
        split[name] = dict(id=int(ids[i]), index=i, cos=float(scores[i]),
                           position_sq=float(sq[i] / _DENOM**2),
                           position_delta=((1 - 2*side) * delta[i] / _DENOM).tolist())

    stats = {name: _stats(z, d, cells, full) for name, cells in routes.items()}
    meta = dict(h24_order=order, core_order=core, h24_scores=d[order].tolist(),
                counts=dict(all=len(_A), balanced=balanced, retained=len(ids)),
                hash=dict(seed=seed, side_domain=SIDE, side_sha256=side_sha, side=side,
                          split_domain=SPLIT, split_sha256=split_sha, index=index),
                full_norm=float(_norm(full)), split=split, stats=stats)
    return routes, meta


def _check(routes, meta, j7):
    """Check the chosen physical rows and recompute summaries in raster order."""
    order, cells = meta["h24_order"], j7["cells"]
    _require(order == j7["order"] and sorted(order) == cells and len(set(cells)) == 24,
             "H24 order changed")
    _require(tuple(routes) == ARMS and all(r == sorted(set(r)) and len(r) == 12
             and 0 <= r[0] <= r[-1] < 576 for r in routes.values()), "invalid routing budget")
    _require(routes["top"] == sorted(order[:12]) and routes["core"] == sorted(meta["core_order"]),
             "control routes")
    for name, split in meta["split"].items():
        a, b = [name + k for k in "01"]
        _require(sorted(routes[a] + routes[b]) == cells and order[0] in routes[name+str(meta["hash"]["side"])]
                 and all((i in routes[a]) != (j in routes[a]) for i, j in zip(order[::2], order[1::2])),
                 "complementarity, rank or orientation mismatch")
        first, second = meta["stats"][a], meta["stats"][b]
        sq = sum((i-j)**2 for i,j in zip(first["moments"], second["moments"]))
        _require(all(abs(i-j) <= 1 for i,j in zip(first["quadrants"], second["quadrants"]))
                 and abs(sq - split["position_sq"]) < 1e-12
                 and abs((first["cos"] + second["cos"])/2 - split["cos"]) < 1e-12,
                 "balance, position or cosine mismatch")
    s = meta["split"]
    _require(s["near"]["cos"] >= s["hash"]["cos"] >= s["far"]["cos"], "wrong extrema")


def _record(root, entry, j7, manifest):
    from .cohort import view_key
    from .config import digest
    from .inc_camera_inputs import token
    from .runlog import tensor_digest

    view = entry["view"]
    a = j7["choices"]["a"]
    path = root/"cache/features/qwen"/(view_key(view) + ".pt")
    _require(path.resolve() == path and digest(path) == entry["file"] == a["cache"], "cache file changed")
    x = torch.load(path, map_location="cpu", weights_only=True)
    _require(x["view_id"] == view and j7["qid"] == view + "::binary" and x["support"] == "R1"
             and x["support_view_id"] == entry["support"] == a["donor"] and x["ref_z"] == entry["ref_z"]
             and x["manifest"] == manifest and tuple(x["taps"]) == TAPS
             and x["pixels_sha256"] == entry["pixels"] == j7["query_pixels"], "R1 identity")
    z, dev = x["z"], x["dev"]
    h24 = tensor_digest(dev[TAPS.index(24)])
    _require(dev.dtype == torch.float32 and h24 == tensor_digest(torch.tensor(a["dev"], dtype=torch.float32))
             and tensor_digest(z) == j7["query_z"] and tensor_digest(z[a["cells"]]) == a["selected_z"],
             "J7 tensor mismatch")
    routes, meta = partition(dict(z=z, dev=dev), x["pixels_sha256"])
    _check(routes, meta, a)
    design = dict(routes=routes, meta=meta)
    return dict(view_id=view, support_view_id=a["donor"], cache=a["cache"], query_pixels=j7["query_pixels"],
                query_z=j7["query_z"], dev_sha256=tensor_digest(dev), h24_sha256=h24,
                token=token(design), **design)


def _summary(rows):
    def describe(values):
        data = np.asarray(values)
        return dict(mean=float(data.mean()), min=float(data.min()), median=float(np.median(data)),
                    max=float(data.max()))

    ms = [r["meta"] for r in rows]
    splits = [m["split"] for m in ms]
    gaps = [s["near"]["cos"] - s["far"]["cos"] for s in splits]
    return dict(
        balanced=describe([m["counts"]["balanced"] for m in ms]),
        retained=describe([m["counts"]["retained"] for m in ms]),
        only_one=sum(m["counts"]["retained"] == 1 for m in ms),
        same_extremes=sum(s["near"]["id"] == s["far"]["id"] for s in splits),
        side1=sum(m["hash"]["side"] for m in ms),
        near_minus_far=describe(gaps), positive_gap=sum(g > 0 for g in gaps),
        split={k: {f: describe([s[k][f] for s in splits]) for f in ("cos", "position_sq")}
               for k in ("near", "far", "hash")},
        stats={a: {f: describe([m["stats"][a][f] for m in ms])
                   for f in ("cos", "mean_norm", "row_norm", "pair_cos", "h24")} for a in ARMS})


def audit():
    """Verify X against the accepted R1 file index and J7 tensors before writing."""
    import sys
    from .cohort import read_lines
    from .config import EXP, digest, run_dir
    from .inc_camera_inputs import SOURCE
    from .inc_label_inputs import SELECTION
    from .inc_source_swap import CACHE
    from .runlog import now, write_json

    start, t0 = now(), time.monotonic()
    root = run_dir()
    out = root/"summary/partition-design"
    _require(out.parent.resolve() == out.parent and not out.exists(), "output occupied or redirected")
    source = root/"dataset"
    folder = root/"summary/camera-qwen"
    index_path = root/"acceptance/cache-R1.json"
    path = folder/"selection.jsonl"
    _require(digest(source/"data/MANIFEST.sha256") == SOURCE and digest(index_path) == CACHE["R1"]
             and digest(folder/"audit.json") == SELECTION, "changed X source, R1 index or J7 audit")
    index = json.loads(index_path.read_bytes())
    j7 = json.loads((folder/"audit.json").read_bytes())
    _require(index["manifest"] == j7["manifest"] == SOURCE and j7["source"] == str(source)
             and digest(path) == j7["sha"][path.name], "changed J7 coordinates or manifest")
    table = read_lines(path)
    by_qid = {r["qid"]: r for r in table}
    views = {r["view"]+"::binary" for r in index["inputs"]}
    _require(len(table) == len(by_qid) == len(index["inputs"]) == 720 and by_qid.keys() == views,
             "duplicate or missing X input")
    rows = [_record(root, r, by_qid[r["view"]+"::binary"], SOURCE) for r in index["inputs"]]
    summary = _summary(rows)
    out.mkdir()
    output = out/"routes.jsonl"
    with output.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    _require(read_lines(output) == rows, "design readback failed")
    files = ["e002/"+n+".py" for n in ("inc_partition", "inc_rank", "features", "signals",
             "inc_camera_inputs", "inc_label_inputs", "inc_source_swap", "cohort", "config", "runlog")]
    files.append("tests/test_inc_partition.py")
    proof = dict(schema="e002/partition-design-v1", source=str(source), manifest=SOURCE, support="R1",
                 n=len(rows), arms=ARMS, cache=CACHE["R1"], selection=dict(path=str(folder),
                 audit=SELECTION, file=j7["sha"][path.name]), sha={output.name:digest(output)},
                 files={f:digest(EXP/f) for f in files}, summary=summary, cmd=sys.orig_argv,
                 started=start, ended=now(), seconds=time.monotonic()-t0, device="cpu",
                 torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads())
    write_json(out/"audit.json", proof)
    print(json.dumps(dict(n=len(rows), gap=summary["near_minus_far"], file=proof["sha"],
                          audit=digest(out/"audit.json"), seconds=proof["seconds"])))


if __name__ == "__main__":
    audit()
