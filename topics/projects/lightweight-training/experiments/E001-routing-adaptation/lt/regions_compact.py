"""Small deployable variant and training-only challenge controls for the four-region probe."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from .regions import _unit, _grid

# Compare explicit, non-equivalent regularizers for the channel content and the scalar.
CANDIDATES = dict(
    compact=("peak","h_peak"), background=("peak","centered"),
    other_peaks=("peak","peers"), scoreless=("h_peak",),
    shifted_quad=("peak","rolled"), pooled=("peak","query"),
    reference=("peak","ref"), difference_peak=("peak","diff_peak"),
    merger_peak=("peak","z_peak"), aligned_mean=("peak","mean"),
    balanced=("shape","centered"), dual=("peak","h_peak","z_peak"),
    single=("peak","h_peak"), uniform=("peak","h_peak"),
    shape=("shape",), h_peak=("shape","h_peak"), peak=("peak",),
)


@torch.no_grad()
def region_vectors(pair, center=False):
    """[4, 1+C] starting with the scalar wide peak. TL, TR, BL, BR, on the query device."""
    if pair.hw != (16,16) or len(pair.refs) != 1:
        raise ValueError("one support and 448 square required")
    a, b = pair.q["h16"], pair.refs[0]["h16"]
    if a.shape != b.shape or a.ndim != 3 or a.shape[:2] != (256,4) or a.device != b.device:
        raise ValueError("unaligned h16")
    with torch.autocast(device_type=a.device.type, enabled=False):
        q, r = _unit(a).flatten(0,1), _unit(b).flatten(0,1)
        d = 1-(q @ r.T).amax(1)
        ids = _grid(q.device)
        value, at = d[ids].max(1, keepdim=True)
        idx = ids.gather(1, at).flatten()
        content = q[idx]
        if center:
            content = content - q[ids].mean(1)
        return torch.cat((value, content), dim=1), idx//4, idx%4


def _make(data):
    h = data["h_peak"]
    return dict(data, centered=h-data["mean"], rolled=h.roll(2, dims=1),
                peers=h-(h.sum(1, keepdim=True)-h)/3)


def _evaluate(data, y, block, name, alpha):
    from .regions_probe import targets, _ridge, _inputs, attention
    weights = attention(data["peak"], name == "uniform")
    if name == "single":
        weights = torch.zeros_like(weights).scatter_(1, weights.argmax(1, keepdim=True), 1)
    values = torch.empty(len(y),13,dtype=torch.float64)
    for task, section in zip(("vis","type","loc"), (slice(0,1),slice(1,9),slice(9,13))):
        blocks = {k:_inputs(data[k], weights, task) for k in CANDIDATES[name]}
        x = torch.cat(list(blocks.values()), dim=1).double()
        for f in range(4):
            train = block!=f
            keep, target = targets(y, train, task)
            coef, bias = _ridge(blocks, target, keep, alpha)
            output = (x @ coef + bias).reshape(len(y),-1)
            if name == "single" and task == "loc":
                output = data["peak"].squeeze(2).double()
            values[~train,section] = output[~train]
    return values


def _replay(out, rows, data):
    from .routes import Routes
    from .routes_map_extract import load
    from .regions import region_parts
    ids = [json.loads(s) for s in (out/"ids.jsonl").read_text().splitlines()]
    seen = set()
    for i, row in enumerate(rows):
        if row["category"] in seen:
            continue
        seen.add(row["category"])
        q, qid, qhash = load(row["view_id"], row["image_sha256"])
        r, rid, rhash = load(row["support_view_ids"][0], row["support_sha256s"][0])
        assert ids[i] == [row["group_id"], qid, qhash, rid, rhash]
        pair = Routes(q,[r])
        parts = region_parts(pair)
        for k, v in parts.items():
            assert torch.equal(data[k][i], v)
        for center,name in ((False,"compact"),(True,"background")):
            feat, cell, child = region_vectors(pair, center=center)
            assert torch.equal(feat, torch.cat([data[k][i] for k in CANDIDATES[name]], dim=1))
            assert torch.equal(feat[:,0], torch.tensor(pair.wide)[cell])
            expected = _unit(q["h16"])[cell,child]
            if center:
                expected = expected-data["mean"][i]
            assert torch.equal(feat[:,1:], expected)
    assert len(seen) == 24
    print("exact replay", len(seen), "products", flush=True)


@torch.inference_mode()
def run(out):
    from .routes_map_extract import panel
    from .routes_map_score import folds
    from .regions_probe import read, labels, report_quick
    rows = panel()
    data = _make(read(out, rows))
    _replay(out, rows, data)
    y = labels(rows)
    block = torch.tensor(folds(rows))
    before = json.loads((out/"pred-1.json").read_text())
    for alpha in (1.,.1,10.):
        pred = {}
        for name in CANDIDATES:
            if alpha != 1. and name not in ("peak","shape","h_peak","compact","background","merger_peak","pooled","dual"):
                continue
            values = _evaluate(data, y, block, name, alpha)
            assert torch.isfinite(values).all()
            pred[name] = values.tolist()
            if name in before["pred"] and alpha == 1.:
                assert before["pred"][name] == pred[name]
            print(alpha, name, report_quick(y, values), flush=True)
        with (out/f"compact-{alpha:g}.json").open("x") as h:
            json.dump(dict(ids=[r["group_id"] for r in rows], alpha=alpha, pred=pred), h, allow_nan=False)
            h.write("\n")


if __name__ == "__main__":
    import sys
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 4
    run(Path(sys.argv[1]))
