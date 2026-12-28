"""Small shared affine probes on fixed region summaries. Labels only enter fitting/scoring."""
from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path

import numpy as np
import torch

from .routes_map_extract import panel
from .routes_map_score import folds

TYPES = ("AK","BX","CH","HS","PS","QS","YW","ZW")
LOC = ("upper-left","upper-right","lower-left","lower-right")
NONE = "no-visible-defect"
RECIPES = OrderedDict([
    ("support", ("support",)), ("mean", ("mean",)), ("z_mean", ("z_mean",)),
    ("peak", ("peak",)), ("shape", ("shape",)),
    *[(name, ("shape", name)) for name in (
        "h_peak", "z_peak", "diff_peak", "z_pool", "query", "ref", "diff",
        "absolute", "common", "local", "self_diff", "shifted")],
    ("pair", ("shape","query","diff")),
    ("context", ("shape","query","local")),
    ("merger", ("shape","z_pool","diff")),
    ("abs_pair", ("shape","query","absolute")),
    ("signed", ("diff",)),
])
UNIFORM = ("support", "mean", "z_mean")


def labels(rows):
    def decode(row):
        y = {k:row["questions"][k]["semantic_answer"] for k in ("vis","type","loc")}
        visible = y["vis"] == "Yes"
        if not visible and y != {"vis":"No","type":NONE,"loc":NONE}:
            raise ValueError("inconsistent negatives")
        return int(visible), TYPES.index(y["type"]) if visible else -1, LOC.index(y["loc"]) if visible else -1
    return torch.tensor([decode(row) for row in rows], dtype=torch.int64)


def attention(peak, uniform=False):
    """No label-dependent or category-dependent pooling."""
    return torch.full_like(peak, .25) if uniform else (16.*peak).softmax(1)


def _inputs(x, weights, task):
    if task == "loc":
        return (x-x.mean(1, keepdim=True)).flatten(0,1)
    return (x*weights).sum(1)


def _ridge(blocks, y, train, alpha):
    """Return a single raw-feature affine map with train-only centering and scaling."""
    if not train.any() or alpha <= 0:
        raise ValueError("empty fit or invalid penalty")
    means, scales, z = [], [], []
    for name, x in blocks.items():
        sub = x[train].double()
        mean = sub.mean(0)
        delta = sub-mean
        if name == "shape":
            scale = delta.square().mean(0).sqrt().clamp_min(1e-5)*np.sqrt(x.shape[-1])
        else:
            scale = delta.square().sum(1).mean().sqrt().clamp_min(1e-5).expand_as(mean)
        scale = scale*np.sqrt(len(blocks))
        means.append(mean)
        scales.append(scale)
        z.append(delta/scale)
    z = torch.cat(z, dim=1)
    target = y[train].double()
    center = target.mean(0)
    gram = z @ z.T
    gram.diagonal().add_(alpha)
    coef = (z.T @ torch.linalg.solve(gram, target-center))/torch.cat(scales)[:, None]
    return coef, center-torch.cat(means) @ coef


def targets(y, train, task):
    if task == "vis":
        return train, y[:, :1].float()
    if task not in ("loc","type"):
        raise ValueError(task)
    visible = train & (y[:,0] == 1)
    if task == "type":
        return visible, torch.eye(len(TYPES))[y[:,1].clamp_min(0)]
    return visible.repeat_interleave(4), torch.eye(4)[y[:,2].clamp_min(0)].reshape(-1,1)


def fit_heads(data, y, train, name, alpha=1.):
    weights = attention(data["peak"], name in UNIFORM)
    heads = {}
    for task in ("vis","type","loc"):
        keep, target = targets(y, train, task)
        blocks = {k:_inputs(data[k], weights, task) for k in RECIPES[name]}
        heads[task] = _ridge(blocks, target, keep, alpha)
    return heads


def predict(data, name, heads):
    x = torch.cat([data[k] for k in RECIPES[name]], dim=2)
    weights = attention(data["peak"], name in UNIFORM)
    out = []
    for task in ("vis","type","loc"):
        coef,bias = heads[task]
        scores = _inputs(x, weights, task).double() @ coef + bias
        out.append(scores.reshape(len(x),-1))
    return torch.cat(out, dim=1)


def prior(rows, y, train, camera):
    # A held-out product has no observations. Fall back to its camera, then global.
    result = torch.zeros(len(y), 13, dtype=torch.float64)
    for i in torch.where(~train)[0].tolist():
        sel = train & torch.tensor([row["camera"] == rows[i]["camera"] for row in rows])
        active = sel if camera and sel.any() else train
        pos = (y[:,0]==1) & active
        result[i,0] = y[active,0].double().mean()
        if not pos.any():
            pos = train & (y[:,0]==1)
        result[i,1:9] = torch.eye(8)[y[pos,1]].double().mean(0)
        result[i,9:] = torch.eye(4)[y[pos,2]].double().mean(0)
    return result


def read(out, rows):
    ids = [json.loads(s) for s in (out/"ids.jsonl").read_text().splitlines()]
    assert [e[0] for e in ids] == [r["group_id"] for r in rows]
    assert len({e[1] for e in ids}) == 768 and len({e[3] for e in ids}) == 120
    return torch.load(out/"features.pt", map_location="cpu", weights_only=True)


def report_quick(y, pred):
    pos = y[:,0]==1
    tp = pred[:,1:9].argmax(1)==y[:,1]
    lp = pred[:,9:].argmax(1)==y[:,2]
    correct = (pred[:,0]>.5) == pos
    return [int(z.sum()) for z in (tp, lp, tp & lp, correct & pos, correct & ~pos)]


@torch.inference_mode()
def main(out, alpha):
    rows = panel()
    y = labels(rows)
    block = torch.tensor(folds(rows))
    data = read(out, rows)
    pred = {}
    for name in ("prior","camera",*RECIPES):
        values = torch.full((len(rows),13), torch.nan, dtype=torch.float64)
        for f in range(4):
            train = block!=f
            if name in RECIPES:
                heads = fit_heads(data, y, train, name, alpha)
                output = predict(data, name, heads)
            else:
                output = prior(rows, y, train, name == "camera")
            values[~train] = output[~train]
        assert torch.isfinite(values).all()
        pred[name] = values.tolist()
        print(name, report_quick(y, values), flush=True)
    with (out/f"pred-{alpha:g}.json").open("x") as h:
        json.dump(dict(ids=[r["group_id"] for r in rows], alpha=alpha, pred=pred), h, allow_nan=False)
        h.write("\n")


if __name__ == "__main__":
    import sys
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 4
    main(Path(sys.argv[1]), float(sys.argv[2]))
