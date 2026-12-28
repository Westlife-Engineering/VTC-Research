"""B4 training-only audit: same-count replacements and independent residual replay."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .evidence import add_evidence
from .routes import Routes
from .routes_geometry_residual import innovation_slot
from .routes_geometry_score import _mask, _draws
from .routes_map_extract import load, panel
from .routes_map_score import folds, fields, auc


def _control(wide, selected, masks, k):
    """Hold actual additions or removals fixed. Integrate uniform replacement exactly."""
    out = {a: [] for a in ("both", "add", "remove", "neither")}
    for order, action, mask in zip(wide, selected, masks, strict=True):
        keep = sorted(set(order[:k]) & set(action[:k]))
        added = sorted(set(action[:k]) - set(keep))
        r = len(added)
        top = order[:k-r]
        next_k = order[k:2*k]
        random_mass = mask[next_k].sum()*r/k
        random_miss = math.comb(int((mask[next_k] == 0).sum()), r)/math.comb(k, r)
        for a, retained, use_added in (("both", keep, True), ("add", top, True),
                                        ("remove", keep, False), ("neither", top, False)):
            mass = mask[retained].sum()
            p_none = int(mask[added].sum() == 0) if use_added else random_miss
            out[a].append((mass + (mask[added].sum() if use_added else random_mass),
                           1. if mass > 0 else 1. - p_none))
    return {a: np.asarray(data) for a, data in out.items()}


def _replay(records, rows):
    """Recompute all vector energies with double precision and direct subtraction."""
    maximum, matched, anchors = 0., 0, 0
    seen = set()
    for row, record in zip(rows, records, strict=True):
        if row["category"] in seen:
            continue
        seen.add(row["category"])
        q, qid, qh = load(row["view_id"], row["image_sha256"])
        r, rid, rh = load(row["support_view_ids"][0], row["support_sha256s"][0])
        assert [record[k] for k in ("query", "query_sha256", "support", "support_sha256")] == [qid, qh, rid, rh]
        x, y = (F.normalize(item["h16"].flatten(0, 1).float(), dim=1) for item in (q, r))
        j = (x @ y.T).argmax(1)
        delta = (x.double() - y[j].double()).view(256, 4, -1)
        mu = delta.mean(1).T.reshape(1, -1, 16, 16)
        def ring_total(z):
            return F.avg_pool2d(z, 3, stride=1, padding=1, divisor_override=1) - z
        mean = (ring_total(mu)/ring_total(torch.ones_like(mu[:, :1]))).flatten(2).transpose(1, 2)[0, :, None, :]
        projection = ((mean*delta).sum(2, keepdim=True)/mean.square().sum(2, keepdim=True).clamp_min(1e-8)).clip(0, 1)
        alternate = (.5*(delta-projection*mean).square().sum(2)).amax(1)
        base = torch.tensor(record["maps"]["innovation"], dtype=torch.float64)
        maximum = max(maximum, float((alternate-base).abs().max()))
        routes = Routes(q, [r])
        for k in (16, 64):
            slot = innovation_slot(routes, k)
            idx = slot["idx"]
            assert torch.equal(idx, base.argsort(descending=True, stable=True)[:k].sort().values)
            assert torch.equal(slot["z"], q["z"][idx])
            add_evidence(routes, slot, "map")
            assert torch.equal(slot["extra"][:, 0], torch.tensor(record["maps"]["wide"])[idx])
            matched += int(torch.equal(idx, alternate.argsort(descending=True, stable=True)[:k].sort().values))
            anchors += 1
    assert len(seen) == 24 and maximum < 1e-5
    return dict(images=len(seen), slots=anchors, alt_exact_idx=matched, max_delta=maximum)


def audit(out):
    rows = panel()
    records = [json.loads(s) for s in (out/"maps.jsonl").read_text().splitlines()]
    assert [r["group"] for r in records] == [r["group_id"] for r in rows]
    v = np.asarray([r["visibility"] == "visible" for r in rows])
    tiny = np.asarray([0 < r["mask_pixels"] <= 1048 for r in rows])
    small = np.asarray([0 < r["mask_pixels"]*400 < 1024**2 for r in rows])
    groups = np.asarray([r["category"] for r in rows])
    block = folds(rows)
    masks = np.stack([_mask(row) if yes else np.zeros(256) for row, yes in zip(rows, v, strict=True)])
    out_data = dict(replay=_replay(records, rows), budget={}, by_product={})
    rankings = {}
    for a in ("wide","knn4","innovation","whole","subtract"):
        x = np.asarray([r["maps"][a] for r in records])
        rankings[a] = np.argsort(-x, axis=1, kind="stable")
        s = fields(x)[1]["top"]
        stats = [auc(s[v & (groups == c)], s[~v & (groups == c)]) for c in np.unique(groups)]
        out_data["by_product"][a] = dict(auc=float(np.mean(stats)), individual=stats)
    for k in (16, 64):
        mobility = _control(rankings["wide"], rankings["innovation"], masks, k)
        for name, ids in rankings.items():
            mass = np.take_along_axis(masks, ids[:, :k], axis=1).sum(1)
            mobility[name] = np.column_stack((mass, mass > 0))
        np.testing.assert_allclose(mobility["both"], mobility["innovation"])
        result = {}
        for label, subset in (("micro1048", tiny), ("tiny400", small), ("visible", v)):
            ci = _draws(groups, subset)
            full = mobility["innovation"]
            test = {}
            for name, measures in mobility.items():
                delta = full[:, 0]-measures[:, 0]
                test[name] = dict(mass=float(measures[subset, 0].mean()),
                    touch=float(measures[subset, 1].sum()), delta=float(delta[subset].mean()),
                    interval=ci(delta), folds=[float(delta[subset & (block == b)].mean()) for b in range(4)])
            result[label] = test
        out_data["budget"][k] = result
    with (out/"audit.json").open("x") as stream:
        json.dump(out_data, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(out_data["replay"])
    print({a: v["auc"] for a,v in out_data["by_product"].items()})
    for k in (16, 64):
        for name, m in out_data["budget"][k]["micro1048"].items():
            print(k, name, *(round(m[j], 4) for j in ("mass","touch","delta")),
                  np.round(m["interval"], 4), np.round(m["folds"], 4))


if __name__ == "__main__":
    import sys
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 6
    audit(Path(sys.argv[1]))
