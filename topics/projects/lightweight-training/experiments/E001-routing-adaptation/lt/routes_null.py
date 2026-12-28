"""Null-match. Calibrate a query discrepancy by the matched support patch's own rarity."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
import torch

from .routes_map import _cell, _similarity, summarize


@dataclass(frozen=True)
class Reference:
    source: torch.Tensor
    unit: torch.Tensor
    other_cell: torch.Tensor
    other_patch: torch.Tensor


@torch.no_grad()
def prepare_reference(ref):
    """One immutable reference. No queries, additional layers, labels or extra references."""
    h = ref["h16"]
    if h.ndim != 3 or h.shape[1] != 4 or len(h) < 2:
        raise ValueError("expected at least two four-patch cells")
    with torch.autocast(device_type=h.device.type, enabled=False):
        r = _similarity(h)
        sim = r @ r.T
        sim.fill_diagonal_(-torch.inf)
        other_patch = (1 - sim.amax(1)).clamp_min(0)
        # Mask every 4-by-4 diagonal block without allocating another full score matrix.
        sim.view(len(h), 4, len(h), 4).diagonal(dim1=0, dim2=2).fill_(-torch.inf)
        other_cell = (1 - sim.amax(1)).clamp_min(0)
    return Reference(h, r, other_cell, other_patch)


def _match(routes, prepared):
    if len(routes.refs) != 1:
        raise ValueError("single support required")
    q = routes.q["h16"]
    ref = routes.refs[0]
    if q.shape != ref["h16"].shape or len(q) != routes.n or q.device != ref["h16"].device:
        raise ValueError("unaligned h16")
    if prepared is None:
        prepared = prepare_reference(ref)
    if prepared.source is not ref["h16"]:
        raise ValueError("prepared for a different support")
    sim = _similarity(q) @ prepared.unit.T
    best, pos = sim.max(1)
    return sim, 1-best, pos, prepared


def _deduct(gap, noise):
    return _cell((gap - .5*noise).clamp_min(0))


@torch.no_grad()
def null_evidence(routes, prepared=None):
    """Return (top-two mean, raster field). Keep the original wide match, then discount it."""
    with torch.autocast(device_type=routes.z.device.type, enabled=False):
        _, gap, pos, ref = _match(routes, prepared)
        field = _deduct(gap, ref.other_cell[pos])
        return summarize(field), field


@torch.no_grad()
def controls(routes, prepared=None):
    """Ablations computed on exactly the same query-to-support similarities."""
    with torch.autocast(device_type=routes.z.device.type, enabled=False):
        sim, gap, pos, ref = _match(routes, prepared)
        noise = ref.other_cell
        matched = noise[pos]
        # The same multiset is reassigned to other queries in roll. The mean control
        # removes its image-level offset only. Reverse uses the query as its own baseline.
        fields = {
            "wide": _cell(gap),
            "knn4": _cell(1-sim.topk(4, dim=1).values.mean(1)),
            "null_ref": _deduct(gap, matched),
            "roll": _deduct(gap, matched.roll(len(matched)//2)),
            "mean": _deduct(gap, matched.mean()),
            "same_xy": _deduct(gap, noise),
            "patch": _deduct(gap, ref.other_patch[pos]),
            "reverse": _deduct(gap, (1-sim.amax(0))[pos].clamp_min(0)),
        }
        return fields


def _collect(out):
    from .routes import Routes
    from .routes_map_extract import load, panel
    from .routes_map_mix import mix_evidence

    @lru_cache(maxsize=120)
    def support(vid, sha):
        r, key, digest = load(vid, sha)
        return r, key, digest, prepare_reference(r)

    with (out/"fields.jsonl").open("x") as stream:
        for i, row in enumerate(panel()):
            q, qkey, qsha = load(row["view_id"], row["image_sha256"])
            r, rkey, rsha, ref = support(row["support_view_ids"][0], row["support_sha256s"][0])
            routes = Routes(q, [r])
            maps = controls(routes, ref)
            if i % 64 == 0:
                assert maps["wide"].tolist() == routes.wide
                assert torch.equal(maps["knn4"], mix_evidence(routes, "knn4")[1])
                assert torch.equal(maps["null_ref"], null_evidence(routes)[1])
                print(i, support.cache_info(), flush=True)
            record = dict(group=row["group_id"], query=qkey, query_sha256=qsha,
                          support=rkey, support_sha256=rsha,
                          maps={a: v.tolist() for a, v in maps.items()})
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False)+"\n")
    print("complete", i+1, support.cache_info(), flush=True)


def _bootstrap(block, category, pos, normal, tiny, values, hits, draws=10000):
    """Resample the six products within each held-out fold. Re-rank normals on every draw."""
    rng = np.random.default_rng(42)
    tail = {a: np.zeros(draws) for a in values}
    correct = {a: np.zeros(draws) for a in values}
    small_n = np.zeros(draws)
    for f in range(4):
        cats = np.unique(category[block == f])
        assert len(cats) == 6
        p = np.stack([np.where((category == c) & pos)[0] for c in cats])
        n = np.stack([np.where((category == c) & normal)[0] for c in cats])
        assert p.shape == (6, 16) and n.shape == (6, 8)
        sample = rng.integers(0, 6, size=(draws, 6))
        ip = p[sample].reshape(draws, 96)
        ine = n[sample].reshape(draws, 48)
        small_n += tiny[ip].sum(1)
        for name, s in values.items():
            hard = np.partition(s[ine], -5, axis=1)[:, -5:]
            diff = s[ip, None] - hard[:, None, :]
            tail[name] += ((diff > 0).sum((1, 2)) + .5*(diff == 0).sum((1, 2))) / (96*5*4)
            correct[name] += (tiny[ip] & hits[name][ip]).sum(1)
    intervals = {}
    for other in values:
        if other == "null_ref":
            continue
        delta = tail["null_ref"]-tail[other]
        change = (correct["null_ref"]-correct[other])/small_n
        intervals[other] = dict(tail=np.percentile(delta, [2.5, 97.5]).tolist(),
                                tiny=np.percentile(change, [2.5, 97.5]).tolist())
    return intervals


def _alarm(values, block, normal):
    decisions = np.zeros(len(block), dtype=bool)
    cuts = []
    for f in range(4):
        train = normal & (block != f)
        cut = float(np.quantile(values[train], .95, method="higher"))
        cuts.append(cut)
        decisions[block == f] = values[block == f] > cut
    return decisions, cuts


def _score(out):
    from .routes_map_extract import panel
    from .routes_map_score import folds, auc, fields
    rows = panel()
    samples = [json.loads(line) for line in (out/"fields.jsonl").read_text().splitlines()]
    assert [r["group_id"] for r in rows] == [r["group"] for r in samples]
    block = folds(rows)
    category = np.asarray([r["category"] for r in rows])
    state = np.asarray([r["visibility"] for r in rows])
    code = np.asarray([r["code"] for r in rows])
    quad = ("upper-left", "upper-right", "lower-left", "lower-right")
    target = np.asarray([quad.index(r["loc"]) if r["visibility"] == "visible" else -1 for r in rows])
    pos, normal, hidden = (state == key for key in ("visible", "normal", "invisible"))
    tiny = np.asarray([0 < r["mask_pixels"] <= 1048 for r in rows])
    small = np.asarray([0 < r["mask_pixels"]*400 < 1024**2 for r in rows])
    assert (pos.sum(), normal.sum(), hidden.sum(), tiny.sum(), small.sum()) == (384, 192, 192, 192, 295)
    stats, hits, values, alarms = {}, {}, {}, {}
    for name in samples[0]["maps"]:
        field = np.asarray([r["maps"][name] for r in samples])
        assert field.shape == (768, 256) and np.isfinite(field).all()
        predicted, scores = fields(field)
        s = values[name] = scores["top"]
        hit = hits[name] = (predicted == target)
        alarm, cuts = _alarm(s, block, normal)
        alarms[name] = alarm
        groups = []
        for f in range(4):
            keep = block == f
            negative = s[keep & normal]
            hard = np.sort(negative)[-5:]
            groups.append(dict(tail=auc(s[keep & pos], hard), tiny_tail=auc(s[keep & tiny], hard),
                 normal_auc=auc(s[keep & pos], negative), all_auc=auc(s[keep & pos], s[keep & ~pos]),
                 tiny_n=int((keep & tiny).sum()), tiny_correct=int((hit & keep & tiny).sum()),
                 normal_fp=int((alarm & keep & normal).sum()), detected=int((alarm & keep & pos).sum())))
        macro = {m: float(np.mean([g[m] for g in groups])) for m in ("tail", "tiny_tail", "normal_auc", "all_auc")}
        stats[name] = dict(**macro, cuts=cuts, folds=groups,
          correct=int(hit.sum()), tiny_correct=int((hit & tiny).sum()), small_correct=int((hit & small).sum()),
          detected=int((alarm & pos).sum()), tiny_detected=int((alarm & tiny).sum()),
          tiny_both=int((alarm & hit & tiny).sum()), normal_fp=int((alarm & normal).sum()),
          invisible_fp=int((alarm & hidden).sum()), by_code={
            k: dict(n=int((code == k).sum()), hit=int((hit & (code == k)).sum()),
                    detected=int((alarm & (code == k)).sum())) for k in np.unique(code[pos])})
        print(name, macro, "tiny", stats[name]["tiny_correct"], "normal", stats[name]["normal_fp"], flush=True)
    changed = {}
    for key, flags in (("tiny_location", tiny), ("visible_location", pos),
                       ("normal_alarm", normal), ("tiny_alarm", tiny), ("visible_alarm", pos)):
        ok = hits if key.endswith("_location") else alarms
        changed[key] = dict(added=int((flags & ok["null_ref"] & ~ok["wide"]).sum()),
                            removed=int((flags & ~ok["null_ref"] & ok["wide"]).sum()))
    paired = _bootstrap(block, category, pos, normal, tiny, values, hits)
    with (out/"summary.json").open("x") as stream:
        json.dump(dict(methods=stats, paired=paired, changed=changed), stream, allow_nan=False, indent=2)
        stream.write("\n")


def _sensitivity(out):
    """Post-hoc falsification. Retain all nonzero axial shifts without picking their winner."""
    from .routes import Routes
    from .routes_map_extract import load, panel
    from .routes_map_score import auc, fields, folds

    @lru_cache(maxsize=120)
    def support(vid, sha):
        r, key, digest = load(vid, sha)
        return r, key, digest, prepare_reference(r)

    rows = panel()
    names = ["wide", "null_ref", "plus"] + [f"{axis}{i}" for axis in "yx" for i in range(1, 16)]
    values, predictions, rarity = [], [], []
    with (out/"fields.jsonl").open() as source, (out/"sensitivity.jsonl").open("x") as log:
        for row, line in zip(rows, source, strict=True):
            old = json.loads(line)
            q, qkey, qsha = load(row["view_id"], row["image_sha256"])
            r, rkey, rsha, ref = support(row["support_view_ids"][0], row["support_sha256s"][0])
            assert [qkey, qsha, rkey, rsha] == [old[k] for k in ("query", "query_sha256", "support", "support_sha256")]
            _, gap, pos, _ = _match(Routes(q, [r]), ref)
            e = ref.other_cell[pos]
            maps = [_cell(gap), _deduct(gap, e), _deduct(gap, -e)]
            maps.extend(_deduct(gap, e.view(16, 16, 4).roll(i, dim).flatten())
                        for dim in (0, 1) for i in range(1, 16))
            assert all(maps[j].tolist() == old["maps"][a] for j, a in ((0, "wide"), (1, "null_ref"), (10, "roll")))
            pred, scores = fields(torch.stack(maps).numpy().astype(np.float64))
            predictions.append(pred)
            values.append(scores["top"])
            rarity.append(float(e[int(gap.argmax())]))
            log.write(json.dumps(dict(group=old["group"], peak_rarity=rarity[-1],
                                      scores=values[-1].tolist(), loc=pred.tolist()), allow_nan=False)+"\n")
    block = folds(rows)
    state = np.asarray([r["visibility"] for r in rows])
    quad = ("upper-left", "upper-right", "lower-left", "lower-right")
    target = np.asarray([quad.index(r["loc"]) if r["visibility"] == "visible" else -1 for r in rows])
    tiny = np.asarray([0 < r["mask_pixels"] <= 1048 for r in rows])
    visible, normal = state == "visible", state == "normal"
    stats = {}
    for name, s, y in zip(names, np.asarray(values).T, np.asarray(predictions).T, strict=True):
        tail = [auc(s[visible & (block == f)], np.sort(s[normal & (block == f)])[-5:]) for f in range(4)]
        stats[name] = dict(tail=float(np.mean(tail)), correct=int((y == target).sum()),
                           tiny=int(((y == target) & tiny).sum()))
    roll = list(stats.values())[3:]
    quantiles = {k: np.percentile([r[k] for r in roll], [0, 25, 50, 75, 100]).tolist() for k in stats["wide"]}
    hit = np.asarray(predictions)[:, 0] == target
    hard = np.zeros(len(rows), dtype=bool)
    for f in range(4):
        ids = np.where(normal & (block == f))[0]
        hard[ids[np.argsort(np.asarray(values)[ids, 0])[-5:]]] = True
    slices = dict(visible_hit=hit, visible_miss=visible & ~hit, normal=normal, high_normal=hard,
                  tiny_hit=hit & tiny, tiny_miss=tiny & ~hit)
    peak = {a: dict(n=int(k.sum()), median=float(np.median(np.asarray(rarity)[k]))) for a, k in slices.items()}
    result = dict(names=names, metrics=stats, quantiles=quantiles, peak=peak)
    with (out/"sensitivity.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(quantiles, peak, stats["plus"], flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    tasks = ap.add_mutually_exclusive_group()
    tasks.add_argument("--score", action="store_true")
    tasks.add_argument("--sensitivity", action="store_true")
    args = ap.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 6
    (_score if args.score else _sensitivity if args.sensitivity else _collect)(args.out)
