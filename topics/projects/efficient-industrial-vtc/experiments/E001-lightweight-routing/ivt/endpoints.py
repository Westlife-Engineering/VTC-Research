"""Paired MMAD estimates. Verify source-macro deltas against the frozen evaluator."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from mmad import SOURCES, TASKS
from mmad.score import JOINT_ENDPOINTS, SLOTS, bounds, joint_inputs, scores, slot_for
from .spec import SEED

TITLES = (*TASKS, "Average")
CODES = ("ad", "dc", "dl", "dd", "da", "oc", "oa", "mean")


def code(values):
    return {key: values[task] for key, task in zip(CODES, TITLES, strict=True)}


def transitions(ref, cand):
    pre, post = np.asarray(ref), np.asarray(cand)
    assert pre.dtype == post.dtype == bool and pre.shape == post.shape
    nref = int(pre.sum())
    loss = int((pre & ~post).sum())
    gain = int((post & ~pre).sum())
    assert nref + gain - loss == post.sum()
    return dict(n=len(ref), ref_correct=nref, cand_correct=int(post.sum()),
                wrong_to_right=gain, right_to_wrong=loss, net=gain-loss,
                retained=(nref-loss)/nref if nref else None)


def question_metadata(images):
    pairs = [(i, q) for i, image in enumerate(images) for q in image["questions"]]
    ids = [q["id"] for _, q in pairs]
    assert len(ids) == len(set(ids))
    y = np.array([ord(q["answer"])-65 for _, q in pairs], dtype=np.int16)
    slot = np.array([slot_for(images[i], q) for i, q in pairs])
    owner = np.array([i for i, _ in pairs])
    return dict(ids=ids, y=y, slot=slot, owner=owner, questions=[q for _, q in pairs])


def assemble(images, meta, hits):
    """Column zero holds the fixed denominator. Multiple questions in a slot are retained."""
    assert hits.dtype == bool and hits.shape[0] == len(meta["y"])
    shape = (len(images), len(SLOTS), hits.shape[1]+1)
    raw = np.zeros(shape, dtype=np.int32)
    np.add.at(raw, (meta["owner"], meta["slot"]), np.column_stack((np.ones(len(hits), np.int16), hits)))
    normal = np.array([im["status"] == "normal" for im in images])
    endpoints, _, _ = joint_inputs(raw, normal)
    assert raw[:, :, 0].sum() == len(hits)
    return np.concatenate((raw, endpoints), axis=1)


def detection(pred, correct, meta):
    """Path-normal false alarms are explicit Yes outputs. A missing or invalid No is not a Yes."""
    normal = meta["slot"] == 0
    positive = meta["slot"] == 1
    yes, no, maybe, unknown = np.zeros((4, len(normal)), dtype=bool)
    for i in np.flatnonzero(normal | positive):
        if pred[i] >= 0:
            text = meta["questions"][i]["options"][pred[i]].casefold().strip().rstrip(".")
            assert text in ("yes", "no", "maybe", "unknown")
            yes[i], no[i] = text == "yes", text == "no"
            maybe[i], unknown[i] = text == "maybe", text == "unknown"
    result = {}
    for tag, mask in (("normal", normal), ("abnormal", positive)):
        n = int(mask.sum())
        result.update({tag + "_n":n, tag + "_yes":int(yes[mask].sum()), tag + "_no":int(no[mask].sum()),
                       tag + "_maybe":int(maybe[mask].sum()), tag + "_unknown":int(unknown[mask].sum()),
                       tag + "_invalid":int((pred[mask] == -1).sum()), tag + "_missing":int((pred[mask] == -2).sum()),
                       tag + "_other":int((~yes[mask] & ~no[mask]).sum()), tag + "_correct":int(correct[mask].sum()),
                       tag + "_yes_pct":float(100*yes[mask].mean()) if n else None})
    return result


def strata_for(images):
    strata = defaultdict(list)
    for i, image in enumerate(images):
        strata[image["source"], image["category"]].append(i)
    return strata


def alarm_pairs(images, names, pred, meta, repeats):
    """Explicit Yes on path-normal and path-abnormal queries. Never impute missing questions."""
    from .estimates import cluster_counts, ci
    strata = [(r["source"], r["category"]) for r in images]
    weights = cluster_counts(strata, repeats)
    out = []
    for status, slot in (("normal", 0), ("abnormal", 1)):
        ids = np.flatnonzero(meta["slot"] == slot)
        if not len(ids):
            continue
        owner = meta["owner"][ids]
        assert len(set(owner)) == len(owner) and all(images[i]["status"] == status for i in owner)
        idx = []
        for i in ids:
            opts = meta["questions"][i]["options"]
            yes = [j for j,v in enumerate(opts) if v.strip().casefold().rstrip(".") == "yes"]
            assert len(yes) == 1
            idx.append(yes[0])
        positive = pred[ids] == np.asarray(idx)[:,None]
        w = weights[:,owner].astype(float)
        den = w.sum(axis=1)
        num = w @ positive
        valid = den > 0
        for ref, arm in comparisons(names):
            a, b = positive[:,ref], positive[:,arm]
            diff = 100*(num[valid,arm]-num[valid,ref])/den[valid]
            lo, hi = ci(diff) if valid.any() else (None,None)
            out.append(dict(status=status, projection=names[arm][0], arm=names[arm][1],
                            ref_projection=names[ref][0], ref=names[ref][1], n=len(ids),
                            ref_yes=int(a.sum()), cand_yes=int(b.sum()),
                            new_yes=int((~a & b).sum()), removed_yes=int((a & ~b).sum()),
                            delta_pp=100*(b.mean()-a.mean()), lo_pp=lo, hi_pp=hi,
                            draws=int(valid.sum())))
    return out


def reduce_stratum(images, raw, indices, grouped):
    if not grouped:
        return raw[indices]
    refs = {}
    group_ids = []
    for i in indices:
        ref = images[i]["reference_sha256"]
        group_ids.append(refs.setdefault(ref, len(refs)))
    reduced = np.zeros((len(refs),) + raw.shape[1:], dtype=np.int32)
    np.add.at(reduced, group_ids, raw[indices])
    assert np.array_equal(reduced.sum(axis=0), raw[indices].sum(axis=0))
    return reduced


@dataclass
class Draws:
    macro: np.ndarray
    macro_ci: np.ndarray
    pooled: np.ndarray
    pooled_ci: np.ndarray
    n: int

    def delta(self, r, c, task, joint=False):
        point, draws = (self.pooled, self.pooled_ci) if joint else (self.macro, self.macro_ci)
        diff = point[task, c] - point[task, r]
        b = bounds(draws[:, task, c] - draws[:, task, r], self.n)
        lo, hi = b["ci95_pp"] or (None, None)
        return (float(diff) if np.isfinite(diff) else None, lo, hi, b["finite_resamples"])


def bootstrap(images, raw, repeats=2000, grouped=False):
    """Use the evaluator's stratum order, image order, sampled IDs and RNG for query draws."""
    assert raw.shape[:2] == (len(images), len(SLOTS)+len(JOINT_ENDPOINTS))
    if grouped:
        scope = {}
        for image in images:
            stratum = image["source"], image["category"]
            if scope.setdefault(image["reference_sha256"], stratum) != stratum:
                raise ValueError("a reference image crosses source/category strata")
    rng = np.random.RandomState(SEED)
    totals = {s: np.zeros(raw.shape[1:], dtype=np.int64) for s in SOURCES}
    draws = {s: np.zeros((repeats,) + raw.shape[1:], dtype=np.float64) for s in SOURCES}
    for (src, _), idx in sorted(strata_for(images).items()):
        table = reduce_stratum(images, raw, idx, grouped)
        n = len(table)
        totals[src] += table.sum(axis=0)
        # Encode multiplicities so BLAS can share the same draw over all endpoints and arms.
        selected = rng.randint(0, n, size=(repeats, n))
        freq = np.bincount((selected + (np.arange(repeats)*n)[:, None]).ravel(),
                           minlength=n*repeats).reshape(repeats, n)
        assert np.all(freq.sum(axis=1) == n)
        prod = freq.astype(np.float64) @ table.reshape(n, -1)
        draws[src] += prod.reshape((repeats,) + raw.shape[1:])
    assert np.array_equal(sum(totals.values()), raw.sum(axis=0))

    def macro(values):
        seven = np.stack([scores(v)[..., :7, :] for v in values.values()]).mean(axis=0)
        return np.concatenate((seven, seven.mean(axis=-2, keepdims=True)), axis=-2)

    def joint(values):
        a = sum(values.values())[..., len(SLOTS):, :]
        return np.divide(a[..., 1:]*100., a[..., :1],
                         out=np.full(a[..., 1:].shape, np.nan), where=a[..., :1] > 0)

    return Draws(macro(totals), macro(draws), joint(totals), joint(draws), repeats)


def same_interval(a, b):
    diff, low, high, n = a
    assert n == b["finite_resamples"]
    target = b["delta_pp"], *(b["ci95_pp"] or [None, None])
    for i, j in zip((diff, low, high), target, strict=True):
        assert (i is None and j is None) or np.isclose(i, j, atol=1e-10, rtol=0), (a, b)


def against_evaluator(result, names, draws, column):
    for method, row in result["metrics"].items():
        idx = names.index((column, method))
        official = row["fixed_denominator"]["official_source_macro"]
        target = np.array([official[t] for t in TITLES], dtype=np.float64)
        np.testing.assert_allclose(draws.macro[:, idx], target, atol=1e-10, rtol=0, equal_nan=True)
        if method != result["baseline"]:
            other = result["paired_bootstrap"]["source_macro"][method]
            ref = names.index((column, result["baseline"]))
            for j, task in enumerate(TITLES):
                same_interval(draws.delta(ref, idx, j), other[task])


def comparisons(names):
    for j, (col, method) in enumerate(names):
        if method != "full":
            refs = ["full"]
            if not method.startswith("resize-"):
                suffix = method.split("-")[-1]
                refs += ["uniform-"+suffix, "balanced-"+suffix]
                if method.startswith(("vs_fast-", "vs_mean-")):
                    refs.append("vs-"+suffix)
                # Direct paired budget contrast, within a single method and readout.
                if method.endswith("-8"):
                    refs.append(method[:-2] + "-3")
            for other in refs:
                if other != method and (col, other) in names:
                    yield names.index((col, other)), j
        if col == "all" and ("last", method) in names:
            yield names.index(("last", method)), j


def contrast_rows(names, meta, hit, raw, primary, sensitivity):
    rows = []
    task = np.maximum(0, meta["slot"]-1)
    for baseline, method in comparisons(names):
        for joint, fields in ((False, TITLES), (True, JOINT_ENDPOINTS)):
            point = primary.pooled if joint else primary.macro
            for t, label in enumerate(fields):
                if joint:
                    box = raw[:, len(SLOTS)+t]
                    valid = box[:, 0].astype(bool)
                    values = box[valid, 1:].astype(bool)
                else:
                    values = hit if label == "Average" else hit[task == t]
                shift, lo, hi, ready = primary.delta(baseline, method, t, joint)
                alt, low, high, count = sensitivity.delta(baseline, method, t, joint)
                assert (alt is None and shift is None) or np.isclose(alt, shift)
                stats = transitions(values[:, baseline], values[:, method])
                entry = dict(projection=names[method][0], arm=names[method][1],
                             ref_projection=names[baseline][0], ref=names[baseline][1],
                             weight="pooled_images" if joint else "source_macro", endpoint=label, **stats)
                if shift is not None:
                    entry.update(ref_pct=point[t, baseline], pct=point[t, method], delta_pp=shift)
                rows.append(dict(**entry, lo_pp=lo, hi_pp=hi, draws=ready, by_ref_lo_pp=low,
                                 by_ref_hi_pp=high, by_ref_draws=count))
    return rows
