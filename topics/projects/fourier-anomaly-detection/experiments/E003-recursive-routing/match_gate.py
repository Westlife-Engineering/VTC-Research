"""E003 CPU study. Separate gate prevalence and image matching on observed action readouts."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np

import paired as p
from paired import check

R01_ACTIONS = {"X_RO_2_FO", "X_OO_8_FO", "A192", "fg"}
ENDPOINTS = ("tiny_recall", "recall", "fpr")
KEYS = ("gate", "high", "low", "ref")
HASHES = ("ids_hash", "mask_hash", "visual_hash", "position_hash_full", "position_hash")
MODEL = "cc594898137f460bfe9f0759e9844b3ce807cfb5"


def design(comparisons):
    check(isinstance(comparisons, list) and comparisons, "missing comparisons")
    wanted, gates = set(), set()
    for spec in comparisons:
        check(all(isinstance(spec[k], str) and spec[k] for k in KEYS), "invalid arm")
        check(len({spec[k] for k in KEYS[:3]}) == 3 and spec["gate"] not in gates,
              "duplicate gate or ambiguous action pair")
        high = spec["branch_high"]
        check(isinstance(high, list) and high and all(type(x) is str and x for x in high)
              and len(set(high)) == len(high), "invalid branch_high")
        gates.add(spec["gate"])
        wanted.update(spec[k] for k in KEYS)
    return wanted


@dataclass(slots=True)
class Value:
    score: float
    branch: str
    action: str
    signature: tuple
    reading: tuple

    @classmethod
    def parse(cls, r):
        order, selected = r["order"], r["selected"]
        check(r["n"] == 576 and r["grid"] == [24, 24] and r["text_rows"] == 37
              and r["k"] == len(selected) == len(order) == 192
              and all(type(x) is int and 0 <= x < 576 for x in order + selected)
              and selected == sorted(set(order)), "invalid prompt or selected rows")
        check(all(isinstance(r[k], str) and len(r[k]) == 64 and int(r[k], 16) >= 0 for k in HASHES),
              "invalid signature")
        check(all(type(r[k]) in (int, float) and math.isfinite(r[k]) for k in ("yes","no","score"))
              and r["score"] == r["yes"] - r["no"], "wrong score")
        meta = r.get("meta") or {}
        branch = r.get("branch", meta.get("branch"))
        check(isinstance(branch, str) and branch and branch == meta.get("branch", branch),
              "missing or conflicting branch")
        trajectory = hashlib.sha256(struct.pack("<192H", *order)).digest()
        reading = (r["position_hash"], trajectory, r["yes"], r["no"], r["hit"], r["defect"])
        return cls(r["score"], branch, r.get("action"), tuple(r[k] for k in HASHES[:-1]), reading)


def load_values(ids, sources, comparisons):
    wanted = design(comparisons)
    data = {a: {} for a in wanted}
    owners, skipped, branches = {}, Counter(), defaultdict(Counter)
    for tag, paths in sources.items():
        for r in p.records(paths):
            sid, a = r["id"], r["arm"]
            check(sid in ids and ids[sid]["sha256"] == r["sha256"] and r["role"] == ids[sid]["role"],
                  f"wrong id, role or image {sid} {tag}")
            if a not in wanted:
                skipped[tag, a] += 1
                continue
            check(owners.setdefault(a, tag) == tag and sid not in data[a], f"multiple sources {sid} {a}")
            x = Value.parse(r)
            if a in R01_ACTIONS:
                check(tag == "R01" and x.action == a, f"wrong fixed arm {a}")
            data[a][sid] = x
            branches[a][x.branch] += 1
    check(all(len(table) == len(ids) for table in data.values()), "missing required prediction")
    for sid in ids:
        check(len({d[sid].signature for d in data.values()}) == 1, f"different visual input {sid}")
        for c in comparisons:
            gate = data[c["gate"]][sid]
            arm = c["high"] if gate.branch in c["branch_high"] else c["low"]
            source = data[arm][sid]
            check(gate.reading == source.reading and gate.score == source.score,
                  f"gate did not use designated action {sid} {c['gate']} {arm}")
            if gate.action in (c["high"], c["low"]):
                check(gate.action == arm, f"contradictory action {sid} {arm}")
    audit = dict(owners=owners, branches=dict(branches), checks=len(ids)*len(comparisons),
                 ignored=[dict(tag=t, arm=a, images=n) for (t, a), n in sorted(skipped.items())])
    return data, audit


def pools(rows):
    """Blind pools are functions of group membership alone. ID order fixes the representation."""
    by_group = p.bucket(range(len(rows)), lambda j: rows[j]["group_id"])
    by_size = p.bucket(sorted(by_group), lambda g: len(by_group[g]))
    return {m: np.array([by_group[g] for g in by_size[m]], dtype=np.int32) for m in sorted(by_size)}


def donors(by_size, rng, reps):
    """Each replicate permutes equal-size groups, then permutes members inside donor blocks."""
    n = sum(v.size for v in by_size.values())
    out = np.empty((reps, n), np.int32)
    for m, members in by_size.items():
        indices = np.arange(len(members), dtype=np.int32)
        src = rng.permuted(np.broadcast_to(indices, (reps, len(indices))), axis=1)
        chosen = members[src]
        if m > 1:
            rng.permuted(chosen, axis=2, out=chosen)
        out[:, members.ravel()] = chosen.reshape(reps, -1)
    return out


def cells(rows, by_size):
    """Two retrospective refinements. Only profile preserves the entire group composition."""
    result = defaultdict(list)
    for m, members in by_size.items():
        for group in members:
            classes = sorted(p.label(rows[i]) for i in group)
            profile = "+".join(classes)
            for i in group:
                label = p.label(rows[i])
                result["blind", m, "", ""].append(i)
                result["label", m, label, ""].append(i)
                result["profile", m, label, profile].append(i)
    return {k: np.array(idx, int) for k, idx in sorted(result.items())}


def support(rows, strata, h, gate):
    ds, prod = p.product(rows[0])
    for (policy, m, label, profile), idx in strata.items():
        g = {rows[j]["group_id"] for j in idx}
        high = int(h[idx].sum())
        yield dict(dataset=ds, product=prod, role=rows[0]["role"], gate=gate, pool=policy,
                   group_size=m, label=label, composition=profile, images=len(idx), groups=len(g),
                   high=high, low=len(idx)-high, single_group=int(len(g) == 1),
                   constant=int(high in (0, len(idx))))


def indicators(rows):
    return np.array([[r["tiny"], bool(r["label"]), not r["label"]] for r in rows], float)


def fixed(W, mask, strata, h, high, low, ref, cut):
    """Return endpoint numerators, one row for the point and each paired group draw."""
    low_call = low > cut[:, None]
    diff = (high > cut[:, None]).astype(np.int8) - low_call
    wd = W*diff
    counts = dict(n=W @ mask, ref=(W*(ref > cut[:, None])) @ mask,
                  low=(W*low_call) @ mask, high_count=W @ (mask*h[:, None]),
                  responsive=np.abs(wd) @ mask)
    counts["high"] = counts["low"] + wd @ mask
    counts["actual"] = counts["low"] + wd @ (mask*h[:, None])
    for kind in ("blind", "label", "profile"):
        counts[kind] = counts["low"].copy()
    for (kind, *_), idx in strata.items():
        # A cell absent from a draw has zero contribution and needs no imputation.
        count = W[:, idx].sum(axis=1)
        positive = W[:, idx[h[idx]]].sum(axis=1)
        q = np.divide(positive, count, where=count > 0, out=np.zeros(len(W)))
        counts[kind] += q[:, None]*(wd[:, idx] @ mask[idx])
    return counts


def permuted(mask, h, high, low, donors_a, hc, high_c, low_c, donors_c):
    """Hold the observed sample fixed, randomize gates, refit the alarm threshold each time."""
    def scores(bits, yes, no, index):
        return np.where(bits[index], yes, no)
    n = len(hc)
    rank = n-n//20-1
    original = np.where(hc, high_c, low_c)
    cut = np.partition(original, rank)[rank]
    actual = (np.where(h, high, low) > cut) @ mask
    sample = scores(hc, high_c, low_c, donors_c)
    sample.partition(rank, axis=1)
    thresholds = sample[:, rank].copy()
    del sample
    calls = scores(h, high, low, donors_a) > thresholds[:, None]
    return dict(observed=actual, shuffled=calls @ mask), dict(
        actual_cut=float(cut), calibration_ties=int(np.sum(original == cut)),
        permutation_cut_min=float(thresholds.min()), permutation_cut_max=float(thresholds.max()),
        permutation_cut_distinct=len(np.unique(thresholds)))


def diff_table(c):
    out = dict(ref=c["ref"], low=c["low"], high=c["high"], actual=c["actual"],
               high_rate=c["high_count"], action_disagreement=c["responsive"],
               actual_minus_ref=c["actual"]-c["ref"], blind_minus_ref=c["blind"]-c["ref"],
               matching=c["actual"]-c["blind"], within_class=c["actual"]-c["label"],
               class_mix=c["label"]-c["blind"], within_profile=c["actual"]-c["profile"],
               profile_mix=c["profile"]-c["blind"])
    for first, second, total in (("matching","blind_minus_ref","actual_minus_ref"),
                                 ("within_class","class_mix","matching"),
                                 ("within_profile","profile_mix","matching")):
        check(np.allclose(out[first]+out[second], out[total], rtol=0, atol=1e-9),
              "fixed-threshold identity failed")
    return out


def aggregate(parts, ds, gate, product=None):
    """Sum image counts before dividing. Keep bootstrap and randomization summaries separate."""
    total = {k: sum(x[k] for x in parts) for k in parts[0]}
    n = total["n"]
    meta = dict(dataset=ds, gate=gate)
    if product is not None:
        meta["product"] = product
    rows = []
    values = diff_table(total)
    draws = p.divide(100*(total["shuffled"]-total["observed"]), n[0])
    for j, endpoint in enumerate(ENDPOINTS):
        fixed_intervals = {k: p.interval(p.divide(100*v[:, j], n[:, j])) for k, v in values.items()}
        sample = draws[:, j]
        observed = int(total["observed"][j])
        num = int(n[0, j])
        q = np.percentile(sample, [2.5,50,97.5]).tolist() if num else [None]*3
        distribution = dict(valid=len(sample) if num else 0, mean=float(sample.mean()) if num else None,
                            p025=q[0], median=q[1], p975=q[2])
        rows.append(dict(**meta, endpoint=endpoint, images=num, groups=int(total["groups"][j]),
                         fixed=fixed_intervals, actual_alarms=observed,
                         actual_recalibrated=100*observed/num if num else None,
                         permuted_minus_actual=distribution))
    return rows, draws


def gate_inputs(data, spec, rows):
    high = np.array([data[spec["gate"]][r["id"]].branch in spec["branch_high"] for r in rows])
    scores = [np.array([data[spec[a]][r["id"]].score for r in rows], float)
              for a in ("high", "low", "ref")]
    return high, *scores


def analyze(ids, data, comparisons, stop=lambda: None):
    a, c, pa, pc = map(np.random.default_rng, np.random.SeedSequence(p.SEED).spawn(4))
    sections = p.bucket(sorted(ids.values(), key=lambda r: r["id"]), lambda r: (*p.product(r), r["role"]))
    keys = {(ds, name) for ds, name, role in sections if role == "A"}
    check(keys == {(ds, name) for ds, name, role in sections if role == "calibration"},
          "product coverage differs")
    strata, products, thresholds, rows, permutations = [], [], [], [], []
    for ds in sorted({k[0] for k in keys}):
        parts = defaultdict(list)
        for dataset, prod in sorted(keys):
            if dataset != ds:
                continue
            stop()
            ev, cal = (sections[ds, prod, r] for r in ("A", "calibration"))
            blocks, blocks_c = pools(ev), pools(cal)
            pe, pcl = donors(blocks, pa, p.REPS), donors(blocks_c, pc, p.REPS)
            w = p.weights(ev, a)[0][:p.BASE].astype(float)
            wc = p.weights(cal, c)[0][:p.BASE].copy()
            masks, st, sc = indicators(ev), cells(ev, blocks), cells(cal, blocks_c)
            groups = np.array([p.endpoint_support(ev, mask)["groups"] for mask in masks.T])
            cuts = {}
            for spec in comparisons:
                gate, ref = spec["gate"], spec["ref"]
                h, hi, lo, r = gate_inputs(data, spec, ev)
                hc, hic, loc, rc = gate_inputs(data, spec, cal)
                if ref not in cuts:
                    cuts[ref] = p.thresholds(rc, wc)
                t = cuts[ref]
                counts = fixed(w, masks, st, h, hi, lo, r, t)
                obs, detail = permuted(masks, h, hi, lo, pe, hc, hic, loc, pcl)
                counts.update(obs, groups=groups)
                parts[gate].append(counts)
                products.extend(aggregate([counts], ds, gate, prod)[0])
                thresholds.append(dict(dataset=ds, product=prod, gate=gate, ref=ref, **detail,
                                       parent_cut=p.interval(t), parent_calibration_ties=int((rc==t[0]).sum())))
                strata.extend(support(ev, st, h, gate))
                strata.extend(support(cal, sc, hc, gate))
        for gate, values in parts.items():
            combined, draws = aggregate(values, ds, gate)
            rows.extend(combined)
            for i, draw in enumerate(draws, 1):
                permutations.append(dict(dataset=ds, gate=gate, replicate=i,
                    **{name: float(x) if np.isfinite(x) else None for name, x in zip(ENDPOINTS, draw)}))
    summary = dict(split="A", seed=p.SEED, resamples=p.REPS, comparisons=comparisons,
                   rows=rows, products=products, thresholds=thresholds)
    return summary, strata, permutations


def save(directory, summary, strata, permutations, audit):
    directory.mkdir()
    p.write(directory/"summary.json", summary)
    for name, entries in (("strata.csv",strata), ("permutations.csv",permutations)):
        with (directory/name).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    audit["outputs"] = [p.digest(directory/name) for name in ("summary.json","strata.csv","permutations.csv")]
    p.write(directory/"audit.json", audit)


def main(path):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only entry")
    from study import get, info, manifest, check_stop, sha
    state = get(path)
    cfg = state["config"]
    tags = cfg["pred"]
    check(cfg["program"] == "match_gate.py" and set(cfg["samples"]) == {"A","calibration"}
          and cfg["seed"] == p.SEED and len(set(tags)) == len(tags)
          and "R01" in tags and set(tags) <= set(cfg["parents"]), "invalid study")
    comps = cfg["comparisons"]
    design(comps)
    paths = [manifest(k) for k in ("A","calibration")]
    check(all(sha(file) == state["samples"][file.stem] for file in paths), "manifest drift")
    ids = p.manifests(*paths)
    sources = {}
    for tag in tags:
        check_stop()
        root, frozen, status, files = info(tag)
        check(root.name in state["parents"] and status["receipt"] == state["receipts"][tag]
              and frozen["samples"] == state["samples"] and files
              and all(Path(f).name == "predictions.jsonl" for f in files), "invalid source")
        if tag == "R01" or "model" in frozen["config"]:
            model = frozen["config"]
            check(model["model"] == MODEL and model["size"] == 672 and model["k"] == 192
                  and model["backend"] == "sdpa" and model["dtype"] == "BF16" and not model["tf32"]
                  and model["readout"] == "all; FP32 log_softmax Yes 9454 - No 2753", "protocol drift")
        sources[tag] = files
    data, audit = load_values(ids, sources, comps)
    check(set(audit["owners"].values()) == set(tags), "unused prediction source")
    audit.update(config_hash=state["config_hash"], receipts=state["receipts"],
                 inputs={tag: [p.digest(file) for file in files] for tag, files in sources.items()},
                 samples=state["samples"], code=state["code"])
    save(Path(path).parent/"out", *analyze(ids, data, comps, check_stop), audit)
    print("verified", audit["checks"], "gate readouts;", len(comps), "gates")


if __name__ == "__main__":
    main(sys.argv[1])
