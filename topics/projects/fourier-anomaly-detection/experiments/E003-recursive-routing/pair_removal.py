"""D58. Exhaustive pairs of middle-layer donor removals with D54 single-drop witnesses."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from functools import lru_cache
import os
from pathlib import Path
import sys

import numpy as np

import drop_reference as dr
from control import R, digest, get, sha
from runio import product
from study import check_stop, info, manifest, path_for
from tables import output, render


PARENTS = [*dr.PARENTS, "D54"]
OUTPUTS = ["pairs.csv", "summary.csv", "summary.json", "audit.json"]
BLOCK = 96
EVENTS = ("gate", "alarm", "fixed", "search")


def config():
    base = dr.config()
    return dict(base, name="D58", decision="records/D58.md", program="pair_removal.py",
                parents=PARENTS, outputs=OUTPUTS, reserve_bytes=500_000_000,
                code=[*base["code"], "drop_reference.py", "test_pair_removal.py", "PAIR_REMOVAL.md"])


@lru_cache(maxsize=8)
def pairs(n):
    assert 4 <= n <= 32
    result = np.stack(np.triu_indices(n, 1), axis=1)
    result.flags.writeable = False
    return result


def pair_blocks(full, d, omit=None, audit=False, block=BLOCK):
    """Emit exact maps [block, 4, 576] without replicating the corner array over pairs."""
    n = len(d)
    assert type(block) is int and block > 0
    ids = pairs(n)
    one, _ = dr.remove(full, d, (0, 1), omit=omit)
    # Two arbitrary but distinct minimizers in succession. Ties with a third
    # minimizer cause no change. The source may be a read-only mapped array.
    tmp = d.reshape(n, -1).copy()
    corner = np.arange(tmp.shape[1])
    first = tmp.argmin(0)
    tmp[first, corner] = np.inf
    second = tmp.argmin(0)
    tmp[second, corner] = np.inf
    third = tmp.min(0)
    assert np.isfinite(third).all() and (first != second).all()
    a, b = np.minimum(first, second), np.maximum(first, second)
    slot = a*(2*n-a-1)//2 + b-a-1
    assert np.array_equal(ids[slot, 0], a) and np.array_equal(ids[slot, 1], b)
    for start in range(0, len(ids), block):
        part = slice(start, min(len(ids), start+block))
        left, right = ids[part].T
        raw = np.maximum(one[left], one[right])
        assert raw.flags.c_contiguous
        include = (slot >= start) & (slot < part.stop)
        where = (slot[include]-start, 576 + corner[include]//4)
        np.maximum.at(raw.reshape(len(raw), -1), where, third[include])
        if omit is not None:
            for own, other in ((left, right), (right, left)):
                mask = own == omit
                assert np.array_equal(raw[mask], one[other[mask]])
        if audit:
            for pair, x in zip(ids[part], raw, strict=True):
                excluded = {int(pair[0]), int(pair[1]), omit}
                keep = [j for j in range(n) if j not in excluded]
                assert len(keep) == n-2-int(omit is not None and omit not in pair)
                assert np.array_equal(x[1:], dr.q.pool(d, keep)) and np.array_equal(x[0], full[0])
        yield part, raw


def train(normal, taps):
    """One product at a time. Preserve all n LOO queries and the original merger."""
    n = len(normal)
    assert normal.shape == (n, 4, 576) and len(taps) == 3
    assert all(t.shape == (n, n, 2304) for t in taps)
    values = np.empty((len(pairs(n)), n, 4, 576), dtype=np.float32)
    for i, x in enumerate(normal):
        d = np.stack([t[i] for t in taps], axis=1).reshape(n, 3, 576, 4)
        for part, raw in pair_blocks(x, d, omit=i, audit=i == 0):
            values[part, i] = raw
    assert np.all(values[:, :, 0] == normal[:, 0])
    fits = [dr.ref.estimate(x) for x in values]
    return (fits, dr.stack_fits(fits)), dict(
        count=len(fits), maps=dr.gate.sha_array(values),
        fits=digest([dr.ref.as_list(f) for f in fits]))


def prepare(checks):
    results, audit = {}, {}
    stamps = get(path_for("D09", "out/summary.json"))["products"]
    for key, proof in checks.items():
        check_stop()
        folder = R / "bank" / key
        assert sha(folder/"normal.npy") == proof["normal"] == stamps[key]["normal"]
        normal = np.load(folder/"normal.npy", allow_pickle=False)
        taps = []
        for layer in dr.maps.TAPS:
            path = path_for("D09", f"out/{key}/tap{layer}.npy")
            assert sha(path) == stamps[key]["taps"][str(layer)]["sha"]
            taps.append(np.load(path, allow_pickle=False))
        results[key], audit[key] = train(normal, taps)
    return results, audit


def query(sim, anchor, fitted, single_risks, audit=False):
    """Compute both (refitted) and search (original fit) for all donor pairs."""
    fits, stack = fitted
    n = len(sim)
    ids = pairs(n)
    assert len(fits) == len(ids) and single_risks.shape == (4, n)
    full = dr.maps.expand(sim)
    d = (np.float32(1)-np.clip(sim[:, 576:], -1., 1.)).reshape(n, 3, 576, 4)
    result = np.empty((2, len(ids)), dtype=float)
    # A joint deletion cannot decrease any raw distance relative to either
    # matching single deletion. Only the fixed-fit risk inherits that order.
    lower = single_risks[1, ids].max(1)
    for part, fields in pair_blocks(full, d, audit=audit):
        selected = {k: (x[part], y[part]) for k, (x, y) in stack.items()}
        values = fields.astype(float)
        result[0, part], _ = dr.risk(values, selected)
        result[1, part], _ = dr.risk(values, anchor)
        if audit:
            for i, x in enumerate(fields, part.start):
                for j, fit in enumerate((fits[i], anchor)):
                    branch, _, signals = dr.ref.route(x, fit)
                    assert result[j, i] == signals["PKB0131"]
                    assert (branch == "H") == (result[j, i] >= dr.CUT)
    assert np.all(result[1] + dr.EPS >= lower)
    reverse = (lower >= dr.CUT) & (result[1] < dr.CUT)
    assert (np.abs(result[1, reverse]-dr.CUT) <= dr.EPS).all()
    return result


def transitions(original, one, two, mask):
    """Per-image event table and whole-stratum single-drop silence, on one binary endpoint."""
    ids = pairs(len(one))
    assert two.shape == (len(ids), len(original)) and one.shape[1] == len(original)
    assert original.dtype == one.dtype == two.dtype == mask.dtype == np.bool_
    base = original[mask]
    single = one[:, mask] != base
    changed = two[:, mask] != base
    left, right = single[ids[:, 0]], single[ids[:, 1]]
    any_single = left | right
    new = changed & ~any_single
    cancel = ~changed & any_single
    counts = dict(left=left.sum(1), right=right.sum(1), changed=changed.sum(1),
                  up=(changed & ~base).sum(1), down=(changed & base).sum(1),
                  synergy=new.sum(1), cancelled=cancel.sum(1), both_back=(cancel & left & right).sum(1))
    assert np.array_equal(counts["changed"], counts["up"]+counts["down"])
    assert np.array_equal(counts["changed"], any_single.sum(1)+counts["synergy"]-counts["cancelled"])
    return counts, new


def decisions(samples, risks, actions, pair_risks):
    """Observed parent, all n single removals and all distinct double removals."""
    masks, truth = dr.masks(samples)
    masks["combined"] = np.ones(len(samples), dtype=bool)
    n = risks.shape[1]
    assert risks.shape == (4, n, len(samples)) and pair_risks.shape == (2, len(pairs(n)), len(samples))
    assert actions.shape == (2, len(samples)) and np.isfinite(actions).all()
    assert np.isfinite(risks).all() and np.isfinite(pair_risks).all()
    assert (risks[0] == risks[0, 0]).all()
    actual = np.concatenate((risks[0, :1], risks[3], pair_risks[0]))
    fixed_fit = np.concatenate((risks[0, :1], risks[1], pair_risks[1]))
    high = actual >= dr.CUT
    scores = np.where(high, actions[1], actions[0])
    th = dr.thresholds(scores[:, masks["calibration"]])
    assert th[0] == dr.paired.thresholds(scores[0, masks["calibration"]],
                                       np.ones((1, int(masks["calibration"].sum())), dtype=int))[0]
    events = dict(gate=high, alarm=scores > th[:, None], fixed=scores > th[0], search=fixed_fit >= dr.CUT)
    assert np.array_equal(events["alarm"][0], events["fixed"][0])
    return events, scores, th, masks, truth, actual, fixed_fit


def analyze(samples, risks, actions, pair_risks, different):
    events, scores, cuts, masks, y, actual, fixed_fit = decisions(samples, risks, actions, pair_risks)
    n = risks.shape[1]
    two = slice(1+n, None)
    single = slice(1, 1+n)
    base = events["alarm"][0]
    gate = events["gate"][two] != events["gate"][0]
    alarm = events["alarm"][two] != base
    fixed = events["fixed"][two] != base
    score_changed = scores[two] != scores[0]
    assert not (score_changed & ~gate).any()
    groups = {}
    for name, mask in masks.items():
        def count(x):
            return x[:, mask].sum(1)
        values = dict(threshold=cuts[two], threshold_moved=(cuts[two] != cuts[0]).astype(int),
                      score_changed=count(score_changed), set_changed=count(gate & different),
                      ties=count(scores[two] == cuts[two, None]), parent_ties=count(scores[two] == cuts[0]),
                      threshold_only=count(alarm & ~fixed), threshold_reversed=count(~alarm & fixed),
                      unchanged_gate_flips=count(alarm & ~gate), unchanged_score_flips=count(alarm & ~score_changed),
                      gate_near=count(np.abs(actual[two]-dr.CUT) <= dr.EPS),
                      search_near=count(np.abs(fixed_fit[two]-dr.CUT) <= dr.EPS))
        for event, flags in events.items():
            stats, new = transitions(flags[0], flags[single], flags[two], mask)
            if event in ("alarm", "fixed"):
                good = flags[two] == y
                changed = flags[two] != base
                stats.update(rescued=count(changed & good), lost=count(changed & ~good),
                             synergy_rescued=(new & good[:, mask]).sum(1),
                             synergy_lost=(new & ~good[:, mask]).sum(1))
                assert np.array_equal(stats["changed"], stats["rescued"]+stats["lost"])
                assert np.array_equal(stats["synergy"], stats["synergy_rescued"]+stats["synergy_lost"])
            values.update({event+"_"+k: v for k, v in stats.items()})
        assert np.array_equal(values["alarm_changed"], values["fixed_changed"]+
                              values["threshold_only"]-values["threshold_reversed"])
        assert (values["unchanged_gate_flips"] <= values["unchanged_score_flips"]).all()
        assert (values["unchanged_score_flips"] <= values["threshold_only"]).all()
        assert (values["search_down"] <= values["search_near"]).all()
        groups[name] = dict(images=int(mask.sum()),
                            groups=len({s["group_id"] for s, ok in zip(samples, mask) if ok}),
                            parent_threshold=float(cuts[0]), parent_high=int(events["gate"][0, mask].sum()),
                            parent_alarms=int(base[mask].sum()), values=values)
    for event in EVENTS:
        for key in ("left", "right", "changed", "synergy", "cancelled"):
            field = event+"_"+key
            assert np.array_equal(groups["combined"]["values"][field],
                                  groups["A"]["values"][field]+groups["calibration"]["values"][field])
    return groups


def pair_rows(key, n, groups):
    dataset, prod = key.split("/", 1)
    for name, data in groups.items():
        for i, (a, b) in enumerate(pairs(n)):
            row = dict(dataset=dataset, product=prod, size=name, references=n, left=int(a), right=int(b),
                       images=data["images"], groups=data["groups"])
            for field in ("parent_threshold", "parent_high", "parent_alarms"):
                row[field] = data[field] if data["images"] else None
            for field, x in data["values"].items():
                row[field] = x[i].item() if data["images"] else None
            yield row


def summarize(key, n, groups):
    dataset, prod = key.split("/", 1)
    total = len(pairs(n))
    for size, g in groups.items():
        for event in EVENTS:
            v = g["values"]
            data = {k.removeprefix(event+"_"): x for k, x in v.items() if k.startswith(event+"_")}
            changed, extra, back = data["changed"], data["synergy"], data["cancelled"]
            quiet = (data["left"] == 0) & (data["right"] == 0)
            assert np.array_equal(extra[quiet], changed[quiet])
            assert (back[quiet] == 0).all()
            nonzero = changed > 0
            # Every donor occurs exactly n-1 times among unordered pairs.
            quiet_count, remainder = divmod(int((data["left"] == 0).sum() + (data["right"] == 0).sum()), n-1)
            assert not remainder and quiet.sum() == quiet_count*(quiet_count-1)//2
            fields = dict(single_zero=quiet_count, both_single_zero=int(quiet.sum()),
                          zero_then_changed=int((quiet & nonzero).sum()),
                          zero_then_zero=int((quiet & ~nonzero).sum()),
                          pair_zero=int((~nonzero).sum()), pair_changed=int(nonzero.sum()),
                          changed_then_zero=int((~quiet & ~nonzero).sum()),
                          any_synergy=int((extra > 0).sum()), any_cancelled=int((back > 0).sum()),
                          any_both_back=int((data["both_back"] > 0).sum()),
                          max_flips=int(changed.max()), max_synergy=int(extra.max()),
                          max_cancelled=int(back.max()), flips=int(changed.sum()),
                          synergy=int(extra.sum()), cancelled=int(back.sum()),
                          both_back=int(data["both_back"].sum()),
                          up=int(data["up"].sum()), down=int(data["down"].sum()))
            if event in ("alarm", "fixed"):
                for k in ("lost", "rescued", "synergy_lost", "synergy_rescued"):
                    fields[k] = int(data[k].sum())
                net = data["up"] - data["down"]
                fields.update(max_abs_net=int(np.abs(net).max()), min_net=int(net.min()), max_net=int(net.max()))
            if event == "alarm":
                for k in ("threshold_only", "threshold_reversed", "unchanged_gate_flips",
                          "unchanged_score_flips", "threshold_moved"):
                    fields[k] = int(v[k].sum())
            if not g["images"]:
                fields = dict.fromkeys(fields)
            yield dict(dataset=dataset, product=prod, size=size, event=event, images=g["images"],
                       references=n, pairs=total, eligible=total if g["images"] else 0, **fields)


def aggregate(records):
    """Combine within-product pair counts, keeping original image denominators."""
    groups = defaultdict(list)
    for r in records:
        for dataset in (r["dataset"], "ALL"):
            groups[dataset, r["size"], r["event"]].append(r)
    for (dataset, size, event), group in sorted(groups.items()):
        out = dict(dataset=dataset, product="ALL", size=size, event=event)
        for k in group[0]:
            if k in out:
                continue
            values = [r[k] for r in group if r[k] is not None]
            op = max if k.startswith("max_") else min if k.startswith("min_") else sum
            out[k] = op(values) if values else None
        yield out


def verify_single(rows, expected):
    """Compare all four D54 modes including exact alarm cutoffs and missing subgroups."""
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "product", "donor", "size", "mode"))
        witness = expected.pop(key)
        assert set(witness) == set(row)
        for k, value in row.items():
            if k in ("threshold", "parent_threshold") and value is not None:
                value = repr(value)
            assert witness[k] == str(render(value)), (key, k)


def registry(state):
    cfg = config()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert all(state["config"][k] == v for k, v in cfg.items() if k not in ("code", "reserve_bytes"))
    assert set(cfg["code"]) <= set(state["config"]["code"])
    runs = {t: info(t) for t in PARENTS}
    assert [r[0].name for r in runs.values()] == state["parents"]
    assert {tag: r[2]["receipt"] for tag, r in runs.items()} == state["receipts"]
    old = runs["D54"][1]
    assert old["config"]["program"] == "drop_reference.py" and old["config"]["parents"] == dr.PARENTS
    assert old["config"]["pred"] == cfg["pred"] and old["parents"] == state["parents"][:-1]
    assert old["receipts"] == {k: state["receipts"][k] for k in dr.PARENTS}
    assert old["samples"] == state["samples"] == {r: sha(manifest(r)) for r in cfg["samples"]}
    assert runs["D09"][1]["samples"] == {"support": state["samples"]["support"]}
    assert runs["Q09"][1]["samples"] == state["samples"]
    for name in ("drop_reference.py", "binary_inputs.py", "paired.py", "reference_gate.py", "tables.py"):
        assert old["code"][name] == state["code"][name]
    previous = get(path_for("D54", "out/summary.json"))
    assert previous["modes"] == list(dr.MODES) and previous["parent"] == dr.q.PARENT
    assert previous["high_cut"] == dr.CUT and previous["epsilon"] == dr.EPS
    expected = {}
    with path_for("D54", "out/effects.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["dataset"], row["product"], int(row["donor"]), row["size"], row["mode"])
            assert key not in expected
            expected[key] = row
    assert len(expected) == 844*4*6
    return runs, previous, expected


def main(path):
    state = get(path)
    runs, previous, expected = registry(state)
    records = defaultdict(list)
    paired_flags = defaultdict(list)
    seen = Counter()
    with dr.maps.Evidence("Q09") as evidence:
        models, checks = dr.prepare(evidence.index, runs["D09"][1])
        assert checks == previous["products"]
        pair_fits, stamps = prepare(checks)
        assert sum(x["count"] for x in stamps.values()) == 12962
        for i, (item, group, gates) in enumerate(dr.bi.sources(state), 1):
            if i % 100 == 0:
                print(i, flush=True)
                check_stop()
            key = product(item)
            role = item["role"]
            audit = not seen[key, role]
            sim = evidence.read(item, full=True)["maxima"]
            model = models[key][1]
            original = dr.query(item, group, gates, evidence.index[item["id"]], sim, model, audit)
            records[key].append(original)
            paired_flags[key].append(query(sim, model[0]["p"], pair_fits[key], original[1], audit))
            seen[key, role] += 1
    assert set(records) == set(models) and sum(seen.values()) == 12221 and len(seen) == 54
    folder = path.parent/"out"
    folder.mkdir()
    summaries, parents = [], []
    writer = None
    count = 0
    with (folder/"pairs.csv").open("x", newline="") as f:
        for key, (ids, _, support) in models.items():
            check_stop()
            assert seen[key, "A"] and seen[key, "calibration"]
            data = records.pop(key)
            _, effects = dr.summarize(key, ids, data, support)
            verify_single(effects, expected)
            parents.extend(x for x in effects if x["mode"] == "parent" and x["donor"] == 0)
            items, risks, actions, differs, _ = zip(*data, strict=True)
            groups = analyze(items, np.stack(risks, axis=-1), np.asarray(actions, float).T,
                             np.stack(paired_flags.pop(key), axis=-1), np.asarray(differs))
            summaries.extend(summarize(key, len(ids), groups))
            for row in pair_rows(key, len(ids), groups):
                if writer is None:
                    writer = csv.DictWriter(f, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                count += 1
    assert count == 12962*7 and not expected and not paired_flags
    assert dr.baseline(parents) == previous["baseline"]
    totals = list(aggregate(summaries))
    output(folder, "summary", [*summaries, *totals])
    all_groups = {r["size"]+"_"+r["event"]: r for r in totals if r["dataset"] == "ALL"}
    assert all_groups["A_gate"]["single_zero"] == 543
    assert all_groups["combined_gate"]["single_zero"] == 111
    assert all_groups["A_alarm"]["single_zero"] == 722
    dr.paired.write(folder/"summary.json", dict(parent=dr.q.PARENT, methods=["both", "search"],
                    references=844, images=12221, pairs=12962, block=BLOCK, single_checks=844*4*6,
                    probes_per_pair=dict(support=1, A=1, calibration=1), products=stamps,
                    high_cut=dr.CUT, epsilon=dr.EPS, totals=all_groups, new_forwards=0))
    dr.paired.write(folder/"audit.json", dict(inputs=state["receipts"], samples=state["samples"],
                    outputs={p.name: sha(p) for p in folder.iterdir()}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
