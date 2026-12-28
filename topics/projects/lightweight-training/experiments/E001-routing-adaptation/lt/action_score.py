"""B5 frozen counterfactuals. Read plans before labels, learn on route, replay on dev1/dev2."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from .budget_curve import FIELDS, LOCK, RIDGE, SEED, SIZES, _csv, _read, _sha, _write
from .score_compare import compare
from .score_io import check, load_manifest, load_predictions, read_jsonl

BASE, STOP, STOP_REPEAT, WIDE = "action_base", "action_stop", "action_stop_repeat", "wide"
NEAR, SECOND, EDGE = TRIO = ("action_near", "action_second", "action_edge")
PAIR = TRIO[:2]
RANDOM = "action_random"
REPEATS = tuple(a+"_repeat" for a in TRIO)
BATCHES = ((BASE, STOP, STOP_REPEAT, WIDE), (*TRIO, RANDOM), (*REPEATS, "action_second_random"))
ARMS = sum(BATCHES, ())
K = {a: (64 if a == BASE else 67 if a in (STOP, STOP_REPEAT) else 70) for a in ARMS}
FEATURES = ("first", "second", "ratio", "valid", "second_distance", "high_fraction",
            "near", "edge_strength", "edge_deviation", "edge_distance", "edge_equals_second")


def _features(plans):
    x = np.asarray([[p["features"][f] for f in FEATURES] for p in plans], dtype=np.float64)
    check(x.shape == (len(plans), len(FEATURES)) and len(x) > 0 and np.isfinite(x).all(), "invalid plan")
    for p in plans:
        cells = p["cells"]
        check(all(p["available"][a] and 0 <= cells[a] < 64 for a in ("primary", "near", "second", "edge")),
              "missing B5 candidate")
        y, col = divmod(cells["primary"], 8)
        distances = {a: max(abs(c//8-y), abs(c%8-col)) for a, c in cells.items()}
        check(distances["near"] == 1 and distances["second"] > 1 and distances["edge"] > 1
              and p["features"]["second_distance"] == distances["second"]
              and p["features"]["edge_distance"] == distances["edge"]
              and p["features"]["edge_equals_second"] == (cells["second"] == cells["edge"]),
              "invalid B5 geometry")
    return x


def fit(plans, loss, *, panel, manifest_sha256):
    """Ridge on candidate CE(near) - CE(second). Include training-only fixed policies."""
    check(panel == "route" and manifest_sha256 == LOCK["route"], "B5 training split only")
    x = _features(plans)
    ce = np.asarray([loss[a] for a in TRIO], dtype=np.float64)
    check(ce.shape == (3, len(x), 3) and np.isfinite(ce).all() and ce.min() >= 0, "invalid training CE")
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-9] = 1
    z = (x-center)/scale
    y = ce[0] - ce[1]
    b = y.mean(0)
    w = np.linalg.solve(z.T @ z + len(x)*RIDGE*np.eye(z.shape[1]), z.T @ (y-b))
    valid = [p["features"]["ratio"] for p in plans if p["features"]["valid"]]
    model = dict(features=list(FEATURES), fields=list(FIELDS), center=center.tolist(), scale=scale.tolist(),
                 intercept=b.tolist(), coef=w.tolist(), penalty=RIDGE, train_sha256=manifest_sha256,
                 ratio_cut=float(np.median(valid)) if valid else 1.)
    for label, options in (("pair", PAIR), ("trio", TRIO)):
        avg = ce[:len(options)].mean(1)
        model[label+"_fixed"] = options[int(avg.mean(1).argmin())]
        model[label+"_field"] = [options[j] for j in avg.argmin(0)]
    return model


def predict(model, plans):
    """No logits, prompts, labels or batch statistics. Output actions in vis/type/loc order."""
    check(model["features"] == list(FEATURES) and model["fields"] == list(FIELDS), "wrong B5 model")
    x = _features(plans)
    z = (x-model["center"])/model["scale"]
    gains = (z[:, :, None]*np.asarray(model["coef"])[None]).sum(1) + model["intercept"]
    check(np.isfinite(gains).all(), "invalid predictions")
    high = [p["features"]["valid"] and p["features"]["ratio"] > model["ratio_cut"] for p in plans]
    chosen = dict(image=np.where(gains.mean(1) > 0, SECOND, NEAR)[:, None],
                  image_field=np.where(gains > 0, SECOND, NEAR),
                  ratio=np.where(high, SECOND, NEAR)[:, None])
    for name in ("pair_fixed", "pair_field", "trio_fixed", "trio_field"):
        chosen[name] = np.asarray(model[name])
    return gains, {name: np.broadcast_to(a, gains.shape) for name, a in chosen.items()}


def choose_one(model, plan, field=None):
    """Single deployment decision. Missing/unknown field falls back to the shared image policy."""
    _, decisions = predict(model, [plan])
    if field in FIELDS:
        return str(decisions["image_field"][0, FIELDS.index(field)])
    return str(decisions["image"][0, 0])


def controls(choices):
    """Auxiliary replays keep either the decisions or their histogram fixed."""
    rng = np.random.default_rng(SEED)
    out = {}
    for name in ("image", "image_field", "ratio"):
        a = choices[name]
        out[name+"_shuffle"] = a[rng.permutation(len(a))]
        out[name+"_repeat"] = np.char.add(a, "_repeat")
    out["field_shift"] = np.roll(choices["image_field"], 1, axis=1)
    return out


def oracles(loss, hits):
    """Separate hindsight ceilings for the real pair, full trio, repeats, and optional stop."""
    out = {}
    for label, arms in (("pair", PAIR), ("trio", TRIO), ("repeats", REPEATS), ("upto70", (STOP, *TRIO))):
        for metric, data in (("ce", loss), ("first", hits)):
            value = np.stack([data[a] for a in arms], axis=-1).astype(float)
            if metric == "ce":
                value *= -1
            shared = np.asarray(arms)[value.sum(1).argmax(1)]
            # Stable order chooses stop in a tie. An identical second/edge has no extra gain.
            out[f"oracle_{label}_image_{metric}"] = np.repeat(shared[:, None], 3, axis=1)
            out[f"oracle_{label}_question_{metric}"] = np.asarray(arms)[value.argmax(2)]
    return out


def _runs(paths, root, files):
    n = sum(SIZES.values())
    expected = {str(root/"manifests"/f"{p}.jsonl"): h for p, h in LOCK.items()}
    runs, identities = {}, []
    for d in paths:
        c = _read(d/"config.json", files)
        result = _read(d/"result.json", files)
        status = _read(d/"exit.json", files)
        check(status["status"] == "passed" and result["complete"] and result["processed"] == n
              and result["predictions"] == 12*n and result["layouts"] == 4*n, "incomplete B5 worker")
        batch = tuple(c["routes"])
        check(batch in BATCHES and batch not in runs, "unexpected or duplicate B5 arm group")
        counts = c.get("route_k", {a: c["k"] for a in batch})
        check(counts == {a: K[a] for a in batch} and c["action"] == "eval" and c["panels"] == list(LOCK)
              and c["manifests"] == expected and c["fields"] == list(FIELDS)
              and c.get("micro_eval", 3) == 3 and c["side"] == 448 and c["taps"] == [16]
              and c["slots"] == [0] and c["ref_k"] == [16] and c["start"] == 0
              and c["stop"] is None and c["stride"] == 1 and not c.get("mass_base"), "wrong B5 protocol")
        check(c["adapter"] in ("m512", "e1_map") and c["arch"] == "m512"
              and c.get("feature") == (None if c["adapter"] == "m512" else "map")
              and c.get("control", "aligned") == "aligned", "wrong Adapter")
        identity = {key: c[key] for key in ("adapter", "init_sha256", "source_hash", "model_revision",
                    "dataset_revision", "env_hash", "seed", "precision", "attention")}
        # The worker reads the serialized manifest mapping. The dispatcher
        # sorts nested keys without changing the declared logical panels.
        identity.update(weights=result["weights"], math_lm=c.get("math_lm", False),
                        layout_order=[Path(p).stem for p in c["manifests"]])
        identities.append(identity)
        runs[batch] = d
        if (d/"evidence.json").exists():
            evidence = _read(d/"evidence.json", files)
            for name in ("layouts.jsonl.gz", *(f"panel-{p}.jsonl" for p in LOCK)):
                check(_sha(d/name) == evidence[name]["sha256"], "changed B5 evidence")
    check(len(runs) == 3 and all(v == identities[0] for v in identities), "mixed runs or weights")
    return {b: runs[b] for b in BATCHES}, identities[0]


def _expected(cells, name):
    action = name.removeprefix("action_").removesuffix("_repeat")
    opened = [] if action == "base" else [cells["primary"]]
    if action not in ("base", "stop"):
        opened.append(cells[action])
    repeated = opened[-1] if name.endswith("_repeat") else None
    layout = []
    for cell in range(64):
        start = cell//8*32 + cell%8*2
        g = [start, start+1, start+16, start+17]
        if cell in opened:
            layout.extend((j, g if cell == repeated else [j]) for j in g)
        else:
            layout.append((start, g))
    idx, sources = zip(*sorted(layout), strict=True)
    return list(idx), list(sources), opened, repeated


def _plan(group, adapter):
    """Verify common image, candidates, actual expansion and repeated-mean controls."""
    plan = group[BASE]["slots"][-1]["meta"]["plan"]
    ref = group[BASE]["slots"][0]
    check(len(ref["idx"]) == 16, "wrong support cost")
    aliases = {}
    for name, log in group.items():
        check(len(log["slots"]) == 2 and ref == log["slots"][0] and len(log["positions"]) == 3,
              "support or question count changed")
        slot = log["slots"][-1]
        meta = slot["meta"]
        idx = slot["idx"]
        check(meta["name"] == name and len(idx) == meta["k"] == K[name] and idx == sorted(set(idx))
              and 0 <= min(idx) and max(idx) < 256, "wrong B5 coordinates or cost")
        if name == WIDE:
            check(slot["sources"] == [[j] for j in idx], "wrong wide sources")
            continue
        check(meta["field"] == "wide" and meta["plan"] == plan, "plan mismatch")
        expect = _expected(plan["cells"], name)
        check((idx, slot["sources"], meta["opened"], meta["repeated"]) == expect, "wrong B5 layout")
        scalar = meta["selected_wide"]
        check(len(scalar) == K[name] and np.isfinite(scalar).all(), "invalid scalar")
        if adapter == "e1_map":
            check(bool(slot.get("extra_sha256")), "missing map")
        if name.endswith("_repeat"):
            orig = group[name.removesuffix("_repeat")]
            source = orig["slots"][-1]
            check(log["positions"] == orig["positions"] and scalar == source["meta"]["selected_wide"]
                  and slot.get("extra_sha256") == source.get("extra_sha256"), "unmatched repeat control")
        elif name not in (BASE, STOP):
            signature = (slot["feature_sha256"], slot.get("extra_sha256"), log["positions"], scalar)
            check(aliases.setdefault(meta["opened"][-1], signature) == signature, "alias feature mismatch")
    return plan


def _plans(runs, adapter, root, files, layout_order):
    """Stream all twelve layouts in lockstep. Only view IDs are used from these manifests."""
    panels = {}
    with ExitStack() as stack:
        streams = {}
        for batch, d in runs.items():
            path = d/"layouts.jsonl.gz"
            files.append(dict(path=str(path), sha256=_sha(path)))
            streams[batch] = stack.enter_context(gzip.open(path, "rt"))
        offset = 0
        check(len(layout_order)==len(LOCK) and set(layout_order)==set(LOCK), "manifest order")
        for panel in layout_order:
            sha=LOCK[panel]
            ids = [r["view_id"] for r in read_jsonl(root/"manifests"/f"{panel}.jsonl", files)]
            check(files[-1]["sha256"] == sha and len(ids) == SIZES[panel], "changed panel")
            plans = []
            for i, vid in enumerate(ids, start=offset):
                group = {}
                for batch, stream in streams.items():
                    for j, name in enumerate(batch):
                        entry = json.loads(next(stream))
                        check((entry["id"], entry["view_id"], entry["route"]) == (4*i+j, vid, name),
                              "layout identity or order mismatch")
                        group[name] = entry
                plans.append(_plan(group, adapter))
            panels[panel] = (ids, plans, offset)
            offset += len(ids)
        check(all(next(stream, None) is None for stream in streams.values()), "extra layouts")
    return {p:panels[p] for p in LOCK}


def _read_panel(panel, panel_info, runs, adapter, root, files, out):
    ids, plans, offset = panel_info
    rows, questions, meta = load_manifest(root/"manifests"/f"{panel}.jsonl", FIELDS, files, shot=1)
    check(files[-1]["sha256"] == LOCK[panel] and meta["groups"] == SIZES[panel]
          and meta["role"] == ("train" if panel == "route" else "design")
          and [r["view_id"] for r in rows] == ids and len(questions) == len(rows)*3, "panel identity")
    qids = [r["questions"][f]["question_id"] for r in rows for f in FIELDS]
    base_lengths, raw, loss, hits, audits = {}, {}, {}, {}, []
    with (out/f"{panel}.curve.jsonl").open("x") as stream:
        for batch, d in runs.items():
            arms = load_predictions([d/f"panel-{panel}.jsonl"], questions, files)
            check(set(arms) == {(adapter, a) for a in batch}, "wrong group of arms")
            for j, a in enumerate(batch):
                arm = raw[a] = arms[adapter, a]
                check(list(arm) == qids, "question order mismatch")
                loss[a] = np.empty((len(ids), 3))
                hits[a] = np.empty((len(ids), 3), dtype=bool)
                conflicts = 0
                for i, qid in enumerate(qids):
                    row, f, q = questions[qid]
                    p = arm[qid]
                    check(p["run_id"] == d.name and p["object_id"] == row["object_id"]
                          and p["kq"] == K[a] and p["kr"] == [16] and p["kextra"] == 0
                          and p["option_order"] == [q["option_ids"][l] for l in q["letters"]]
                          and p["layout_id"] == (offset+i//3)*4+j and p["length"] > K[a]+16
                          and p["length"]-K[a] == base_lengths.setdefault(qid, p["length"]-K[a]),
                          f"wrong B5 prediction metadata {qid}")
                    v = np.asarray(p["logits"], dtype=np.float64)
                    diff = v - v.max()
                    ce = float(np.log(np.exp(diff).sum()) - diff[q["target"]])
                    if p["pred"] in q["letters"] and v[q["letters"].index(p["pred"])] < v.max():
                        conflicts += 1
                    correct = p["pred"] == q["answer"]
                    loss[a][i//3, i%3] = ce
                    hits[a][i//3, i%3] = correct
                    stream.write(json.dumps(dict(question_id=qid, action=a, field=f, kq=K[a], kr=16,
                                                 length=p["length"], pred=p["pred"], correct=correct,
                                                 ce=ce), allow_nan=False) + "\n")
                audits.append(dict(panel=panel, adapter=adapter, route=a, run_id=d.name, ordered=True,
                                   greedy_conflicts=conflicts, kq=K[a]))
    check(not any(a["greedy_conflicts"] for a in audits), "greedy conflicts")
    for i, plan in enumerate(plans):
        if plan["features"]["edge_equals_second"]:
            for qid in qids[3*i:3*i+3]:
                for suffix in ("", "_repeat"):
                    x, y = raw[SECOND+suffix][qid], raw[EDGE+suffix][qid]
                    check((x["pred"], x["logits"]) == (y["pred"], y["logits"]), "alias prediction mismatch")
    return rows, questions, qids, raw, loss, hits, audits


def _take(values, choices):
    check(set(choices.flat) <= set(values), "unknown replay action")
    out = np.empty_like(next(iter(values.values())))
    for name in np.unique(choices):
        mask = choices == name
        out[mask] = values[name][mask]
    return out


def _summary(panel, name, choices, loss, hits):
    freq = Counter(choices.flat)
    ce, correct = _take(loss, choices), _take(hits, choices)
    return dict(panel=panel, policy=name, kq_mean=sum(K[a]*v for a, v in freq.items())/choices.size, kr=16,
                ce=float(ce.mean()), first=float(correct.mean()), joint=float(correct.all(1).mean()),
                **{f"ce_{f}": float(ce[:, i].mean()) for i, f in enumerate(FIELDS)},
                **{f: float(correct[:, i].mean()) for i, f in enumerate(FIELDS)},
                **{"requests_"+a: freq[a] for a in ARMS})


def _permutations(panel, policies, loss, hits, draws=1000):
    """Keep the joint request histogram across fields when shifting image decisions."""
    results = []
    rng = np.random.default_rng(SEED)
    for name in ("image", "image_field", "ratio"):
        choose_second = policies[name] == SECOND
        shuffle = np.stack([rng.permutation(choose_second) for _ in range(draws)])
        for metric, values in (("ce", loss), ("first", hits)):
            observed = np.where(choose_second, values[SECOND], values[NEAR]).mean()
            null = np.where(shuffle, values[SECOND], values[NEAR]).mean((1, 2))
            lo, hi = np.percentile(null, [2.5, 97.5])
            results.append(dict(panel=panel, policy=name, metric=metric, observed=observed,
                                shuffled_mean=null.mean(), shuffled_lo=lo, shuffled_hi=hi, draws=draws))
    return results


def _contrasts(adapter):
    pairs = [(BASE, STOP), (STOP_REPEAT, STOP), (NEAR, SECOND), (NEAR, EDGE),
             ("action_second_random", SECOND)]
    for a in TRIO:
        pairs.extend([(STOP, a), (WIDE, a), (RANDOM, a), (a+"_repeat", a)])
    for p in ("image", "image_field", "ratio"):
        pairs.extend([(p+"_shuffle", p), (p+"_repeat", p), ("pair_fixed", p), ("pair_field", p)])
    pairs.extend([("image", "image_field"), ("field_shift", "image_field"), ("ratio", "image"),
                  ("trio_fixed", "trio_field"), ("trio_fixed", "image_field")])
    for arm in ("pair", "trio", "repeats", "upto70"):
        for metric in ("ce", "first"):
            a = f"oracle_{arm}_image_{metric}"
            b = f"oracle_{arm}_question_{metric}"
            if arm in ("pair", "trio"):
                pairs.extend([(arm+"_fixed", a), (arm+"_field", b)])
            pairs.append((a, b))
    return [(left+"_to_"+right, adapter+"/"+left, adapter+"/"+right) for left, right in pairs]


def _paired_ce(panel, pairs, losses):
    rows = []
    for name, left, right in pairs:
        before, after = losses[left.split("/")[1]], losses[right.split("/")[1]]
        for index, f in enumerate((*FIELDS, "mean")):
            delta = (before-after).mean(1) if f == "mean" else before[:, index]-after[:, index]
            rows.append(dict(panel=panel, pair=name, field=f, n=len(delta), gain=delta.mean(),
                             improved=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                             tied=int((delta == 0).sum())))
    return rows


def run(paths, out):
    from .locks import ROOT
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only scorer")
    files = []
    runs, identity = _runs(paths, ROOT, files)
    adapter = identity["adapter"]
    out.mkdir(parents=True, exist_ok=False)
    panels = _plans(runs, adapter, ROOT, files, identity["layout_order"])
    train = _read_panel("route", panels["route"], runs, adapter, ROOT, files, out)
    seen = {r["group_id"] for r in train[0]}
    loss, hits, audits = train[-3:]
    model = fit(panels["route"][1], loss, panel="route", manifest_sha256=LOCK["route"])
    _write(out/"model.json", dict(**model, identity=identity))
    # Freeze both decision files before scoring any development answers.
    fixed = {}
    for panel in ("dev1", "dev2"):
        _, plans, _ = panels[panel]
        gains, choices = predict(model, plans)
        fixed[panel] = {**choices, **controls(choices)}
        _write(out/f"{panel}.decisions.json", dict(model_sha256=_sha(out/"model.json"),
               manifest_sha256=LOCK[panel], gains=gains.tolist(),
               choices={k: v.tolist() for k, v in fixed[panel].items()}))
    curves, null, paired = [], [], []
    pairs = _contrasts(adapter)
    for panel, info in panels.items():
        if panel == "route":
            rows, questions, qids, raw, loss, hits, _ = train
        else:
            rows, questions, qids, raw, loss, hits, arms = _read_panel(
                panel, info, runs, adapter, ROOT, files, out)
            seen.update(r["group_id"] for r in rows)
            audits.extend(arms)
            null.extend(_permutations(panel, fixed[panel], loss, hits))
        choices = {a: np.full((len(rows), 3), a) for a in ARMS}
        choices.update(fixed.get(panel, {}))
        choices.update(oracles(loss, hits))
        replay = {}
        for name, actions in choices.items():
            curves.append(_summary(panel, name, actions, loss, hits))
            replay[adapter, name] = {qid: raw[a][qid] for qid, a in zip(qids, actions.flat, strict=True)}
        if panel != "route":
            reports, meta = compare(rows, questions, replay, pairs, [], 2000, SEED)
            paired.extend(_paired_ce(panel, pairs, {p: _take(loss, a) for p, a in choices.items()}))
            for name, records in reports.items():
                if records:
                    _csv(out/f"{panel}.{name}.csv", records)
            audits.extend(dict(panel=panel, **a) for a in meta["arms"] if a["route"] not in ARMS)
    check(len(seen) == sum(SIZES.values()), "cross-panel group overlap")
    _csv(out/"policy.csv", curves)
    _csv(out/"permutations.csv", null)
    _csv(out/"paired_ce.csv", paired)
    outputs = {p.name: _sha(p) for p in sorted(out.iterdir())}
    info = dict(panel=dict(groups=len(seen), train=SIZES["route"], design=len(seen)-SIZES["route"]),
                arms=audits, outputs=outputs, files=files, identity=identity, seed=SEED, bootstrap=2000,
                aliases={p: sum(plan["features"]["edge_equals_second"] for plan in data[1])
                         for p, data in panels.items()},
                command=[sys.executable, "-m", "lt.action_score", "--runs", *map(str, paths), "--out", str(out)])
    _write(out/"summary.json", info)
    print(json.dumps(dict(adapter=adapter, groups=len(seen), pair_fixed=model["pair_fixed"],
                          trio_fixed=model["trio_fixed"], ratio=model["ratio_cut"], out=str(out))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, nargs=3, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.runs, args.out)
