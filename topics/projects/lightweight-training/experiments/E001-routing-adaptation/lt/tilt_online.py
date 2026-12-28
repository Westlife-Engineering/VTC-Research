"""DScale10b. Compare pre-update losses on six already accepted training traces."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import sys

import numpy as np

from . import tilt_train as train, tilt_weights as design
from .exposure_audit import expect, read
from .fit_choice import save
from .locks import REAL, REVISION, ROOT, digest, disk
from .records import EXP, new, stamp
from .score_io import check, unique_keys, validate_question

PLAN = "e08c25aef2d53f12e6120f16c029de863d75dc6d6db3aff29ec3a38cf35b6d05"
SUMMARY = "dcbffb2d389adfa202e586f9468b68f33718f75a40ffa6b8f7468a676027ce2f"
PARENT_REG = {
    "m512": "3dd17f42db7cd298e898a287ecaf862e791edf78bf441f45c11853c89a5e9fbc",
    "t320": "caa202ace70d22118a23c7f09e357afc8b00d8b2ec14fb24c5f2a850ec1d76ae",
}
MODES = ("soften", "sharpen", "equal")
SEED, DRAWS = 20261228, 2000
FIRST, LAST, BATCH = 577, 672, 8
PERIODS = ((625, 672), (577, 624), (577, 672), (577, 600), (601, 624), (625, 648), (649, 672))


def anchors():
    plan = (EXP/"records/TILT-ONLINE.md").read_bytes().split(b"\n## ", 2)
    check(len(plan) >= 2 and sha256(b"\n## ".join(plan[:2])).hexdigest() == PLAN,
          "online plan changed")
    path = ROOT/"scores/dscale10-training/summary.json"
    check(path.resolve() == path and digest(path) == SUMMARY, "training summary")
    s = read(path)
    expect(s, host="gpu41", manifest=design.MANIFEST_SHA256, plan=train.PLAN)
    for name in ("tilt_train", "tilt_weights", "product_direction", "fit_training", "scale_fork"):
        key = f"lt/{name}.py"
        check(digest(EXP/key) == s["modules"][key], key)
    rows, groups, direction = design.design()
    for row in rows:
        for field in train.SINGLES:
            validate_question(row, field, row["questions"][field])
    check(len({row["questions"][f]["question_id"] for row in rows for f in train.SINGLES}) == 2304,
          "duplicate question")
    return s["reports"], rows, np.array(groups), np.array(direction)


def receipt(report, mode):
    """Use exactly the six registered training runs, without scanning other runs or loading weights."""
    equal = mode == "equal"
    arch = report["arch"]
    end = report["control" if equal else "saved"]
    run = end["run"]
    label = "DScale3-new-"+arch if equal else f"DScale10-{mode}-{arch}"
    path = ROOT/"runs"/run
    reg = EXP/"results/runs"/(run+".json")
    lock = PARENT_REG[arch] if equal else report["receipt"]["register"]
    check(path.resolve() == path and path.parent == ROOT/"runs"
          and reg.resolve() == reg and digest(reg) == lock, "registered training run")
    r = read(reg)
    expect(r, run_id=run, label=label, artifact_uri=str(path), status="passed", action="train",
           split=[design.PANEL], dataset_revision=REAL, model_revision=REVISION)
    expect(r["acceptance"], complete=True, stream=report["stream"], model_hash=end["model"])
    evidence, = r["evidence"]
    index = path/"evidence.json"
    expect(evidence, uri=str(index), sha256=digest(index))
    files = read(index)
    expect(files["step-00672.pt"], sha256=end["file"])
    names = ("config.json", "fork.json", "updates.jsonl", "inputs.jsonl.gz", "candidates.jsonl.gz")
    for name in names:
        check((path/name).resolve() == path/name and digest(path/name) == files[name]["sha256"], name)
    c = read(path/"config.json")
    expect(c, action="train", arch=arch, label=label, panels=[design.PANEL], seed=42,
           k=64, ref_k=[16], fields=list(train.SINGLES), lr=1e-4, objects_per_step=BATCH,
           routes=train.ft.ROUTES, manifests={str(train.MANIFEST):design.MANIFEST_SHA256})
    fork = read(path/"fork.json")
    if equal:
        expect(files["step-00576.pt"], sha256=report["prefix"]["file"])
    else:
        expect(report, first_change=FIRST, steps=96, label=label, mode=mode)
        expect(c, parents=[report["prefix"]["run"]], tilt_mode=mode,
               tilt_weights_sha256=design.WEIGHT_SHA256[mode])
        expect(fork, parent=report["control"]["run"], initial_step=576,
               checkpoint=report["prefix"]["file"], initial=report["prefix"]["model"])
    proof = dict(run=run, label=label, register=lock, evidence=evidence["sha256"],
                 files={k:files[k] for k in names}, command=r["command"])
    return path, fork["token_ids"], proof


def reconcile(ce, w, updates, equal):
    expected = np.arange(FIRST, LAST+1)
    check([u["step"] for u in updates] == expected.tolist(), "update sequence")
    check(ce.shape == (len(expected)*BATCH, 3) and np.isfinite(ce).all() and (ce >= 0).all(),
          "training CE")
    mean = ce.mean(axis=1)
    errors = {}
    for name, data in (("ce", mean), ("objective", w*mean)):
        if equal and name == "objective":
            continue
        logged = np.array([u[name] for u in updates])
        errors[name] = float(np.max(np.abs(data.reshape(-1, BATCH).mean(axis=1)-logged)))
        check(errors[name] < 1e-6, "step "+name)
    return errors


def trace(report, mode, rows, w):
    path, ids, proof = receipt(report, mode)
    equal = mode == "equal"
    skip = 1536 if equal else 0
    ce, hashes = [], []
    for j, (row, pair) in enumerate(zip(rows, train.pairs(path, skip), strict=True)):
        event, menu = pair
        item = train.ft.presentation(row, 1536+j, 0, train.ft.ROUTES[j % 3])
        check(menu == train.sf.candidate_record(item, row, ids), "options or labels")
        if not equal:
            check(event.pop("weight") == w[j], "weight")
        key, losses = train.ft.observed(event, item, FIRST-1+j//BATCH)
        hashes.append([key, menu])
        ce.append(losses)
    updates = [json.loads(line, object_pairs_hook=unique_keys)
               for line in (path/"updates.jsonl").read_bytes().splitlines()[skip//BATCH:]]
    ce = np.array(ce)
    proof["trace"] = design.content(hashes)
    proof["max_abs_step_error"] = reconcile(ce, w, updates, equal)
    if not equal:
        for name in ("ce", "objective"):
            check(abs(np.mean([u[name] for u in updates])-report["mean_"+name]) < 1e-12,
                  "accepted mean "+name)
    return ce, proof


def paired(arch, reports, rows, a):
    values, proofs = [], []
    base = reports["DScale10-soften-"+arch]
    for mode, slope in zip(MODES, (.75, -.75, 0), strict=True):
        r = base if mode == "equal" else reports[f"DScale10-{mode}-{arch}"]
        expect(r, arch=arch, control=base["control"], prefix=base["prefix"], stream=base["stream"])
        w = 1.+slope*a
        if mode != "equal":
            check(design.content(w.tolist()) == design.WEIGHT_SHA256[mode], "weight design")
        ce, proof = trace(r, mode, rows, w)
        values.append(ce)
        proofs.append(proof)
    check(all(np.array_equal(x[:BATCH], values[0][:BATCH]) for x in values), "initial CE drift")
    return np.array(values), proofs


def decomposition(ce, a):
    """Rows are S, J, U. Columns in the four-cell table are trajectory then scoring weight."""
    s, j, u = ce
    check(s.shape == j.shape == u.shape == a.shape and np.isin(a, [-1, 0, 1]).all(), "loss axes")
    ws, wj = 1+.75*a, 1-.75*a
    weight = (ws-wj)*(s+j)/2
    trajectory = (ws+wj)*(s-j)/2
    gap = s*ws-j*wj
    check(np.allclose(weight+trajectory, gap, atol=1e-13, rtol=1e-13)
          and np.array_equal(trajectory, s-j), "symmetric decomposition")
    return dict(SS=s*ws, SJ=s*wj, JS=j*ws, JJ=j*wj, S=s, J=j, U=u, SU=s-u, JU=j-u,
                gap=gap, W=weight, D=trajectory, abs_D=np.abs(trajectory))


def probability(ce, visible):
    """Recover P(Yes | {Yes,No}); support rounded zero CE and very large CE."""
    check(visible.dtype == bool and ce.shape == (3, len(visible)) and np.isfinite(ce).all()
          and (ce >= 0).all(), "binary losses")
    return np.where(visible, np.exp(-ce), -np.expm1(-ce))


def history(a, products, batch=BATCH):
    """Exclude every member of the current batch from both history indicators."""
    changed = (a != 0).reshape(-1, batch).any(axis=1)
    previous = np.repeat(np.r_[-1, changed[:-1].astype(int)], batch)
    seen = set()
    prior = []
    for i in range(0, len(products), batch):
        part = slice(i, i+batch)
        prior.extend(p in seen for p in products[part])
        seen.update(products[part][a[part] != 0])
    neutral = a == 0
    return dict(neutral=neutral, all=np.ones_like(neutral), changed=~neutral,
                batch_neutral=~np.repeat(changed, batch),
                neutral_prev_changed=neutral & (previous == 1),
                neutral_prev_neutral=neutral & (previous == 0),
                neutral_prior_product=neutral & np.array(prior),
                neutral_no_prior_product=neutral & ~np.array(prior))


def cluster(x, mask, products, draws):
    """Rows of x are quantities on the same items. Draw 0 is the unresampled cohort."""
    values = np.column_stack((np.ones(mask.sum()), x[:, mask].T))
    totals = np.zeros((draws.shape[1], values.shape[1]))
    np.add.at(totals, products[mask], values)
    picked = totals[totals[:, 0] > 0]
    reps = draws @ totals
    reps = reps[reps[:, 0] > 0]
    return reps[:, 1:]/reps[:, :1], picked[:, 1:]/picked[:, :1]


def interval(reps, supported):
    if supported and len(reps) > 1:
        return np.quantile(reps[1:], [.025, .975])
    return None, None


def losses(arch, ce, a, products, draws, steps):
    out = []
    for lo, hi in PERIODS:
        window = (steps >= lo) & (steps <= hi)
        for field, val in zip(("mean", *train.SINGLES), (ce.mean(2), *ce.transpose(2, 0, 1)), strict=True):
            stats = decomposition(val, a)
            for scope, mask in (("all", window), ("neutral", window & (a == 0)),
                                ("S_up", window & (a == 1)), ("S_down", window & (a == -1))):
                check(mask.any(), "missing weight stratum")
                reps, per = cluster(np.array([stats[k] for k in ("W", "D")]), mask, products, draws)
                row = dict(arch=arch, first=lo, last=hi, field=field, scope=scope, n=mask.sum(),
                           products=len(per), batches=len(np.unique(steps[mask])),
                           **{k:v[mask].mean() for k, v in stats.items()}, valid=len(reps)-1)
                for i, key in enumerate(("W", "D")):
                    row[key+"_lo"], row[key+"_hi"] = interval(reps[:, i], len(per) > 1)
                    row[key+"_full"] = stats[key][mask].sum()/len(a)
                out.append(row)
    return out


def shift(yes, mask, products, draws, steps):
    reps, equal = cluster(yes, mask, products, draws)
    deltas = reps[:, [0, 0, 1]]-reps[:, [1, 2, 2]]
    row = dict(n=mask.sum(), products=len(equal), batches=len(np.unique(steps[mask])),
               valid=max(len(reps)-1, 0))
    for i, key in enumerate(("S", "J", "U")):
        row[key] = reps[0, i] if len(reps) else None
    for i, key in enumerate(("SJ", "SU", "JU")):
        row[key] = deltas[0, i] if len(reps) else None
        row[key+"_lo"], row[key+"_hi"] = interval(deltas[:, i], len(equal) > 1)
    row["product_mean_SJ"] = np.mean(equal[:, 0]-equal[:, 1]) if len(equal) else None
    row["products_S_gt_J"] = int(np.sum(equal[:, 0] > equal[:, 1]))
    row["products_S_lt_J"] = int(np.sum(equal[:, 0] < equal[:, 1]))
    return row


def matched(yes, mask, high, products, draws, steps):
    """Within each draw, retain only steps supporting both groups. Each retained step counts once."""
    overlap = np.intersect1d(steps[mask & high], steps[mask & ~high])
    row = dict(batches=len(overlap))
    n_products = draws.shape[1]
    counts, shifts = [], []
    for label, group in (("H", high), ("L", ~high)):
        take = mask & group & np.isin(steps, overlap)
        row[label+"_n"] = take.sum()
        row[label+"_products"] = len(np.unique(products[take]))
        idx = products[take]*len(overlap) + np.searchsorted(overlap, steps[take])

        def by_step(weights):
            table = np.bincount(idx, weights, minlength=n_products*len(overlap))
            return draws @ table.reshape(n_products, len(overlap))

        count = by_step(None)
        counts.append(count)
        means = [by_step(values[take])/np.maximum(count, 1) for values in yes]
        shifts.append([means[0]-means[1], means[0]-means[2], means[1]-means[2]])
    good = (counts[0] > 0) & (counts[1] > 0)
    n = good.sum(axis=1)
    row["valid"] = int((n[1:] > 0).sum())
    support = min(row["H_products"], row["L_products"]) > 1
    for i, key in enumerate(("SJ", "SU", "JU")):
        values = np.sum((shifts[1][i]-shifts[0][i])*good, axis=1)
        diff = values[n > 0]/n[n > 0]
        row[key] = diff[0] if len(diff) else None
        row[key+"_lo"], row[key+"_hi"] = interval(diff, support)
    return row


def visibility(arch, ce, a, groups, state, products, draws, steps):
    positive = state == "visible"
    yes = 100*probability(ce[:, :, 0], positive)
    scopes = history(a, products)
    states = dict(visible=positive, negative=~positive, normal=state == "normal",
                  invisible=state == "invisible", pooled=np.ones_like(positive))
    cells, pairs = [], []
    for lo, hi in PERIODS:
        window = (steps >= lo) & (steps <= hi)
        for scope, selection in scopes.items():
            if hi-lo == 23 and scope not in ("neutral", "all"):
                continue
            for name, stratum in states.items():
                keep = window & selection & stratum
                key = dict(arch=arch, first=lo, last=hi, scope=scope, state=name)
                for group in ("H", "L"):
                    z = shift(yes, keep & (groups == group), products, draws, steps)
                    cells.append(dict(**key, group=group, **z))
                if name != "pooled":
                    z = matched(yes, keep, groups == "H", products, draws, steps)
                    pairs.append(dict(**key, **z))
    return cells, pairs


def compact(table, rows):
    """Keep the main contrasts in git. Full precision and all strata stay on the analysis host."""
    result = []
    for row in rows:
        full = (row["first"], row["last"]) == (FIRST, LAST)
        late = (row["first"], row["last"]) == (625, LAST)
        main = row["scope"] in ("neutral", "all")
        if table == "tilt_online_loss":
            keep = full or (row["field"] == "mean" and row["scope"] == "all")
        elif table == "tilt_online_yes":
            keep = (late or main) and row["state"] != "pooled"
        else:
            keep = main
        if keep:
            result.append({k:f"{v:.8f}" if isinstance(v, (float, np.floating)) else v
                           for k, v in row.items()})
    return result


def report(out):
    check(socket.gethostname() == "gpu41" and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
          and os.sched_getaffinity(0) == {18, 19}, "CPU-only analysis")
    check(out.resolve() == out and out.parent == ROOT/"scores"
          and out.name.startswith("dscale10b-online-") and not out.exists(), "new analysis directory")
    disk()
    reports, rows, groups, a = anchors()
    names, first, products = np.unique([r["category"] for r in rows], return_index=True, return_inverse=True)
    check(len(names) == 24 and np.array_equal(groups[first][products], groups), "product assignment")
    state = np.array([r["visibility"] for r in rows])
    steps = FIRST+np.arange(len(rows))//BATCH
    by_group = design.pd.weights(groups[first] == "H", draws=DRAWS, seed=SEED)
    draws = by_group["H"]+by_group["L"]
    proofs, obj, shifts, pairs = [], [], [], []
    for arch in PARENT_REG:
        ce, proof = paired(arch, reports, rows, a)
        proofs.extend(proof)
        obj.extend(losses(arch, ce, a, products, draws, steps))
        cells, matches = visibility(arch, ce, a, groups, state, products, draws, steps)
        shifts.extend(cells)
        pairs.extend(matches)
    check(len({p["trace"] for p in proofs}) == 1 and len({p["run"] for p in proofs}) == 6, "paired traces")
    out.mkdir()
    for name, rows in (("tilt_online_loss", obj), ("tilt_online_yes", shifts), ("tilt_online_pairs", pairs)):
        save(out, name+".full", rows)
        save(out, name, compact(name, rows))
    new(out/"summary.json", dict(at=stamp(), host=socket.gethostname(), affinity=sorted(os.sched_getaffinity(0)),
                                 args=sys.argv, python=sys.version, numpy=np.__version__, seed=SEED, draws=DRAWS,
                                 model=REVISION, dataset=REAL, training=SUMMARY, manifest=design.MANIFEST_SHA256,
                                 inputs=proofs, plan=PLAN, source=digest(__file__),
                                 tests=digest(EXP/"tests/test_tilt_online.py"),
                                 outputs={p.name:digest(p) for p in out.iterdir()}))
    print(out, digest(out/"summary.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    report(parser.parse_args().out)
