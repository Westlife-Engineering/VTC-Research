"""DScale8b. CPU replay of accepted training snapshots on A6b's fixed warm cohort."""
import argparse
import ast
import csv
import gzip
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import fit_movement as fm, fit_training as fit, rate_scale_fork as rs
from . import scale_account, scale_fork as sf
from .host import Adapter, tensor_hash
from .learn import model_hash
from .locks import REAL, REVISION, ROOT, digest, disk
from .records import EXP, REGISTER, RUNS, new
from .score_io import check, unique_keys

SCORES = ROOT / "scores"
PREREG = SCORES / "dscale8b-prereg/RATE-SCALE-MOTION.md"
PLAN = "e278694b09e0c70ebe02a472d32d0a20a75714fd2a20b2070d5c1b8a623a3e97"
QUERY = "acd1add5d9ae0c1042a651f8b3f66c8eae718d35ae172c487e2307e30d8c86bf"
BASE = SCORES / "dscale3-select-20261228T083421Z-gpu41-d9a4e6ae-99ad-4583-be10-d8eb74d4111c"
BASE_LOCK = "a9c8b65bbb091bd8aa055b7c48bcd6a62145b0ee81ed930e149911943b129830"
STEPS = (576, 672)
MODES = ("new", "replay")


def adapter(path):
    node, = (n for n in ast.parse(path.read_text()).body if getattr(n, "name", None) == "Adapter")
    return ast.dump(node)


def registered(run, arch, lr, evidence, complete):
    """Only access a run listed in a signed-off training chain, via its registration."""
    path = REGISTER / (run + ".json")
    d = RUNS / run
    check(d.parent == RUNS and d.resolve() == d and path.resolve() == path, "run ID")
    reg = fit.read(path)
    fit.expect(reg, action="train", run_id=run, status="passed" if complete else "incomplete",
               artifact_uri=str(d), environment=fit.ENV, model_revision=REVISION, dataset_revision=REAL)
    fit.expect(reg["evidence"][0], uri=str(d/"evidence.json"), sha256=evidence)
    check(digest(d/"evidence.json") == evidence, "training evidence")
    files = fit.read(d/"evidence.json")
    check(files["config.json"]["sha256"] == digest(d/"config.json") == reg["config_hash"], "config")
    c = fit.read(d/"config.json")
    fit.expect(c, arch=arch, lr=lr, seed=42, label=reg["label"], k=64, ref_k=[16], side=448,
               action="train", routes=fit.ROUTES, source_hash=reg["working_tree_hash"])
    src = Path(c["source_dir"])
    check(digest(src/"sha256.json") == c["source_hash"] and
          digest(src/"lt/host.py") == fit.read(src/"sha256.json")["lt/host.py"] and
          adapter(src/"lt/host.py") == adapter(EXP/"lt/host.py"), "Adapter implementation")
    return dict(run=run, register=digest(path), evidence=evidence, config=reg["config_hash"],
                source=c["source_hash"], files={k:v["sha256"] for k, v in files.items()
                                             if k.startswith("step-") or k == "inputs.jsonl.gz"})


def training(path, sha, study, archs, traces):
    check(path.resolve() == path and path.parent.parent == SCORES and path.name == "branches.json"
          and digest(path) == sha, "training ledger")
    ledger = fit.read(path)
    data = {}
    for arch in archs:
        lr = fit.LR if study == 3 else rs.RATES[arch]
        run, lock = (sf.st if study == 3 else rs).ORIGINAL[arch]
        parent = registered(run, arch, lr, lock, True)
        pair = dict(lr=lr, parent=parent, study=study, arch=arch)
        for mode in MODES:
            name = f"DScale{study}-{mode}-{arch}"
            panel = f"scale_{mode}_2304"
            branch = ledger[name]
            fit.expect(branch["summary"], label=name, panel=panel, arch=arch, steps=288, lr=lr,
                       full_steps=672, measured_changes=288, full_nonzero_lr=672, schedule="constant")
            ev = branch["evidence"]
            fit.expect(ev, manifest=rs.SUFFIX[panel])
            p = ev["prefix"]
            fit.expect(p, parent=run, evidence_sha256=lock, step=384,
                       checkpoint=parent["files"]["step-00384.pt"])
            origin = dict(run=run, file=p["checkpoint"], model=p["weights"])
            check(pair.setdefault("origin", origin) == origin, "unequal fork")
            for t in (384, *STEPS):
                trace = ev["prefixes"][str(t)]["input_trace"]
                key = f"{mode if t > 384 else 'common'}-{t}"
                check(traces.setdefault(key, trace) == trace, "input trace")
            updates = []
            saves = {}
            for seg in ev["segments"]:
                info = registered(seg["run"], arch, lr, seg["evidence"], seg["last"] == 672)
                fit.expect(info, register=seg["register"], config=seg["config"])
                updates.extend(scale_account.read_steps(seg))
                for step in STEPS:
                    if seg["first"] <= step <= seg["last"]:
                        point = ev["checkpoints"][str(step)]
                        fit.expect(point, run=seg["run"], candidate=True,
                                   file=info["files"][f"step-{step:05d}.pt"])
                        saves[step] = point
            check([u["step"] for u in updates] == list(range(385, 673))
                  and all(u["lr"] == lr and math.isfinite(u["update_norm"]) and u["update_norm"] > 0
                          for u in updates) and set(saves) == set(STEPS), "update coverage")
            pair[mode] = {t:dict(**saves[t], length=math.fsum(u["update_norm"] for u in updates[:t-384]))
                          for t in STEPS}
        data[arch] = pair
    return list(data.values())


def memberships(rows, replay):
    """Match actual replay order, including the original view, support and route."""
    order = {r["group_id"]:i for i, r in enumerate(replay)}
    check(len(order) == len(replay), "replay duplicate")
    seen_at = []
    for i, row in enumerate(rows):
        j = order.get(row["group_id"])
        if j is not None:
            check(row == replay[j] and i%3 == j%3, "changed replay view or route")
        seen_at.append(384+j//8+1 if j is not None else None)
    return seen_at


def inputs(pairs):
    # Compare full manifest rows before the 1-shot presentation slices the support.
    prefix = sf.manifest(ROOT/"manifests"/(sf.PREFIX+".jsonl"), fit.LOCKS[sf.PREFIX], 3072)
    warm = sf.manifest(ROOT/"manifests/warm.jsonl", fit.LOCKS["warm"], 768)
    check(warm == prefix[:len(warm)], "warm prefix")
    rows = prefix[:fm.N]
    x, objects, cache = fm.cohort(rows, dict(runs=[pairs[0]["parent"]]))
    check(tensor_hash(x) == QUERY, "A6b inputs")
    fm.grouped(objects)
    for pair in pairs:
        p = pair["parent"]
        path = RUNS/p["run"]/"inputs.jsonl.gz"
        check(digest(path) == p["files"][path.name], "training input log")
        with gzip.open(path, "rt") as f:
            for i, (obj, row) in enumerate(zip(objects, rows, strict=True)):
                event = json.loads(next(f), object_pairs_hook=unique_keys)
                fit.observed(event, fit.presentation(row, i, 0, obj["route"]), i//8)
                check([v["feature_sha256"] for v in event["slots"]] ==
                      [obj["reference"], obj["query"]], "unequal parent input")
    panels = {m:sf.manifest(ROOT/"manifests"/(m+".jsonl"), h, 2304) for m, h in rs.SUFFIX.items()}
    replay = panels["scale_replay_2304"]
    fresh = panels["scale_new_2304"]
    check(not {r["group_id"] for r in prefix} & {r["group_id"] for r in fresh}
          and sf.alignment(replay) == sf.alignment(fresh) == sf.ALIGNMENT, "suffix match")
    seen_at = memberships(prefix, replay)
    check(sum(t is not None for t in seen_at) == len(replay), "replay not from original training")
    for obj, row, step in zip(objects, rows, seen_at[:fm.N], strict=True):
        obj.update(product=row["category"], visibility=row["visibility"], replay_step=step)
    return x, objects, cache


def output(x, arch, point, step):
    path = RUNS/point["run"]/f"step-{step:05d}.pt"
    check(path.resolve() == path and digest(path) == point["file"], "snapshot")
    state = torch.load(path, map_location="cpu", weights_only=False)
    fit.expect(state, arch=arch, step=step)
    model = Adapter(arch).eval().requires_grad_(False)
    model.load_state_dict(state["weights"], strict=True)
    del state
    check(model_hash(model) == point["model"], "model weights")
    _, y = fm.forward(model, x)
    point["output_sha256"] = tensor_hash(y)
    return y, model.state_dict()


def cosine(dot, a2, b2):
    if a2 == 0 or b2 == 0:
        return None
    value = dot/math.sqrt(a2*b2)
    check(abs(value) <= 1+1e-10, "cosine")
    return min(1., max(-1., value))


def dot(a, b):
    check(a.shape == b.shape, "shape mismatch")
    return math.fsum(float((x.double()*y.double()).sum()) for x, y in
                     zip(a.split(8), b.split(8), strict=True)) / (len(a)*a.shape[1])


def product_sensitivity(stats, products):
    """Post hoc. Recenter on each retained sample, weighting images equally."""
    products = np.asarray(products)
    labels = np.unique(products)
    check(len(products) == len(stats["energy"]) and len(labels) > 1, "product labels")
    fractions = []
    for product in labels:
        keep = products != product
        g = stats["mean"][keep].mean(0)
        total = stats["energy"][keep].mean()
        check(total > 0, "undefined shared fraction")
        fractions.append(float(g @ g)/total)
    return dict(products=len(labels), omit_min_shared=min(fractions), omit_max_shared=max(fractions),
                omit_majorities=sum(v > .5 for v in fractions))


def movement(y, start, x, base, products=None):
    # The three orthogonal components use ONE grand mean over all 192 images.
    delta = y.double()-start
    stats = fm.per_image(delta, base)
    part = fm.summarize(stats, base, np.arange(len(base)))
    avg = stats["mean"]
    centered = np.square(avg-avg.mean(0)).sum(1) + stats["within"]
    check(math.isclose(centered.mean(), part["between"]+part["within"], abs_tol=1e-14),
          "centered energy")
    row = {k:part[k] for k in ("relative", "energy", "shared_fraction", "between_fraction",
                                "within_fraction")}
    row.update(centered=math.sqrt(centered.mean()/base.mean()),
               delta_cos_x=cosine(dot(delta, x), part["energy"], base.mean()))
    if products is not None:
        row.update(product_sensitivity(stats, products))
    return row, stats["relative"], np.sqrt(centered/base)


def strata(raw, centered, seen):
    check(len(raw) == len(centered) == len(seen), "stratum alignment")
    result = {}
    for name, idx in (("seen", seen), ("unseen", ~seen)):
        result[name+"_n"] = int(idx.sum())
        for key, data in (("raw", raw), ("centered", centered)):
            result[name+"_"+key] = data[idx].mean() if idx.any() else None
    return result


def measure(pair, x, objects, arms, gaps, details):
    arch = pair["arch"]
    key = dict(study=pair["study"], arch=arch, lr=pair["lr"])
    base = fm.energy(x)
    origin, params = output(x, arch, pair["origin"], 384)
    parent_cos = cosine(dot(origin, x), fm.energy(origin).mean(), base.mean())
    for t in STEPS:
        print("replaying", key, t, flush=True)
        ys, energy = {}, []
        seen = np.array([o["replay_step"] is not None and o["replay_step"] <= t for o in objects])
        for mode in MODES:
            point = pair[mode][t]
            y, w = output(x, arch, point, t)
            net = math.hypot(*(float((w[k].double()-v).norm()) for k, v in params.items()))
            check(math.isclose(net, point["norm"]) and 0 < net <= point["length"], "net displacement")
            ys[mode] = y
            motion, _, _ = movement(y, origin, x, base)
            energy.append(motion["energy"])
            arms.append(dict(**key, step=t, mode=mode, **motion, parent_cos_x=parent_cos,
                             output_cos_x=cosine(dot(y, x), fm.energy(y).mean(), base.mean()),
                             update_length=point["length"], net=net))
        gap, raw, centered = movement(ys["new"], ys["replay"], x, base,
                                      [o["product"] for o in objects])
        # Polarization identity for motions sharing the same starting output.
        angle = cosine((sum(energy)-gap["energy"])/2, *energy)
        gaps.append(dict(**key, step=t, **gap, motion_cos=angle, **strata(raw, centered, seen)))
        print("new-replay", gap, "cos", angle, "seen", int(seen.sum()), flush=True)
        for i in range(len(objects)):
            details.append(dict(**key, step=t, index=i, seen=int(seen[i]), raw=raw[i], centered=centered[i]))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branches", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not out.exists()
          and out.parent == SCORES and out.resolve() == out and out.name.startswith("dscale8b-"),
          "new CPU score directory")
    disk()
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    check(digest(PREREG) == PLAN and digest(ROOT/"provenance/model.json") == fit.HOST
          and digest(ROOT/"provenance/pip.freeze") == fit.ENV, "experiment locks")
    traces = {}
    pairs = training(args.branches, args.sha256, 8, rs.ARCHES, traces)
    check(digest(BASE/"summary.json") == BASE_LOCK, "DScale3 ledger reference")
    old = fit.read(BASE/"summary.json")["outputs"]["branches.json"]
    pairs.extend(training(BASE/"branches.json", old, 3, ("m512", "t320"), traces))
    x, objects, cache = inputs(pairs)
    arms, gaps, details = [], [], []
    for pair in pairs:
        measure(pair, x, objects, arms, gaps, details)
    check((len(arms), len(gaps), len(details)) == (24, 12, 12*fm.N), "coverage")
    out.mkdir()
    outputs = {}
    for name, rows in (("motion", arms), ("gaps", gaps), ("objects", details)):
        path = out/(name+".csv")
        with path.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        outputs[path.name] = digest(path)
    scripts = {p:digest(EXP/"lt"/p) for p in (
        "rate_scale_motion.py", "fit_movement.py", "fit_training.py", "scale_fork.py",
        "rate_scale_fork.py", "scale_account.py", "learn.py", "host.py", "routes.py")}
    new(out/"summary.json", dict(argv=sys.argv, plan=PLAN, scripts=scripts, model=REVISION, dataset=REAL,
        dscale3=str(BASE/"branches.json"), dscale3_sha256=old, torch=str(torch.__version__),
        threads=torch.get_num_threads(), env=fit.ENV, panels={**rs.SUFFIX,
        **{k:fit.LOCKS[k] for k in ("warm",sf.PREFIX)}}, pairs=pairs, input_traces=traces,
        cache=cache, query_sha256=QUERY, objects=objects, outputs=outputs))
    print(out, digest(out/"summary.json"))


if __name__ == "__main__":
    main()
