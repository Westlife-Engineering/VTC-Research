"""A6b: frozen Adapter replay on a fixed training prefix. No host, dev data or GPU."""
import argparse
import csv
import gzip
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import fit_training as audit
from .host import Adapter, freeze_key, tensor_hash
from .locks import ROOT, digest
from .records import EXP, RUNS, new
from .routes import _means
from .score_io import check

N = 192
PREFIX = (0, 24, 48, 96)
LATE = (192, 288, 384)


def verified_runs(preflight):
    check(digest(EXP/"configs/a6-train.json") == audit.A6, "A6 config")
    check(digest(ROOT/"provenance/model.json") == audit.HOST and
          digest(ROOT/"provenance/pip.freeze") == audit.ENV, "host/environment receipt")
    panels = audit.training()
    names = audit.cases(preflight)
    reports = {}
    for label, d in zip(names, audit.registered(names), strict=True):
        print("verifying", label, flush=True)
        reports[label], _, _ = audit.inspect_run(d, label, *names[label], panels)
    audit.compare(reports)
    return panels["warm"][:N], reports


def cached(view, image_hash, files):
    key = freeze_key(448, view, image_hash, [16])
    ident = sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    path = ROOT/"cache/vision-448"/(ident+".pt")
    data = torch.load(path, map_location="cpu", weights_only=True)
    check(data["id"] == ident and data["key"] == key, "cache key")
    z = data["data"]["z"]
    check(tuple(data["data"]["hw"]) == (16, 16) and z.shape == (256, 3584)
          and z.dtype == torch.bfloat16 and torch.isfinite(z).all(), "cached grid")
    h = digest(path)
    check(files.setdefault(ident, h) == h, "cache changed")
    return z


def rebuild(z, slot):
    # Use the groups actually chosen during training, including the original row order.
    route = slot["meta"]["name"]
    if route == "pool":
        result = _means(z, slot["sources"])
    else:
        check(route in ("global", "div"), "unknown training route")
        result = z[slot["idx"]]
    check(tensor_hash(result) == slot["feature_sha256"], "training input SHA "+route)
    return result


def cohort(rows, report):
    first = report["runs"][0]
    file = RUNS/first["run"]/"inputs.jsonl.gz"
    check(digest(file) == first["files"][file.name], "prefix input receipt")
    check(len(rows) == N, "fixed cohort")
    files, features, objects = {}, [], []
    with gzip.open(file, "rt") as h:
        for i, (row, line) in enumerate(zip(rows, islice(h, N), strict=True)):
            check(row["role"] == row["support_role"] == "train", "training only")
            route = audit.ROUTES[i % 3]
            item = json.loads(line)
            audit.observed(item, audit.presentation(row, i, 0, route), i//8)
            ref, query = item["slots"]
            rebuild(cached(row["support_view_ids"][0], row["support_sha256s"][0], files), ref)
            features.append(rebuild(cached(row["view_id"], row["image_sha256"], files), query))
            objects.append(dict(index=i, group=row["group_id"], route=route,
                                reference=ref["feature_sha256"], query=query["feature_sha256"]))
    x = torch.stack(features)
    check(x.shape == (N, 64, 3584), "query shape")
    return x, objects, files


def forward(model, x):
    # Capture the projection on the exact Adapter.forward path. Keep attention within each image.
    captured = []
    handle = model.up.register_forward_hook(lambda module, args, out: captured.append(out))
    before = torch.empty_like(x, dtype=torch.float32)
    after = torch.empty_like(x)
    try:
        for j, z in enumerate(x):
            after[j] = model(z)
            check(len(captured) == 1, "single residual projection")
            before[j] = z.float() + captured.pop()
    finally:
        handle.remove()
    check(torch.equal(before.bfloat16(), after) and torch.isfinite(before).all() and
          torch.isfinite(after).all(), "BF16 writeback")
    return before, after


def replay(x, arch, saved, step):
    file = RUNS/saved["run"]/f"step-{step:05d}.pt"
    check(digest(file) == saved["file"], "checkpoint SHA")
    state = torch.load(file, map_location="cpu", weights_only=False)
    check(state["arch"] == arch and state["step"] == step, "checkpoint identity")
    model = Adapter(arch).eval().requires_grad_(False)
    model.load_state_dict(state["weights"], strict=True)
    del state
    before, after = forward(model, x)
    if step == 0:
        check(torch.equal(before, x.float()) and torch.equal(after, x), "zero-step identity")
    return before, after


def per_image(delta, base_energy):
    """FP64 sums per image. The input delta is an actual difference of two outputs."""
    n, m, _ = delta.shape
    means, energies, within, norms, scalars, tokens = [], [], [], [], [], []
    for part in delta.split(8):
        d = part.double()
        mu = d.mean(1)
        square = d.square().sum(-1)
        means.append(mu.numpy())
        energies.append(square.mean(1).numpy())
        norms.append(square.sqrt().mean(1).numpy())
        within.append((d-mu[:, None]).square().sum(-1).mean(1).numpy())
        scalars.append(d.ne(0).sum((1, 2)).numpy())
        tokens.append(square.ne(0).sum(1).numpy())
    energy = np.concatenate(energies)
    check(len(base_energy) == n and np.all(base_energy > 0), "nonzero baseline")
    return dict(mean=np.concatenate(means), energy=energy, within=np.concatenate(within),
                mean_norm=np.concatenate(norms), relative=np.sqrt(energy/base_energy),
                token_change=np.concatenate(tokens)/m, scalar_change=np.concatenate(scalars)/(m*delta.size(2)))


def summarize(stats, base_energy, idx):
    means = stats["mean"][idx]
    g = means.mean(axis=0)
    pieces = dict(shared=np.dot(g, g), between=np.square(means-g).sum(1).mean(),
                  within=stats["within"][idx].mean())
    total = stats["energy"][idx].mean()
    check(np.isfinite(total) and np.isclose(total, sum(pieces.values()), atol=1e-15, rtol=1e-10),
          "orthogonal decomposition")
    rel = stats["relative"][idx]
    result = dict(n=len(idx), energy=total, relative=np.sqrt(total/base_energy[idx].mean()),
                  mean_relative=rel.mean(), mean_norm=stats["mean_norm"][idx].mean(),
                  scalar_change=stats["scalar_change"][idx].mean(),
                  token_change=stats["token_change"][idx].mean(),
                  **pieces)
    result.update({f"{k}_fraction": v/total if total else None for k, v in pieces.items()})
    for q, value in zip((10, 50, 90), np.percentile(rel, (10, 50, 90)), strict=True):
        result[f"p{q}_relative"] = value
    return result


def paired(left, right, indices):
    """Positive means larger cumulative relative movement in the left member."""
    diff = (left-right)[indices]
    j = diff.argmin() if diff.mean() >= 0 else diff.argmax()
    opposite = diff[j]*diff.mean() < 0
    return dict(n=len(diff), up=int((diff > 0).sum()), equal=int((diff == 0).sum()),
                down=int((diff < 0).sum()), mean_diff=diff.mean(), min_diff=diff.min(),
                max_diff=diff.max(), opposite_index=int(indices[j]) if opposite else None,
                opposite_diff=diff[j] if opposite else None)


def compare(drifts, groups):
    output = []

    def pair(key, other):
        for route, idx in groups.items():
            output.append(dict(left="/".join(map(str, key)), right="/".join(map(str, other)),
                               route=route, **paired(drifts[key], drifts[other], idx)))

    for key in drifts:
        arch, mode, step = key
        if step:
            prev = (PREFIX+LATE)[(PREFIX+LATE).index(step)-1]
            pair(key, (arch, "warm" if prev <= 96 else mode, prev))
        control = {"m512": "m128", "m1536": "m512", "t320": "m512"}.get(arch)
        if (control, mode, step) in drifts:
            pair(key, (control, mode, step))
        if mode == "repeat":
            pair(key, (arch, "original", step))
    return output


def grouped(objects):
    routes = np.array([item["route"] for item in objects])
    groups = {"all": np.arange(len(objects))}
    for route in audit.ROUTES:
        idx = np.flatnonzero(routes == route)
        check(len(idx) == 64, "route count")
        groups[route] = idx
    return groups


def energy(x):
    return np.concatenate([d.double().square().sum(-1).mean(1).numpy() for d in x.split(8)])


def describe(key, origin, current, previous, base, groups, summary, items):
    arch, mode, step = key
    for what, ref in (("cumulative", origin), ("adjacent", previous)):
        if ref is None:
            continue
        # Subtract in FP64 even for the BF16 outputs. Quantization is only at writeback.
        before = current[0].double()-ref[0]
        after = current[1].double()-ref[1]
        rounding = energy(before-after)
        for precision, delta in (("fp32", before), ("bf16", after)):
            stats = per_image(delta, base)
            index = dict(arch=arch, mode=mode, step=step, kind=what, precision=precision)
            for route, idx in groups.items():
                summary.append(dict(**index, route=route, input_energy=base[idx].mean(),
                                    rounding_energy=rounding[idx].mean(), **summarize(stats, base, idx)))
            for i in groups["all"]:
                items.append(dict(**index, index=i, **{k:v[i] for k,v in stats.items() if k != "mean"}))
            if precision == "bf16" and what == "cumulative":
                drift = stats["relative"]
        del before, after, delta
    return drift


def analyze(x, reports, groups):
    base = energy(x)
    origin = (x.float(), x)
    summary, items, drifts = [], [], {}
    for arch in audit.PARAMS:
        prefix = None
        for label, report in reports.items():
            if report["arch"] != arch:
                continue
            mode = report["mode"]
            previous = prefix
            for step in (PREFIX if mode == "warm" else LATE):
                key = arch, mode, step
                print("replaying", label, step, flush=True)
                current = replay(x, arch, report["saved"][step], step)
                drifts[key] = describe(key, origin, current, previous, base, groups, summary, items)
                previous = current
            if mode == "warm":
                prefix = previous
    return summary, items, compare(drifts, groups)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "" and __debug__, "CPU-only replay")
    check(a.out.resolve().parent == (ROOT/"scores").resolve() and not a.out.exists(), "new scores dir")
    torch.set_num_threads(3)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    rows, reports = verified_runs(a.preflight)
    x, objects, files = cohort(rows, reports["A1-m128"])
    summary, items, pairs = analyze(x, reports, grouped(objects))
    a.out.mkdir()
    outputs = {}
    for name, values in (("movement", summary), ("objects", items), ("differences", pairs)):
        filename = name+".csv"
        with (a.out/filename).open("x", newline="") as h:
            writer = csv.DictWriter(h, fieldnames=list(values[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
        outputs[filename] = digest(a.out/filename)
    script = {name: digest(EXP/"lt"/name) for name in ("fit_movement.py", "fit_training.py",
                                                       "host.py", "routes.py")}
    new(a.out/"summary.json", dict(preflight=a.preflight, argv=sys.argv, scripts=script, runs=reports,
                                  config=audit.A6, model=audit.HOST, environment=audit.ENV,
                                  warm=audit.LOCKS["warm"], query_sha256=tensor_hash(x),
                                  cache_files=files, objects=objects, outputs=outputs,
                                  torch=str(torch.__version__), threads=torch.get_num_threads()))
    print("verified", a.out, digest(a.out/"summary.json"))


if __name__ == "__main__":
    main()
