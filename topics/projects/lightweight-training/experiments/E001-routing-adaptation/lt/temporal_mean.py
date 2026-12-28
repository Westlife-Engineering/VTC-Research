"""V7f. Estimate M(144) minus M(192) on the original tune training panel only."""
import argparse
import gzip
import json
import os
from pathlib import Path
import socket
import sys

import torch

from . import projection_mean as pm, tune_exchange as tx
from .locks import ROOT, REAL, REVISION, digest, disk
from .records import EXP, new, read
from .score_io import FIELDS, check, load_manifest
from .tune_extension import shuffle
from .tune_path_eval import expect

PLAN = "894243dab5f5e6ef8938cb4b139ce06b94dcb33c947218d59885e1ff9b0b27d9"
TAG = "V3-mixed"
FEATURES = ("v_peak", "v_delta")
OUT = ROOT/"scores/v7f-mean"


def plan():
    for directory in (EXP/"records", ROOT/"scores/v7f-prereg"):
        check(digest(directory/"TEMPORAL-SHIFT.md") == PLAN, "V7f plan drift")


def training_inputs():
    """Only the V7d *input* profiles are used. Never load V6 weights or V7d outputs."""
    path = pm.OUT/"summary.json"
    check(digest(path) == pm.LOCK, "profile provenance")
    receipt = read(path)
    expect(receipt, model=REVISION, dataset=REAL, tokens=384*64)
    profiles = pm.OUT/"profiles.pt"
    check(digest(profiles) == receipt["outputs"][profiles.name], "profile tensor")
    x = torch.load(profiles, map_location="cpu", weights_only=True)
    check(x.shape == (384, 64, 8) and x.dtype == torch.float32 and torch.isfinite(x).all(),
          "train panel inputs")
    tune = "manifests/tune.jsonl"
    check(digest(ROOT/tune) == receipt["sources"][tune], "tune lock")
    rows, _, panel = load_manifest(ROOT/tune, FIELDS[:3], [])
    expect(panel, role="train", groups=384, views=384)
    check(all(r["support_role"] == "train" for r in rows), "training supports")
    return x, rows, receipt


def selections(directory, feature, x, rows):
    """Verify matching visual features and routes before sharing M inputs across features."""
    path = directory/"inputs.jsonl.gz"
    expect(read(directory/"evidence.json")[path.name], sha256=digest(path))
    expect(read(directory/"result.json"), stream=pm.STREAM)
    order = shuffle(1536, 1536)
    check(sorted(order) == list(range(1536)), "mixed order")
    selected = {}
    error = 0.
    with gzip.open(path, "rt") as stream:
        for j, (i, line) in enumerate(zip(order, stream, strict=True)):
            if i >= len(rows):
                continue
            item, row = json.loads(line), rows[i]
            expect(item, i=j, epoch=0, step=j//8, route="quad", k=64, view_id=row["view_id"],
                   supports=row["support_view_ids"],
                   qids=[row["questions"][f]["question_id"] for f in FIELDS[:3]])
            ref, q = item["slots"]
            meta = dict(q["meta"])
            expect(meta, name="quad", evidence=feature, control="aligned")
            del meta["evidence"]
            gpu = torch.tensor(meta["selected_wide"])
            check(gpu.shape == (64,) and torch.isfinite(gpu).all(), "recorded map scores")
            error = max(error, (x[i, :, 0]-gpu).abs().max().item())
            selected[i] = ref, q["idx"], q["sources"], q["feature_sha256"], meta
    check(len(selected) == len(rows) and error < 1e-5, "recorded selection mismatch")
    return selected, error


def estimate(x, states):
    # moments subtracts the first column from the second. The sign is early minus late.
    d, _, _, n = pm.moments((pm.project(m, states["L"]), pm.project(m, states["E"])) for m in x)
    check(n == len(x)*64 and torch.isfinite(d).all() and d.norm() > 0, "mean shift")
    return d


@torch.inference_mode()
def compute():
    plan()
    x, rows, receipt = training_inputs()
    results, vectors = {}, {}
    for f in FEATURES:
        endpoints = tx.native(TAG, f)
        states = tx.load_states(endpoints, TAG, f)
        directory = Path(endpoints["L"]["init"]).parent
        layout, err = selections(directory, f, x, rows)
        if f == "v_peak":
            check(directory.name == pm.V3 and
                  digest(directory/"inputs.jsonl.gz") == receipt["sources"][f"runs/{pm.V3}/inputs.jsonl.gz"]
                  and err == receipt["max_error"], "profile source")
            reference = layout
        else:
            check(layout == reference, "different V3 map inputs")
        vectors[f] = estimate(x, states)
        results[f] = dict(run=directory.name, evidence=endpoints["L"]["train_receipt"],
                          inputs=digest(directory/"inputs.jsonl.gz"), max_error=err,
                          steps={k:v["init_sha256"] for k,v in endpoints.items()},
                          norm=vectors[f].norm().item())
    return vectors, dict(plan=PLAN, model=REVISION, dataset=REAL, v4=tx.LOCK, profiles=pm.LOCK,
                         tune=receipt["sources"]["manifests/tune.jsonl"], tokens=384*64,
                         stream=pm.STREAM, features=results, builder=digest(__file__),
                         projection=digest(pm.__file__), exchange=digest(tx.__file__))


def load(feature, lock):
    check(feature in FEATURES and digest(OUT/"summary.json") == lock, "V7f mean receipt")
    meta = read(OUT/"summary.json")
    expect(meta, plan=PLAN, tokens=384*64, v4=tx.LOCK, profiles=pm.LOCK,
           model=REVISION, dataset=REAL, builder=digest(__file__),
           projection=digest(pm.__file__), exchange=digest(tx.__file__))
    tensor = OUT/(feature+".pt")
    check(digest(tensor) == meta["outputs"][tensor.name], "V7f mean file")
    d = torch.load(tensor, map_location="cpu", weights_only=True)
    check(d.dtype == torch.float32 and d.shape == (3584,) and torch.isfinite(d).all()
          and d.norm() > 0, "V7f mean vector")
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and torch.get_num_threads() == 1
          and socket.gethostname() == "gpu41" and len(os.sched_getaffinity(0)) <= 3, "CPU only")
    disk(1 << 20)
    vectors, meta = compute()
    if args.write:
        OUT.mkdir()
        for f, d in vectors.items():
            with (OUT/(f+".pt")).open("xb") as stream:
                torch.save(d, stream)
        new(OUT/"summary.json", dict(**meta, command=sys.orig_argv, host=socket.gethostname(),
            affinity=sorted(os.sched_getaffinity(0)), gpu_hours=0, python=sys.version,
            torch=str(torch.__version__), outputs={p.name:digest(p) for p in OUT.glob("*.pt")}))
    else:
        expect(read(OUT/"summary.json"), **meta)
        for f,d in vectors.items():
            check(torch.equal(load(f, args.verify), d), "V7f rebuild mismatch")
    print(digest(OUT/"summary.json"), meta["features"])


if __name__ == "__main__":
    main()
