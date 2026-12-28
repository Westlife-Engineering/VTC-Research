"""A13c. CPU-only 2x2 contrasts on frozen specialist training checkpoints."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys

import torch

from .host import Adapter, tensor_hash
from .locks import ROOT, digest
from .score_io import check

TRAIN = ROOT / "scores/a13-training"
SUMMARY = "568a0bac38321ca97375d56e0eb18fabc7fde76cb19e42ed9894c29af7b67a33"
OUT = ROOT / "scores/a13c-motion"
PREREG = "97ae8e79403d1047db348222b0abc7292f67097414c3ac153475f0284b2d1d84"
PARENTS = {"m512": "A2-original", "t320": "A6-original-t320"}
STEPS = (24, 48, 96, 144, 192)
LR = {"base": 1e-4, "slow": 5e-5}
CELLS = (("wide", "base"), ("wide", "slow"), ("div", "base"), ("div", "slow"))
EDGES = (("route", 0, 2), ("route", 1, 3), ("lr", 0, 1), ("lr", 2, 3))
EFFECTS = ("common", "route", "lr", "interaction")
DESIGN = torch.tensor([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]],
                      dtype=torch.float64) / 4


def locked(path, expected):
    """Check exactly the bytes that will be decoded."""
    data = path.read_bytes()
    check(sha256(data).hexdigest() == expected, f"SHA-256 mismatch {path}")
    return data


def receipt():
    summary = json.loads(locked(TRAIN / "summary.json", SUMMARY))
    data = json.loads(locked(TRAIN / "training.json", summary["result"]))
    check(not summary["preflight"] and data["version"] == summary["version"] == "specialist-v1",
          "training receipt")
    reports = data["reports"]
    check(len(reports) == 8 and len({r["references"] for r in reports.values()}) == 1,
          "incomplete or mismatched training")
    for arch, owner in PARENTS.items():
        parent = data["parents"][owner]["saved"]["384"]["weights"]
        for route, mode in CELLS:
            label = f"A13-{arch}-{route}-{mode}"
            report = reports[label]
            check((report["arch"], report["route"], report["lr"], report["label"]) ==
                  (arch, route, LR[mode], label), "cell assignment")
            check(report["saved"]["0"]["model"] == parent, "different initial weights")
    return reports, summary["result"]


def snapshot(report, step, shapes):
    row = report["saved"][str(step)]
    run, = [r for r in report["runs"] if r["run"] == row["run"]]
    path = ROOT / "runs" / row["run"] / f"step-{step:05d}.pt"
    check(path.resolve() == path and path.parent.parent == ROOT / "runs", "checkpoint path")
    # The accepted files include NumPy RNG state. Only deserialize hash-verified training bytes.
    state = torch.load(BytesIO(locked(path, row["file"])), map_location="cpu", weights_only=False)
    check((state["arch"], state["step"], state["stream"], state["scheduler"]["_last_lr"]) ==
          (report["arch"], step, run["stream"], [report["lr"]]), "checkpoint assignment")
    weights = state["weights"]
    check(list(weights) == list(shapes), "parameter order")
    model = sha256()
    for key, p in weights.items():
        check(p.shape == shapes[key] and p.dtype == torch.float32 and torch.isfinite(p).all(),
              f"invalid parameter {key}")
        model.update(key.encode() + bytes.fromhex(tensor_hash(p)))
    check(model.hexdigest() == row["model"], "model digest")
    return weights


def grams(blocks):
    """Accumulate FP64 inner products over disjoint modules including their biases."""
    result = {name: x @ x.T for name, x in blocks.items()}
    return {"all": sum(result.values()), **result}


def geometry(gram):
    check(gram.shape == (4, 4) and torch.isfinite(gram).all() and (gram.diag() > 0).all(),
          "undefined displacement direction")
    lengths = gram.diag().sqrt()
    unit = gram / torch.outer(lengths, lengths)
    check(unit.abs().max() <= 1 + 1e-10, "invalid cosine")
    return lengths, unit.clamp(-1, 1)


def contrasts(gram):
    """Rows of DESIGN index coefficient vectors, columns index CELLS."""
    _, unit = geometry(gram)
    for scale, matrix in (("raw", gram), ("unit", unit)):
        total = matrix.diag().mean().item()
        energy = (DESIGN @ matrix @ DESIGN.T).diag()
        check(energy.min() >= -1e-10 * total, "negative energy")
        energy = energy.clamp_min(0)
        check(math.isclose(energy.sum().item(), total, rel_tol=1e-10), "energy closure")
        fractions = dict(zip(EFFECTS, (energy / total).tolist(), strict=True))
        if scale == "unit":
            for factor in ("route", "lr"):
                cosine = sum(unit[i, j].item() for name, i, j in EDGES if name == factor) / 2
                predicted = 1 - 2 * (fractions[factor] + fractions["interaction"])
                check(math.isclose(cosine, predicted, abs_tol=1e-10), "edge identity")
        yield dict(scale=scale, mean_squared_norm=total, **fractions,
                   **{k+"_norm": v for k, v in zip(EFFECTS, energy.sqrt().tolist(), strict=True)})


def edge(gram, factor, i, j, left_step, right_step):
    lengths, unit = geometry(gram)
    a, b, cosine = lengths[i].item(), lengths[j].item(), unit[i, j].item()
    angle = 2 * a * b * (1 - cosine)
    distance2 = (a - b)**2 + angle
    check(math.isclose(distance2, (a*a + b*b - 2*gram[i, j].item()), abs_tol=1e-10*(a*a+b*b)),
          "distance closure")
    return dict(factor=factor, left="_".join(CELLS[i]), right="_".join(CELLS[j]),
                left_step=left_step, right_step=right_step, left_norm=a, right_norm=b,
                cosine=cosine, distance=math.sqrt(distance2),
                angle_fraction=angle/distance2 if distance2 else None)


def analyze(arch, reports, effects, pairs):
    with torch.device("meta"):
        shapes = {k: p.shape for k, p in Adapter(arch).named_parameters()}
    arms = [reports[f"A13-{arch}-{r}-{m}"] for r, m in CELLS]
    origin = snapshot(arms[0], 0, shapes)
    for arm in arms[1:]:
        other = snapshot(arm, 0, shapes)
        check(all(torch.equal(origin[k], other[k]) for k in shapes), "initial mismatch")
    modules = sorted({k.split(".")[0] for k in shapes})
    base = {}
    for step in STEPS:
        current = [snapshot(arm, step, shapes) for arm in arms]
        blocks = {}
        for name in modules:
            keys = [k for k in shapes if k.startswith(name + ".")]
            blocks[name] = torch.stack([
                torch.cat([(weights[k].double() - origin[k]).flatten() for k in keys])
                for weights in current])
        for name, gram in grams(blocks).items():
            meta = dict(arch=arch, module=name)
            effects.extend(dict(**meta, step=step, **item) for item in contrasts(gram))
            pairs.extend(dict(**meta, **edge(gram, factor, i, j, step, step))
                         for factor, i, j in EDGES)
        # Sensitivity check only. Interleave earlier base with current slow in CELLS order.
        if step // 2 in base:
            prior = base.pop(step // 2)
            mixed = {k: torch.stack((prior[k][0], x[1], prior[k][1], x[3])) for k, x in blocks.items()}
            for name, gram in grams(mixed).items():
                pairs.extend(dict(arch=arch, module=name,
                                  **edge(gram, "double_exposure", i, i+1, step//2, step))
                             for i in (0, 2))
        if step * 2 in STEPS:
            base[step] = {k: x[::2].clone() for k, x in blocks.items()}
    check(not base, "incomplete exposure pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=str)
    args = parser.parse_args()
    check(args.run.isalnum() and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
          torch.get_num_threads() == 1, "CPU only, use one thread and a fresh run name")
    folder = OUT / args.run
    check(OUT.resolve() == OUT and not folder.exists(), "new output only")
    locked(OUT / "prereg.md", PREREG)
    reports, training_sha = receipt()
    effects, pairs = [], []
    for arch in PARENTS:
        analyze(arch, reports, effects, pairs)
    check(len(effects) == 70 and len(pairs) == 182, "table coverage")
    folder.mkdir()
    summary = dict(prereg=PREREG, training=training_sha, receipt=SUMMARY,
                   script=digest(__file__), torch=torch.__version__, argv=sys.argv, tables={})
    for name, rows in (("effects", effects), ("pairs", pairs)):
        path = folder / f"specialist_motion_{name}.csv"
        with path.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        summary["tables"][path.name] = dict(rows=len(rows), sha256=digest(path))
    record = folder / "summary.json"
    with record.open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print(record, digest(record))


if __name__ == "__main__":
    main()
