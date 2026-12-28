"""CPU-only A7 budget from the twelve pinned A1/A2/A6 training receipts."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import fmean

from .locks import ROOT, digest

SOURCE = ROOT / "scores/fit-training-20261228T062810Z-gpu41-cf67822d-9eab-45e4-87bd-04b204e41b47/summary.json"
SHA = "93d07886a43068c2572cc02941b5ab058c55bcc3de75ba442f1ac98f871e251f"
ARCHES = ("m128", "m512", "m1536", "t320")
STEPS = (96, 192, 384)
NEW_LR = (5e-5, 2e-4)


def windows(updates, n):
    if len(updates) != n or n not in (96, 384):
        raise ValueError("missing steps")
    for i, u in enumerate(updates, 1):
        if u["step"] != i or u["lr"] != 1e-4 or not (0 <= u["ce"] < math.inf):
            raise ValueError("training log mismatch")
    return [fmean(u["ce"] for u in updates[i:i+96]) for i in range(0, n, 96)]


def measure(label, report):
    run, = report["runs"]
    folder = ROOT / "runs" / run["run"]
    ledger = folder / "evidence.json"
    if digest(ledger) != run["evidence"]:
        raise ValueError(label + " evidence")
    files = json.loads(ledger.read_bytes())
    for name in ("updates.jsonl", "config.json", "result.json", "exit.json"):
        if digest(folder / name) != run["files"][name] or files[name]["sha256"] != run["files"][name]:
            raise ValueError(label + " " + name)
    cfg, result, end = [json.loads((folder / f).read_bytes()) for f in ("config.json", "result.json", "exit.json")]
    if not (cfg["action"] == "train" and cfg["label"] == label and cfg["lr"] == 1e-4
            and result["complete"] and result["step"] == report["steps"] and end["status"] == "passed"
            and 0 < result["optimizer_s"] < result["wall_s"] <= end["seconds"] < cfg["timeout_seconds"]):
        raise ValueError(label + " scope")
    ce = windows([json.loads(line) for line in (folder / "updates.jsonl").read_bytes().splitlines()], report["steps"])
    return dict(label=label, run=run["run"], arch=report["arch"], mode=report["mode"], ce=ce,
                seconds=end["seconds"], step0_bytes=files["step-00000.pt"]["size"],
                saved_bytes=files["step-00096.pt"]["size"], **{k: result[k] for k in (
                    "trainable", "wall_s", "optimizer_s", "cache_writes", "cache_hits", "peak_bytes", "peak_reserved")})


def estimate(rows):
    # Distinguish the partially cold m512 original from its cached, repeated-data proxy.
    by = {(r["arch"], r["mode"]): r for r in rows}
    if len(rows) != 12 or set(by) != {(a, m) for a in ARCHES for m in ("warm", "original", "repeat")}:
        raise ValueError("training coverage")
    basis = [by[a, "repeat" if a == "m512" else "original"] for a in ARCHES]
    if any(r["cache_writes"] or r["cache_hits"] != 6144 for r in basis):
        raise ValueError("cache proxy")
    for a in ARCHES:
        prefix = by[a, "warm"]
        for mode in ("original", "repeat"):
            r = by[a, mode]
            if r["trainable"] != prefix["trainable"] or r["ce"][0] != prefix["ce"][0]:
                raise ValueError("prefix")
    extra = len(NEW_LR)
    jobs = len(basis)*extra
    warm = [r["seconds"] for r in rows if r["mode"] != "warm" and not r["cache_writes"]]
    return dict(proxy=[r["label"] for r in basis], jobs=jobs, updates=jobs*max(STEPS),
                train_presentations=jobs*max(STEPS)*8, train_labels=jobs*max(STEPS)*24,
                select_presentations=jobs*len(STEPS)*576, recheck_extra_cap=2*len(basis)*576,
                seconds=extra*sum(r["seconds"] for r in basis),
                seconds_sensitivity=[jobs*min(warm), jobs*max(warm)],
                checkpoint_bytes={str(n): extra*sum(r["step0_bytes"]+n*r["saved_bytes"] for r in basis)
                                  for n in (3, 4, 6)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out.resolve()
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or out.parent != (ROOT/"scores").resolve()
            or out.exists() or digest(SOURCE) != SHA):
        raise ValueError("CPU, fresh scores directory and pinned training receipts required")
    rows = [measure(k, v) for k, v in json.loads(SOURCE.read_bytes())["runs"].items()]
    data = dict(source=str(SOURCE), sha256=SHA, script=digest(__file__), steps=STEPS,
                new_rates=NEW_LR, measured=rows, estimate=estimate(rows))
    out.mkdir()
    with (out/"budget.json").open("x") as h:
        json.dump(data, h, indent=2, allow_nan=False)
    print(out, digest(out/"budget.json"))


if __name__ == "__main__":
    main()
