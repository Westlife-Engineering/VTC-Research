"""Supplement the two E002 residual-head pilots on the rest of the *design* pairs only."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path

import torch

from ivt.spec import RUNS, put, read, sha, stable
from s0.e001 import host_components
import valgate

from . import accelerated, epoch_probe, residual, runner
from .residual import require

MODULE = "diagnostics.residual_design"
SCHEMA = "e002-residual-rest-v1"
TOTAL = 16


def groups(panel, names):
    """Keep each pair intact, and never repeat the 4 pairs scored in the pilot."""
    quick = panel.selected("quick", 0, 1)
    require(not panel.sealed and panel.n == 96 and len(quick) == 8 and len(names) == 192,
            "Not the full design panel and eight-view pilot")
    parts = [panel.selected("rest", i, TOTAL) for i in range(TOTAL)]
    require(Counter(quick + sum(parts, [])) == Counter(names) and len(set(names)) == 192,
            "Incomplete design or double counting the pilot")
    seen = set()
    for block in [quick, *parts]:
        pairs = Counter(panel.pairs[v]["pair_id"] for v in block)
        require(len(pairs) >= 4 and set(pairs.values()) == {2} and not seen.intersection(pairs),
                "Split physical pair")
        seen.update(pairs)
    return parts


def protocol(panel, names, threshold, band, kind, index):
    require(kind in residual.HEADS and type(index) is int and 0 <= index < TOTAL, "Invalid head or part")
    views = groups(panel, names)[index]
    record = residual.checkpoint(*residual.terminal(), kind)
    return dict(schema=SCHEMA, role="design", scope="rest", names=views, index=index, total=TOTAL,
                cohort_sha256=panel.sha, calibration_sha256=residual.CAL_SHA,
                threshold=threshold, band=band, checkpoint=record, editor_slot=residual.SLOT[0],
                host_sha256=runner.HOST_SHA, projection="last",
                graph=accelerated.proof(runner.HOST_SHA, residual.CAL_SHA))


def tag(kind, index):
    return f"rest-{kind}-{index:02d}"


def command(kind, index):
    return ["-m", MODULE, "run", kind, str(index)]


def run(kind, index):
    folder = Path(os.environ["REAL_OUTPUT"]).resolve(strict=True)
    job = folder.parent.name
    require(__debug__ and folder.name == "output" and folder.parent.parent == residual.JOBS.resolve()
            and residual.JOB_ID.fullmatch(job) and not any(folder.iterdir()), "Expected a new launcher output")
    req = read(folder.parent/"request.json")
    args = command(kind, index)
    require(req["run_id"] == job and req["module"] == MODULE and req["experiment"] == residual.EXPERIMENT
            and req["cmd"][-len(args):] == args and req["tag"] == tag(kind, index)
            and os.environ["CUDA_VISIBLE_DEVICES"] == req["device"] == os.environ["IVT_GPU"]
            and torch.cuda.is_available() and torch.cuda.device_count() == 1, "Launcher or device changed")
    panel, names, threshold, band = epoch_probe.design()
    plan = protocol(panel, names, threshold, band, kind, index)
    Host, host_sha = host_components()
    require(host_sha == runner.HOST_SHA, "Different host")
    head = valgate.restore(*residual.terminal(), kind, torch.device("cuda:0"))
    require(not head.training and not any(p.requires_grad for p in head.parameters()), "Head is not frozen")
    host = Host()
    engine = accelerated.CheckedReplay(host)
    put(folder / "protocol.json", plan)
    images = []
    for i, name in enumerate(plan["names"]):
        item = runner.execute_image(host, None, head, panel, name, residual.SLOT, threshold, band, folder, engine)
        images.append(item)
        put(folder / f"view-{i:03d}.json", item)
        print("view", i+1, len(plan["names"]), item["initial"], item["repeats"], flush=True)
    stats = engine.stats()
    accelerated.verify(stats, images, torch.cuda.max_memory_reserved())
    put(folder/"summary.json", dict(schema=SCHEMA, protocol_sha256=sha(folder/"protocol.json"),
        images=images, graph=stats, peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("inspect")
    for mode in ("launch", "run"):
        p = commands.add_parser(mode)
        if mode == "launch":
            p.add_argument("gpu", type=int, choices=range(8))
        p.add_argument("head", choices=residual.HEADS)
        p.add_argument("part", type=int, choices=range(TOTAL))
    a = parser.parse_args()
    if a.action == "inspect":
        panel, names, threshold, band = epoch_probe.design()
        parts = groups(panel, names)
        heads = {kind: residual.inspect(kind)["checkpoint"] for kind in residual.HEADS}
        for kind, record in heads.items():
            require(record == protocol(panel, names, threshold, band, kind, 0)["checkpoint"],
                    "Checkpoint does not match the pilot")
        print(stable(dict(views=list(map(len, parts)), panel=panel.sha, threshold=threshold, band=band,
                          heads={k: h["model_sha256"] for k, h in heads.items()},
                          questions=sum(len(panel.by_view[n]) for part in parts for n in part))))
    elif a.action == "launch":
        from real_eval.job import launch
        with (RUNS / f"gpu-{a.gpu}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return launch(a.gpu, residual.EXPERIMENT, tag(a.head, a.part), MODULE, command(a.head, a.part)[2:])
    else:
        run(a.head, a.part)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
