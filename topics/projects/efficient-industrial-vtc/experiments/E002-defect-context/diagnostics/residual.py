"""Run one frozen E003 residual head through the eight-view E002 design pilot."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import re
from types import SimpleNamespace

import torch

from ivt.spec import RUNS, put, read, sha
from s0.e001 import host_components
from s0.records import code_fingerprint, read_json
import valgate

from . import accelerated, runner
from .editplan import DIVISORS

HEADS = ("local", "global")
SLOT = ("s0",)
SCHEMA = "e002-design-quick-residual-v1"
EXPERIMENT = "E002/residual-design"
ROOT = RUNS / EXPERIMENT
JOBS = ROOT / "real-jobs"
MODULE = "diagnostics.residual"
JOB_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-gpu41-[0-9a-f]{32}")
TAG = re.compile(r"[A-Za-z0-9_-]+")
FINAL_SHA = "1c7644a088b819288b5350810f60edbe68c4a705fa7aa93efb1510682b893e67"
CAL_SHA = "3ab65ab2c575d1b63607988017c2f3abe38bbd43bd711b6010fcbcd054097146"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def design():
    panel, threshold, band = runner.reviewed_panel(
        runner.DESIGN, runner.DESIGN_SHA, SLOT, FINAL_SHA, CAL_SHA)
    names = panel.selected("quick", 0, 1)
    require(len(names) == 8 and not panel.sealed, "Expected four frozen design quick pairs")
    return panel, names, threshold, band


def terminal():
    formal = runner.S0 / "formal"
    final = read_json(formal / "final.json", FINAL_SHA)
    require(final["schema"] == valgate.SCHEMA
            and (final["epoch"], final["extend"], final["next_epoch"]) == (140, False, None)
            and final["source_sha256"] == code_fingerprint() == runner.S0_SHA,
            "Expected the completed frozen S0 validation decision")
    return formal, final


def checkpoint(formal, final, kind):
    winner = final["heads"][kind]["validation_best"]
    _, recorded, _ = valgate.selected(winner, kind)
    require(winner["epoch"] == 4
            and (recorded["train"]["sha256"], recorded["design"]["sha256"])
            == (runner.TRAIN, runner.DESIGN_FEATURES)
            and all(recorded[split]["host_sha256"] == runner.HOST_SHA
                    and recorded[split]["source_sha256"] == runner.SOURCE for split in ("train", "design")),
            "The S0 winner is from another epoch, host or training/design source")
    return dict(head=kind, final_sha256=FINAL_SHA, end=final["epoch"], epoch=winner["epoch"],
                model_sha256=winner["model_sha256"], summary_sha256=winner["summary_sha256"],
                choice="validation_best", loss=winner["loss"], replay=final["replay"])


def inspect(kind):
    panel, names, threshold, band = design()
    _, host_sha = host_components()
    require(host_sha == runner.HOST_SHA, "Frozen host signature changed")
    formal, final = terminal()
    record = checkpoint(formal, final, kind)
    head = valgate.restore(formal, final, kind, torch.device("cpu"))
    require(not head.training and not any(p.requires_grad for p in head.parameters()),
            "Expected an evaluation-only frozen head")
    prepared = torch.zeros((576, 3584), dtype=torch.bfloat16)
    # Check the real head's grid input and raster-ordered ranks without creating the host model.
    with torch.inference_mode():
        starts, trace = runner.select(SimpleNamespace(shape=(24, 24), query=prepared, ref_n=0), None, head, SLOT)
    require(all(len(starts["s0", d]) == 576 // d for d in DIVISORS)
            and torch.isfinite(torch.tensor(trace["s0"]["logits"])).all(), "Invalid CPU dry-run selection")
    return dict(schema=SCHEMA, design_sha256=panel.sha, views=len(names),
                questions=sum(len(panel.by_view[name]) for name in names), host_sha256=host_sha,
                calibration_sha256=CAL_SHA, threshold=threshold, band=band, checkpoint=record)


def output_folder(kind, verified_graph):
    folder = Path(os.environ["REAL_OUTPUT"]).resolve(strict=True)
    run_id = folder.parent.name
    require(folder.name == "output" and folder.parent.parent == JOBS.resolve()
            and JOB_ID.fullmatch(run_id) and not any(folder.iterdir()),
            "Expected a new isolated residual launcher output")
    request = read(folder.parent / "request.json")
    require(request["run_id"] == run_id and request["module"] == MODULE
            and request["experiment"] == EXPERIMENT and request["tag"] == f"quick-{kind}"
            and request["cmd"][-len(run_args(kind, verified_graph)):] == run_args(kind, verified_graph),
            "Residual launch request differs from the dispatched head")
    return folder


def run(kind, verified_graph):
    folder = output_folder(kind, verified_graph)
    panel, names, threshold, band = design()
    Host, host_sha = host_components()
    require(host_sha == runner.HOST_SHA, "Frozen host signature changed")
    formal, final = terminal()
    record = checkpoint(formal, final, kind)
    graph = accelerated.proof(host_sha, CAL_SHA) if verified_graph else None
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Expected one GPU from the isolated launcher")
    head = valgate.restore(formal, final, kind, torch.device("cuda:0"))
    host = Host()
    engine = accelerated.CheckedReplay(host) if graph else None
    protocol = dict(schema=SCHEMA, role="design", scope="quick", names=names,
                    host_sha256=host_sha, cohort_sha256=panel.sha, projection="last",
                    calibration_sha256=CAL_SHA, threshold=threshold, band=band,
                    checkpoint=record, editor_slot=SLOT[0], graph=graph)
    put(folder / "protocol.json", protocol)
    # The single editor slot keeps the existing operators and receipt format byte-compatible.
    images = []
    for index, name in enumerate(names):
        item = runner.execute_image(host, None, head, panel, name, SLOT, threshold, band, folder, engine)
        images.append(item)
        put(folder / f"view-{index:03d}.json", item)
        print("view", index + 1, len(names), item["initial"], item["repeats"], flush=True)
    stats = engine.stats() if engine else None
    if engine:
        accelerated.verify(stats, images, torch.cuda.max_memory_reserved())
    put(folder / "summary.json", dict(schema=SCHEMA, protocol_sha256=sha(folder / "protocol.json"),
                    images=images, graph=stats, peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved()))


def run_args(kind, verified_graph):
    return ["-m", MODULE, "run", kind] + (["--verified-graph"] if verified_graph else [])


def launch(index, kind, verified_graph):
    from real_eval.job import launch as launch_single

    # Share the launcher's device lock with the main E001/E002 entry point.
    with (RUNS / f"gpu-{index}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return launch_single(index, EXPERIMENT, f"quick-{kind}", MODULE, run_args(kind, verified_graph)[2:])


def main(argv=None):
    from ivt.spec import stable

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("inspect", help="restore one checkpoint and verify the design quick roster on CPU")
    start = commands.add_parser("launch", help="launch an isolated job on one physical gpu41 GPU")
    start.add_argument("gpu", type=int, choices=range(8))
    entry = commands.add_parser("run", help=argparse.SUPPRESS)
    for command in (commands.choices["inspect"], start, entry):
        command.add_argument("head", choices=HEADS)
    for command in (start, entry):
        command.add_argument("--verified-graph", action="store_true",
                             help="use the validated B1 CUDA graph used by design-quick")
    summary = commands.add_parser("summarize", help="check complete receipts and pair with the pointwise pilot")
    summary.add_argument("head", choices=HEADS)
    summary.add_argument("--residual-job", nargs=2, metavar=("ID", "EXIT_SHA256"), required=True)
    summary.add_argument("--pointwise-job", nargs=2, metavar=("ID", "EXIT_SHA256"), required=True)
    summary.add_argument("--tag", required=True)
    args = parser.parse_args(argv)
    if args.action == "inspect":
        print(stable(inspect(args.head)))
    elif args.action == "launch":
        return launch(args.gpu, args.head, args.verified_graph)
    elif args.action == "run":
        run(args.head, args.verified_graph)
    else:
        from .residual_summary import summarize

        print(stable(summarize(args.head, args.residual_job, args.pointwise_job, args.tag)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
