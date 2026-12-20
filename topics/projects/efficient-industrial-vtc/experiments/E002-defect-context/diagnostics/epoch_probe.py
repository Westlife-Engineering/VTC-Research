"""Original-prompt MLLM readouts for twelve frozen E003 heads on E002 design."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
import os
from pathlib import Path

import torch

from ivt.spec import BASELINE, RUNS, digest, put, read, sha, stable
from s0.e001 import host_components
from s0.fit4096 import _restore_epoch
from s0.manifest import DATASET_REVISION
from s0.records import read_json
import valgate

from . import accelerated, runner
from .editplan import DIVISORS, GRID
from .host_records import freeze_request, prepare_query
from .operators import host_keep
from .panel import replay_flags
from .residual import CAL_SHA, FINAL_SHA, JOB_ID, require, terminal


SCHEMA = "e002-design-mllm-checkpoint-v1"
EXPERIMENT = "E002/epoch-design"
JOBS = RUNS / EXPERIMENT / "real-jobs"
MODULE = "diagnostics.epoch_probe"
PAIR_COUNT = 96
QUESTION_COUNTS = {"binary": 192, "location": 182, "type": 192}
RECALL = {"pointwise": 7, "local": 7, "global": 9}
CHECKPOINTS = tuple((head, epoch) for head, best in RECALL.items() for epoch in (4, best, 20, 140))
FULL = ("full", 0, 1)
ARMS = (FULL, *((head, epoch, d) for head, epoch in CHECKPOINTS for d in DIVISORS))
REPEATS = 3
IMAGE_TOKEN = 151655
EOS = {151643, 151645}


def head_id(head, epoch):
    return f"{head}-{epoch:03d}"


def arm_id(arm):
    head, epoch, divisor = arm
    return f"{head_id(head, epoch)}-{divisor}" if arm != FULL else "full"


def design():
    panel, threshold, band = runner.reviewed_panel(
        runner.DESIGN, runner.DESIGN_SHA, ("s0",), FINAL_SHA, CAL_SHA)
    names = panel.selected("all", 0, 1)
    questions = [stim for name in names for stim in panel.by_view[name]]
    require(not panel.sealed and panel.n == PAIR_COUNT and len(names) == PAIR_COUNT * 2
            and Counter(panel.images[name]["visibility"] for name in names)
            == {"normal": PAIR_COUNT, "visible": PAIR_COUNT}
            and Counter(stim.kind for stim in questions) == QUESTION_COUNTS
            and len(panel.questions) == len(questions)
            and all(stim.variant == "original" and stim.repeat == 0 for stim in questions),
            "Expected the frozen 192-view design roster of 566 original questions")
    return panel, names, threshold, band


def span(panel, names, first, last):
    require(type(first) is int and type(last) is int and 0 <= first < last <= PAIR_COUNT,
            "Pair range must be a nonempty half-open interval within the frozen design")
    ordered = list(dict.fromkeys(panel.pairs[name]["pair_id"] for name in names))
    pairs = set(ordered[first:last])
    subset = [name for name in names if panel.pairs[name]["pair_id"] in pairs]
    require(len(subset) == (last - first) * 2, "Pair range contains incomplete physical pairs")
    return subset


def checkpoint_records():
    """Bind every candidate to the original training decisions and exact checkpoint bytes."""
    formal, final = terminal()
    decisions = {end: read_json(formal / f"decision-{end:03d}.json", final["decisions"][str(end)])
                 for end in (20, 140)}
    valgate.verify_final(formal, final, decisions[140])
    rows, records = {}, {}
    for head, epoch in CHECKPOINTS:
        end = 20 if epoch <= 20 else 140
        decision, entry = decisions[end], decisions[end]["heads"][head]
        root = formal / f"epoch-{end:03d}" / head
        summary = read_json(root / "summary.json", entry["summary_sha256"])
        run = read_json(root / "run.json", entry["run_sha256"])
        require(root.resolve() == Path(entry["directory"]) and summary["outcome"] == "passed"
                and summary["run_sha256"] == entry["run_sha256"] and summary["last"] == end
                and (run["head"], run["code_sha256"], run["schedule_sha256"])
                == (head, runner.S0_SHA, decision["schedule_sha256"])
                and (run["model_revision"], run["dataset_revision"]) == (BASELINE, DATASET_REVISION)
                and run["runtime"]["device_type"] == "cuda"
                and (run["train"]["sha256"], run["design"]["sha256"]) == (runner.TRAIN, runner.DESIGN_FEATURES)
                and all((run[split]["host_sha256"], run[split]["source_sha256"])
                        == (runner.HOST_SHA, runner.SOURCE) for split in ("train", "design"))
                and decision["epoch"] == end, f"Checkpoint has a different formal lineage for {head}/{epoch}")
        expected = final["heads"][head]["validation_best"]
        require(expected["epoch"] == 4
                and (summary["best"] if end == 20 else summary["extended_best"]["epoch"]) == RECALL[head],
                "Frozen BCE or historical recall checkpoint changed")
        row, = [row for row in summary["epochs"] if row["epoch"] == epoch]
        model, val = row["model"], row["validation"]
        require(model["file"] == f"epoch-{epoch:02d}-{model['sha256']}.pt"
                and val["logits_file"] == f"logits-epoch-{epoch:02d}-{val['logits_sha256']}.f32le"
                and sha(root / model["file"]) == model["sha256"]
                and sha(root / val["logits_file"]) == val["logits_sha256"],
                f"Model or original design logits changed for {head}/{epoch}")
        if epoch == 4:
            require((expected["directory"], expected["model_sha256"], expected["logits_sha256"],
                     expected["summary_sha256"], expected["run_sha256"])
                    == (str(root.resolve()), model["sha256"], val["logits_sha256"],
                        entry["summary_sha256"], entry["run_sha256"]),
                    "Epoch 4 differs from the independently replayed validation winner")
        else:
            require(summary["replayed_epochs"].get(str(epoch)) == val["logits_sha256"],
                    f"Checkpoint lacks an exact formal replay for {head}/{epoch}")
        role = {4: "validation_best", RECALL[head]: "recall_best", 20: "epoch_20", 140: "terminal"}[epoch]
        records[head_id(head, epoch)] = dict(
            head=head, epoch=epoch, choice=role, end=end, final_sha256=FINAL_SHA,
            decision_sha256=final["decisions"][str(end)], summary_sha256=entry["summary_sha256"],
            run_sha256=entry["run_sha256"], schedule_sha256=decision["schedule_sha256"],
            model_sha256=model["sha256"], step=row["step"],
            logits_sha256=val["logits_sha256"], loss=val["loss"],
            replay=final["replay"] if epoch == 4 else {"logits_sha256": summary["replayed_epochs"][str(epoch)]})
        rows[head, epoch] = root, entry["run_sha256"], row
    return records, rows


def protocol(panel, names, threshold, band, first, last, records, graph):
    return dict(schema=SCHEMA, role="design", scope="all", sealed=False,
                pairs=[first, last], names=names, host_sha256=runner.HOST_SHA,
                cohort_sha256=panel.sha, projection="last", edge=672, grid=list(GRID.shape),
                calibration_sha256=CAL_SHA, threshold=threshold, band=band,
                final_sha256=FINAL_SHA, training_source_sha256=runner.S0_SHA,
                training_cache_sha256=runner.TRAIN, design_cache_sha256=runner.DESIGN_FEATURES,
                model_revision=BASELINE, dataset_revision=DATASET_REVISION,
                checkpoints=records, arms=[list(arm) for arm in ARMS], repeats=REPEATS, graph=graph)


def selection(prompt, models):
    result = {}
    for head, epoch in CHECKPOINTS:
        keeps, traces = runner.select(prompt, None, models[head, epoch], ("s0",))
        result[head_id(head, epoch)] = dict(
            **traces["s0"], keep={str(d): list(keeps["s0", d]) for d in DIVISORS})
    return result


def capture(host, prompt, stim, request, indices, engine):
    answers, signatures = {}, {}
    for path, keep in indices.items():
        answers[path], signatures[path] = runner.bound_answer(host, prompt, stim, keep, request, path, engine)
    return answers, signatures


@torch.inference_mode()
def execute_view(host, engine, models, panel, name, threshold, band, folder):
    questions, counts = [], Counter(initial=0, repeats=0, uncached=0)
    with panel.load(name) as rgb:
        for i, stim in enumerate(panel.by_view[name]):
            request = freeze_request(name, stim.question_id, rgb, stim.prompt)
            prepared = prepare_query(host, request, rgb, stim.prompt)
            p = prepared.prompt
            require(prepared.grid == GRID, "Host changed its frozen 672px query grid")
            current = selection(p, models)
            if i == 0:
                selectors = current
                indices = {"full": None}
                for arm in ARMS[1:]:
                    head, epoch, divisor = arm
                    keep = selectors[head_id(head, epoch)]["keep"][str(divisor)]
                    indices[arm_id(arm)] = host_keep(p, GRID, tuple(keep))
            require(current == selectors, "An image-only selector changed across original prompts")
            answers, signatures = capture(host, p, stim, request, indices, engine)
            if i == 0:
                visual_hash = answers["full"]["visual_hash"]
            require({answer["visual_hash"] for answer in answers.values()} == {visual_hash},
                    "The complete merger features differed within an image")
            flags = replay_flags(list(answers.values()), stim.labels, threshold, band)
            replays, repeat_hashes = {}, {}
            if flags:
                replays, repeat_hashes = ({arm: [] for arm in indices} for _ in range(2))
                for _ in range(REPEATS):
                    rows, hashes = capture(host, p, stim, request, indices, engine)
                    for path in indices:
                        replays[path].append(rows[path])
                        repeat_hashes[path].append(hashes[path])
            uncached = {}
            if i == 0 and name in panel.quick:
                fresh = prepare_query(host, request, rgb, stim.prompt).prompt
                require(selection(fresh, models) == selectors, "Fresh B1 preparation changed head selection")
                eager, uncached = capture(host, fresh, stim, request, indices, None)
                require(eager == answers and uncached == signatures, "Fresh eager B1 changed original host results")
                del fresh
            counts.update(initial=len(answers), repeats=REPEATS * len(replays), uncached=len(uncached))
            questions.append(dict(
                request=asdict(request), kind=stim.kind, input_ids=p.inputs.tolist(), positions=p.pos.tolist(),
                answers=answers, hashes=signatures, replay_flags=flags, replays=replays,
                repeat_hashes=repeat_hashes, uncached=uncached))
    artifact = runner.write_gzip(folder, digest(name)[:32] + "-epoch",
                                 dict(view_id=name, visual_hash=visual_hash, selectors=selectors, questions=questions))
    return dict(view_id=name, questions=len(questions), artifact=artifact, **counts)


def tag(first, last):
    return f"pairs-{first:02d}-{last:02d}"


def run_args(first, last):
    return ["-m", MODULE, "run", "--first-pair", str(first), "--last-pair", str(last)]


def output_folder(first, last):
    folder = Path(os.environ["REAL_OUTPUT"]).resolve(strict=True)
    run_id = folder.parent.name
    require(folder.name == "output" and folder.parent.parent == JOBS.resolve()
            and JOB_ID.fullmatch(run_id) and not any(folder.iterdir()),
            "Expected a new isolated epoch-probe launcher output")
    request = read(folder.parent / "request.json")
    arguments = run_args(first, last)
    require((request["run_id"], request["experiment"], request["module"], request["tag"])
            == (run_id, EXPERIMENT, MODULE, tag(first, last))
            and request["cmd"][-len(arguments):] == arguments
            and request["device"] == os.environ["IVT_GPU"] == os.environ["CUDA_VISIBLE_DEVICES"],
            "Dispatched launcher, device or pair range differs")
    return folder


def checked_inputs():
    panel, names, threshold, band = design()
    Host, host_sha = host_components()
    require(host_sha == runner.HOST_SHA, "Frozen B1 host signature changed")
    graph = accelerated.proof(host_sha, CAL_SHA)
    records, rows = checkpoint_records()
    return panel, names, threshold, band, Host, graph, records, rows


def run(first, last):
    folder = output_folder(first, last)
    panel, names, threshold, band, Host, graph, records, rows = checked_inputs()
    names = span(panel, names, first, last)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Expected one GPU from the isolated launcher")
    host = Host()
    engine = accelerated.CheckedReplay(host)
    models = {key: _restore_epoch(root, signature, row, key[0], host.device).requires_grad_(False)
              for key, (root, signature, row) in rows.items()}
    put(folder / "protocol.json", protocol(panel, names, threshold, band, first, last, records, graph))
    images = []
    for index, name in enumerate(names):
        item = execute_view(host, engine, models, panel, name, threshold, band, folder)
        images.append(item)
        put(folder / f"view-{index:03d}.json", item)
        print("view", index + 1, len(names), item["initial"], item["repeats"], item["uncached"], flush=True)
    stats = engine.stats()
    peak = torch.cuda.max_memory_reserved()
    accelerated.verify(stats, images, peak)
    put(folder / "summary.json", dict(
        schema=SCHEMA, protocol_sha256=sha(folder / "protocol.json"), images=images, graph=stats,
        peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=peak))


def launch(gpu, first, last):
    from real_eval.job import launch as launch_single

    panel, names, _, _ = design()
    span(panel, names, first, last)
    with (RUNS / f"gpu-{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return launch_single(gpu, EXPERIMENT, tag(first, last), MODULE, run_args(first, last)[2:])


def load_jobs(jobs):
    """Return all verified design views and evidence for one complete disjoint set of receipts."""
    from .epoch_io import load_jobs as read_jobs

    return read_jobs(jobs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("inspect", help="verify CPU access to all frozen inputs without creating a host")
    start = commands.add_parser("launch", help="launch an isolated job on a physical gpu41 GPU")
    start.add_argument("gpu", type=int, choices=range(8))
    entry = commands.add_parser("run", help=argparse.SUPPRESS)
    for command in (start, entry):
        command.add_argument("--first-pair", type=int, default=0)
        command.add_argument("--last-pair", type=int, default=PAIR_COUNT)
    check = commands.add_parser("verify", help="verify complete receipts and read original-prompt evidence on CPU")
    check.add_argument("--job", action="append", nargs=2, required=True, metavar=("ID", "EXIT_SHA256"))
    args = parser.parse_args(argv)
    if args.action == "inspect":
        panel, names, threshold, band, _, graph, records, _ = checked_inputs()
        print(stable(protocol(panel, names, threshold, band, 0, PAIR_COUNT, records, graph)))
    elif args.action == "launch":
        return launch(args.gpu, args.first_pair, args.last_pair)
    elif args.action == "run":
        run(args.first_pair, args.last_pair)
    else:
        views, evidence = load_jobs(args.job)
        print(stable(dict(views=len(views), questions=sum(len(rows) for _, rows in views),
                          jobs=evidence["jobs"], protocol_sha256=evidence["protocol_sha256"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
