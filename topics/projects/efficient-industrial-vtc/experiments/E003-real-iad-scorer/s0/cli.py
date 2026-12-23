"""Run S0 from operator-frozen original Real-IAD inputs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib.metadata import distributions
from itertools import groupby
from pathlib import Path
import os
import platform
import site

import torch

from .capture import capture_view, load_original_rgb
from .checkpoint import evaluation_head, locked_run, read_state, write_state
from .e001 import answers_for_view, design_questions, host_components
from .geometry import MODEL_REVISION
from .head import HEADS
from .records import Archive, atomic_bytes, canonical, code_fingerprint, real_sources, save_archive, sha_bytes
from .train import fit, learning_plans, small_only_plan, smoke_plan, training_census


MODES = ("smoke", "small", "large", "large-equal-steps", "small-only")


def _plan(manifest, mode):
    if mode == "smoke":
        return smoke_plan(manifest)
    if mode == "small-only":
        return small_only_plan(manifest)
    return learning_plans(manifest)[mode]



def _runtime(device: torch.device):
    gpu = device.type == "cuda"
    package_roots = site.getsitepackages()
    if site.ENABLE_USER_SITE:
        package_roots.append(site.getusersitepackages())
    installed = sorted(
        (d.metadata.get("Name") or "", d.version or "") for d in distributions(path=package_roots)
    )
    return dict(
        python=platform.python_version(), platform=platform.platform(), torch=str(torch.__version__),
        torch_commit=torch.version.git_version, cuda_build=torch.version.cuda,
        cudnn=torch.backends.cudnn.version() if gpu else None,
        device=device.type, hardware=torch.cuda.get_device_name(device) if gpu else platform.machine(),
        capability=torch.cuda.get_device_capability(device) if gpu else None,
        intraop_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        matmul_precision=torch.get_float32_matmul_precision(),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_benchmark=torch.backends.cudnn.benchmark,
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        packages_sha256=sha_bytes(canonical(installed)),
    )


def capture(args, sources):
    plan = _plan(sources.manifest, "large" if args.purpose == "learning" else args.purpose)
    if args.cache.exists():
        raise ValueError(f"cache destination already exists: {args.cache}")
    for view_id in plan.sample_ids:
        sources.originals(view_id, "train")
    Host, host_sha = host_components()
    host = Host()
    visual = host.vi.requires_grad_(False)

    def extract(view_id, image, mask):
        return capture_view(
            sources.manifest, view_id, "train", image, mask, visual=visual,
            image_processor=host.processor.image_processor, model_revision=MODEL_REVISION,
            device=host.device,
        )

    archive_sha = save_archive(
        args.cache, sources, plan.sample_ids, host_sha256=host_sha, capture=extract
    )
    return dict(cache_sha256=archive_sha, host_sha256=host_sha, views=len(plan.sample_ids))


def train(args, sources):
    if args.checkpoint_every < 1:
        raise ValueError("checkpoint cadence must be positive")
    plan = _plan(sources.manifest, args.mode)
    limit = len(plan.batches) if args.stop_at is None else args.stop_at
    if not 1 <= limit <= len(plan.batches):
        raise ValueError("stop step falls outside the frozen plan")
    archive = Archive(args.cache, sources, args.cache_sha256)
    archive.verify_originals(plan.sample_ids)
    census = training_census(sources.manifest, archive, plan)
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("S0 supports CPU or CUDA for head training")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    identity = dict(
        schema="e003-run-v1", kind=sources.kind, source_sha256=sources.sha256,
        cache_sha256=archive.sha256, host_sha256=archive.host_sha256, code=code_fingerprint(),
        mode=args.mode, head=args.head, soft=args.soft, plan=asdict(plan), census=asdict(census),
        runtime=_runtime(device),
    )
    with locked_run(args.run, identity, resume=args.resume) as run_sha:
        state, state_sha = None, None
        if args.resume and (args.run / "latest.json").exists():
            state, state_sha = read_state(args.run, run_sha)
        steps = len(state["losses"]) if state else 0
        if steps > limit:
            raise ValueError("requested stop is earlier than the saved checkpoint")
        if steps < limit:
            def publish(progress):
                step = len(progress["losses"])
                if step % args.checkpoint_every == 0 or step == limit:
                    write_state(args.run, run_sha, progress)

            result = fit(
                sources.manifest, archive, plan, census.weight, args.head, device=device, soft=args.soft,
                resume=state, on_step=publish, stop_at=limit, census=census,
            )
            steps = len(result.step_losses)
            state, state_sha = read_state(args.run, run_sha)
            if len(state["losses"]) != steps:
                raise ValueError("last checkpoint did not capture the final requested step")
    return dict(run_sha256=run_sha, checkpoint_sha256=state_sha, steps=steps, total=len(plan.batches))


def answer(args, sources):
    questions = design_questions(args.questions, args.questions_sha256, sources)
    groups = [(view, tuple(group)) for view, group in groupby(questions, key=lambda q: q.view_id)]
    if len({view for view, _ in groups}) != len(groups):
        raise ValueError("frozen design questions must be grouped in contiguous view order")
    if args.output.exists():
        raise ValueError(f"answers destination already exists: {args.output}")
    originals = {view: sources.image(view, "design") for view, _ in groups}
    Host, host_sha = host_components()
    head = evaluation_head(
        args.run, args.run_sha256, args.checkpoint_sha256, source_sha=sources.sha256,
        host_sha=host_sha, device=torch.device("cpu"),
    )
    host = Host()
    head = head.to(host.device)
    records = []
    for view, group in groups:
        image = load_original_rgb(originals[view], sources.manifest.require(view, "design"))
        records.extend(answers_for_view(host, head, image, group))
    observed = [(row["question_id"], row["divisor"]) for row in records]
    expected = [(q.question_id, divisor) for q in questions for divisor in (1, 3, 8)]
    if observed != expected:
        raise ValueError("generation outputs do not match the frozen question/arm order")
    payload = b"".join(canonical(row) for row in records)
    atomic_bytes(args.output, payload)
    return dict(
        source_sha256=sources.sha256, questions_sha256=args.questions_sha256,
        run_sha256=args.run_sha256, checkpoint_sha256=args.checkpoint_sha256,
        host_sha256=host_sha, output_sha256=sha_bytes(payload), predictions=len(records),
    )


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--manifest", type=Path, required=True)
    command.add_argument("--manifest-sha256", required=True)
    command.add_argument("--data-root", type=Path, required=True)
    stages = command.add_subparsers(dest="stage", required=True)
    cache = stages.add_parser("cache", help="extract and lock frozen train-role feature caches")
    cache.add_argument("--purpose", choices=("smoke", "learning", "small-only"), required=True)
    cache.add_argument("--cache", type=Path, required=True)
    cache.set_defaults(handler=capture)
    learn = stages.add_parser("train", help="train one frozen S0 head or resume its last committed step")
    learn.add_argument("--cache", type=Path, required=True)
    learn.add_argument("--cache-sha256", required=True)
    learn.add_argument("--mode", choices=MODES, required=True)
    learn.add_argument("--head", choices=HEADS, required=True)
    learn.add_argument("--soft", action="store_true")
    learn.add_argument("--run", type=Path, required=True)
    learn.add_argument("--device", default="cuda:0")
    learn.add_argument("--resume", action="store_true")
    learn.add_argument("--checkpoint-every", type=int, default=25)
    learn.add_argument("--stop-at", type=int)
    learn.set_defaults(handler=train)
    score = stages.add_parser("answer", help="generate Full and S0 answers for the design role alone")
    score.add_argument("--questions", type=Path, required=True)
    score.add_argument("--questions-sha256", required=True)
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--run-sha256", required=True)
    score.add_argument("--checkpoint-sha256", required=True)
    score.add_argument("--output", type=Path, required=True)
    score.set_defaults(handler=answer)
    return command


def main():
    command = parser()
    args = command.parse_args()
    try:
        sources = real_sources(args.manifest, args.manifest_sha256, args.data_root)
        result = args.handler(args, sources)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        command.exit(2, f"S0 refused the requested stage: {exc}\n")
    print(canonical(result).decode(), end="")


if __name__ == "__main__":
    main()
