"""Sequential stage gates. Each GPU command runs in a fresh process."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Event
from dispatch import dispatch, supervise
from protocol import ANCHORS, ARMS, HERE, REV, RUNS, TASKS, checkpoint, offline
from quality import diagnosis, load, pair, validate, write_csv


def units():
    pinned = list(ARMS)
    return [
        [("probe", arm, cwd, 1) for arm in pinned for cwd in ("repo", "external")],
        [("smoke", arm, task, 5) for task in TASKS for arm in pinned],
        [
            ("calibrate", arm, task, TASKS[task])
            for arm in pinned[:2]
            for task in ANCHORS
        ],
        [
            ("calibrate", arm, task, TASKS[task])
            for arm in pinned[2:]
            for task in ANCHORS
        ],
        *[
            [("extend", arm, task, TASKS[task]) for arm in pinned]
            for task in ("ocrbench", "docvqa_val")
        ],
        [
            ("measure", arm, mode, n)
            for arm in pinned
            for mode, ns in [
                ("counts", [1]),
                ("continuous", [1]),
                ("clean", [1, 16, 64]),
                ("segments", [16, 64]),
            ]
            for n in ns
        ],
    ]


def key(u):
    return "-".join(map(str, u))


def args_for(u, path):
    stage, arm, target, n = u
    if stage in ("probe", "measure"):
        return [
            sys.executable,
            str(HERE / ("page_probe.py" if stage == "probe" else "measure.py")),
            arm,
            "probe" if stage == "probe" else target,
            str(n),
            str(path / "measurement.json"),
        ]
    args = [
        sys.executable,
        str(HERE / "llava_entry.py"),
        "--model",
        "llava",
        "--model_args",
        f"arm={arm},conv_template=vicuna_v1,attn_implementation=sdpa,use_cache=true",
        "--tasks",
        target,
        "--batch_size",
        "1",
        "--log_samples",
        "--output_path",
        str(path),
    ]
    return args + (["--limit", str(n)] if stage == "smoke" else [])


def signature(unit):
    import importlib.metadata as md
    from importlib.util import find_spec
    from protocol import ASSETS

    stage, arm, target, _ = unit
    measure = stage in ("probe", "measure")
    dataset = (
        "lmms-lab/DocVQA"
        if measure
        else {
            "gqa": "lmms-lab/GQA",
            "docvqa_val": "lmms-lab/DocVQA",
            "ocrbench": "echo840/OCRBench",
            "scienceqa_img": "lmms-lab/ScienceQA",
        }[target]
    )
    manifest = json.loads(
        (ASSETS / "datasets/fourier-llava-snapshots.json").read_text()
    )
    records = [r for r in manifest if r["repo"] == dataset]
    if not records:
        raise ValueError(dataset)
    h = hashlib.sha256()

    def add(value):
        h.update(json.dumps(value, sort_keys=True, default=str).encode() + b"\0")

    add(
        [
            unit,
            args_for(unit, Path("OUTPUT")),
            records,
            REV,
            str(checkpoint(arm).resolve()),
            ARMS[arm],
        ]
    )
    sources = [HERE / "llava_entry.py", HERE / "llava_compat.py", HERE / "protocol.py"]
    if measure:
        sources.extend([HERE / "page_probe.py", HERE / "offline_tasks.py"])
    if stage == "measure":
        sources.append(HERE / "measure.py")
    tasks = Path(find_spec("lmms_eval").origin).parent / "tasks"
    taskdir = tasks / (
        "docvqa"
        if measure or target == "docvqa_val"
        else "scienceqa" if target == "scienceqa_img" else target
    )
    taskname = "docvqa_val" if measure else target
    sources.extend([taskdir / (taskname + ".yaml"), taskdir / "utils.py"])
    if taskname == "docvqa_val":
        sources.append(taskdir / "_default_template_docvqa_yaml")
    for file in sources:
        add([file.name, hashlib.sha256(file.read_bytes()).hexdigest()])
    for name in [
        "torch",
        "transformers",
        "lmms_eval",
        "Fourier-Compressor",
        "datasets",
    ] + (["calflops"] if target == "counts" else []):
        d = md.distribution(name)
        add([name, d.version, d.read_text("direct_url.json")])
    return h.hexdigest()


def atomic(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(p)


def read(p):
    return json.loads(p.read_text())


def closeout(root, outcomes, eff, counts, fingerprint):
    from shutil import copyfile
    from tempfile import TemporaryDirectory

    compact = HERE / "summaries"
    compact.mkdir(exist_ok=True)
    target = compact / fingerprint[:16]
    if target.exists():
        previous = read(target / "manifest.json")
        if previous["run_root"] != str(root):
            raise ValueError(f"Summary already exists: {target}")
        return
    with TemporaryDirectory(dir=compact) as temp:
        stage = Path(temp) / "summary"
        stage.mkdir()
        sources = [
            root / "calibration.csv",
            root / "efficiency.csv",
            root / "counts.csv",
            *root.glob("*-strata.csv"),
            *root.glob("*-top25.json"),
            *root.glob("*-summary.json"),
        ]
        for src in sources:
            copyfile(src, stage / src.name)
        import csv

        with (root / "calibration.csv").open() as f:
            max_gap = max(abs(float(r["delta"])) for r in csv.DictReader(f))
        report = [
            "# Fourier-LLaVA 五臂结果",
            "",
            f"校准十格最大绝对偏差 {max_gap:.2f} 个百分点。",
            "",
            "| 臂 | OCRBench 原生总分 / 1000 | DocVQA ANLS ×100 | 16-token 端到端加速 |",
            "|---|---:|---:|---:|",
        ]
        for arm in ARMS:
            score = lambda t: outcomes[("extend", arm, t, TASKS[t])]["score"]
            speed = next(
                row["e2e_speedup"]
                for row in eff
                if row["arm"] == arm and row["n"] == 16
            )
            report.append(
                f'| {arm} | {1000*score("ocrbench"):.0f} | {100*score("docvqa_val"):.2f} | {speed:.2f}× |'
            )
        report.extend(
            [
                "",
                f"原始运行目录：{root}。分段与干净时间的残差见 efficiency.csv，算子覆盖告警见 counts.csv。",
            ]
        )
        (stage / "REPORT.md").write_text("\n".join(report) + "\n")
        atomic(
            stage / "manifest.json",
            dict(
                run_root=str(root),
                fingerprint=fingerprint,
                units=len(outcomes),
                devices=sorted({r["device"] for r in outcomes.values()}),
            ),
        )
        stage.rename(target)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["plan", "run", "resume", "status"])
    p.add_argument(
        "--gpus",
        help="Comma-separated allocated GPU indices; timing pins the first available card",
    )
    p.add_argument(
        "--wall-hours",
        type=float,
        help="Authorization wall-clock limit for this invocation",
    )
    p.add_argument(
        "--min-free-gib", type=float, help="Minimum free GiB on the run filesystem"
    )
    p.add_argument(
        "--stall-minutes",
        type=float,
        default=30,
        help="Maximum time without child output progress",
    )
    p.add_argument("--through", type=int, choices=range(1, 5), default=4)
    p.add_argument("--output", type=Path, default=RUNS / "five-arm")
    a = p.parse_args()
    offline()
    root = a.output.expanduser().resolve()
    if root.is_relative_to(HERE.parents[3]):
        p.error("Choose output outside Git")
    stages = units()[: {1: 2, 2: 4, 3: 6, 4: 7}[a.through]]
    if a.command in ("plan", "status"):
        for group in stages:
            print(group[0][0], len(group), "units")
            for u in group:
                mark = root / key(u) / "done.json"
                if a.command == "plan":
                    print(" ", key(u), *args_for(u, root / key(u) / "attempt"))
                else:
                    attempts = sorted((root / key(u)).glob("*/started.json"))
                    state = "completed" if mark.exists() else "pending"
                    if not mark.exists() and attempts:
                        hb = attempts[-1].parent / "heartbeat.json"
                        exit_file = attempts[-1].parent / "exit.json"
                        if exit_file.exists():
                            outcome = read(exit_file)
                            state = outcome.get("error") or (
                                "awaiting validation"
                                if outcome.get("code") == 0
                                else "failed"
                            )
                        elif hb.exists() and time.time() - hb.stat().st_mtime < 15:
                            live = read(hb)
                            state = f"running; child output unchanged for {live.get('idle_seconds',0):.0f}s"
                        else:
                            state = "incomplete"
                    print(" ", key(u), state)
        return
    if not a.gpus:
        p.error("Explicit GPU allocation required")
    cards = a.gpus.split(",")
    if len(set(cards)) != len(cards) or not all(i.isdigit() for i in cards):
        p.error("Invalid GPU list")
    for arm in ARMS:
        checkpoint(arm)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "pipeline.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    import shutil

    deadline = (
        time.monotonic() + 3600 * a.wall_hours if a.wall_hours is not None else None
    )

    def budget():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Authorized wall clock exhausted")
        if (
            a.min_free_gib is not None
            and shutil.disk_usage(root).free < a.min_free_gib * 2**30
        ):
            raise OSError("Run filesystem free-space floor reached")

    budget()
    stop = Event()
    if a.stall_minutes <= 0:
        p.error("--stall-minutes must be positive")

    def check():
        budget()
        if stop.is_set():
            raise RuntimeError("Another worker stopped")

    def query(card, field):
        return subprocess.check_output(
            ["nvidia-smi", "-i", card, field, "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()

    devices = {card: query(card, "--query-gpu=uuid,driver_version") for card in cards}
    stamps = {u: signature(u) for group in stages for u in group}
    outcomes = {}

    def one(u, card):
        box = root / key(u)
        box.mkdir(exist_ok=True)
        mark = box / "done.json"
        stage, arm, target, n = u
        info = devices[card]
        fingerprint = stamps[u]
        check()
        path = box / str(time.time_ns())
        path.mkdir()
        command = args_for(u, path)
        rec = dict(
            unit=u,
            device=info,
            path=str(path),
            command=command,
            fingerprint=fingerprint,
            started=time.time(),
            lmms_commit=REV,
            arm_checkpoint=str(checkpoint(arm).resolve()),
            git_head=subprocess.check_output(
                ["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True
            ).strip(),
        )
        atomic(path / "started.json", rec)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=card,
            VTC_TRACE=str(path / "trace.jsonl"),
            TOKENIZERS_PARALLELISM="false",
        )
        with (path / "run.log").open("w") as log:
            child = subprocess.Popen(
                command,
                cwd=path if target == "external" else HERE,
                env=env,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
            supervise(child, path, check, atomic, 60 * a.stall_minutes)
        if stage in ("measure", "probe"):
            data = read(path / "measurement.json")
            assert data["arm"] == arm and data["mode"] == (
                "probe" if stage == "probe" else target
            )
            if stage == "probe":
                assert (
                    data["visual"] == ARMS[arm]
                    and data["decode_cache_bytes"] > data["cache_bytes"]
                )
        else:
            rec["score"] = validate(path, target, n, rec)
        rec["ended"] = time.time()
        atomic(mark, rec)
        outcomes[u] = rec

    for group in stages:
        stage = group[0][0]
        pending = []
        pinned = None
        for u in group:
            mark = root / key(u) / "done.json"
            if not mark.exists():
                pending.append(u)
                continue
            if a.command == "run":
                raise ValueError(f"Existing output; use resume: {mark}")
            rec = read(mark)
            if rec.get("fingerprint") != stamps[u]:
                mark.rename(mark.with_name(f"superseded-{time.time_ns()}.json"))
                pending.append(u)
                continue
            path = Path(rec["path"])
            if stage in ("probe", "measure"):
                data = read(path / "measurement.json")
                if data["arm"] != u[1] or data["mode"] != (
                    "probe" if stage == "probe" else u[2]
                ):
                    raise ValueError(f"Wrong result: {path}")
                if stage == "measure":
                    if pinned is not None and pinned != rec["device"]:
                        raise ValueError("Mixed timing devices")
                    pinned = rec["device"]
            else:
                rec["score"] = validate(path, u[2], u[3], rec)
            outcomes[u] = rec
        pinned_card = None
        if pending and pinned is not None:
            pinned_card = next((c for c in cards if devices[c] == pinned), None)
            if pinned_card is None:
                raise ValueError(f"Resume timing requires authorized device {pinned}")
        dispatch(
            pending,
            cards,
            lambda c: not query(c, "--query-compute-apps=pid"),
            one,
            check,
            stop,
            serial=stage == "measure",
            pinned=pinned_card,
        )
        if stage == "probe":
            baseline = read(Path(outcomes[group[0]]["path"]) / "measurement.json")
            for u in group:
                m = read(Path(outcomes[u]["path"]) / "measurement.json")
                assert all(
                    m[k] == baseline[k] for k in ("pixels", "prompt", "mask", "size")
                )
        if stage == "smoke":
            for t in TASKS:
                left = load(Path(outcomes[("smoke", "vanilla", t, 5)]["path"]), t, 5)
                for arm in ARMS:
                    right = load(Path(outcomes[("smoke", arm, t, 5)]["path"]), t, 5)
                    for i in range(5):
                        pair(left, right, i)
        if stage == "calibrate":
            table = []
            for (s, arm, t, n), r in outcomes.items():
                if s == stage:
                    ref = ANCHORS[t][arm]
                    score = 100 * r["score"]
                    table.append(
                        dict(arm=arm, task=t, paper=ref, score=score, delta=score - ref)
                    )
            write_csv(root / "calibration.csv", table)
            if any(abs(x["delta"]) > 2 for x in table):
                raise RuntimeError("Calibration exceeds 2 pp: see calibration.csv")
        if stage == "extend":
            for t in sorted({u[2] for u in group}):
                diagnosis(
                    t,
                    {
                        arm: Path(outcomes[(stage, arm, t, TASKS[t])]["path"])
                        for arm in ARMS
                    },
                    root,
                )
        if stage == "measure":
            from offline_tasks import native

            page_index = [
                str(x) for x in native("docvqa_val").test_docs()["questionId"]
            ].index("56438")

            def measurement(arm, mode, n):
                return read(
                    Path(outcomes[(stage, arm, mode, n)]["path"]) / "measurement.json"
                )

            rows = []
            counts = []
            for arm in ARMS:
                c = measurement(arm, "counts", 1)
                extended = Path(
                    outcomes[("extend", arm, "docvqa_val", TASKS["docvqa_val"])]["path"]
                )
                with (extended / "trace.jsonl").open() as trace:
                    ref = next(
                        r for r in map(json.loads, trace) if r["doc_id"] == page_index
                    )
                assert all(ref[k] == c[k] for k in ("pixels", "prompt", "mask"))
                counts.append(
                    dict(
                        arm=arm,
                        raw_flops=c["calflops"],
                        clip_bmm_flops=c["clip_missing_bmm_flops"],
                        raw_plus_clip=c["calflops"] + c["clip_missing_bmm_flops"],
                        fft_only_estimate=c["fft_only_estimate"],
                        fft=c["fft"],
                        paper_T={576: 8.54, 256: 4.30, 144: 2.81, 64: 1.75, 36: 1.38}[
                            ARMS[arm]
                        ],
                        cache_bytes=c["cache_bytes"],
                        one_decode_cache_bytes=c["decode_cache_bytes"],
                    )
                )
                for n in (16, 64):
                    seg = measurement(arm, "segments", n)
                    clean = measurement(arm, "clean", n)
                    assert (
                        seg["tokens"] == clean["tokens"]
                        and seg["pixels"] == clean["pixels"]
                        and seg["prompt"] == clean["prompt"]
                    )

                    def ms(arm, mode, length, k):
                        return measurement(arm, mode, length)["stats"][k]["mean"]

                    tt = ms(arm, "clean", 1, "clean_ms")
                    e2e = clean["stats"]["clean_ms"]["mean"]
                    pre = seg["stats"]["prefill_ms"]["mean"]
                    vit = seg["stats"]["vit_ms"]["mean"]
                    rows.append(
                        dict(
                            arm=arm,
                            n=n,
                            clean_ms=e2e,
                            ttft_ms=tt,
                            prefill_ms=pre,
                            compressor_ms=seg["stats"]["compressor_ms"]["mean"],
                            tpot_ms=seg["stats"]["tpot_ms"]["mean"],
                            vision_over_ttft=vit / tt,
                            residual_ms=e2e - seg["stats"]["segments_ms"]["mean"],
                            continuous_ms=ms(arm, "continuous", 1, "continuous_ms"),
                            prefill_speedup=ms("vanilla", "segments", n, "prefill_ms")
                            / pre,
                            ttft_speedup=ms("vanilla", "clean", 1, "clean_ms") / tt,
                            e2e_speedup=ms("vanilla", "clean", n, "clean_ms") / e2e,
                        )
                    )
            write_csv(root / "efficiency.csv", rows)
            for c in counts:
                c["raw_relative_gap"] = c["raw_flops"] / 1e12 / c["paper_T"] - 1
                c["check_operator_coverage"] = abs(c["raw_relative_gap"]) > 0.10
            for r in rows:
                r["check_timing_drift"] = abs(r["residual_ms"]) > max(
                    25, 0.1 * r["clean_ms"]
                )
            write_csv(root / "counts.csv", counts)
            digest = hashlib.sha256()
            for path in (
                sorted(root.glob("*.csv"))
                + sorted(root.glob("*-summary.json"))
                + sorted(root.glob("*-top25.json"))
            ):
                digest.update(path.read_bytes())
            for u in sorted(outcomes):
                digest.update(str(outcomes[u]["path"]).encode())
            closeout(root, outcomes, rows, counts, digest.hexdigest())


if __name__ == "__main__":
    main()
