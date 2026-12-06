"""Sequential stage gates. Each GPU command runs in a fresh process."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Event
from dispatch import dispatch, supervise, reserve_card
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


def signature(unit, placement="single"):
    import importlib.metadata as md
    from importlib.util import find_spec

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
        (HERE / "datasets.lock.json").read_text()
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
            placement,
        ]
    )
    sources = [HERE / "llava_entry.py", HERE / "llava_compat.py", HERE / "protocol.py"]
    if placement == "turing-pair":
        sources.append(HERE / "placement.py")
    sources.extend([HERE / name for name in ("weights.lock.json", "datasets.lock.json", "offline_tasks.py")])
    if measure:
        sources.append(HERE / "page_probe.py")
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
        "accelerate", "torchvision",
        "transformers",
        "lmms_eval",
        "Fourier-Compressor",
        "datasets",
    ] + (["calflops"] if target == "counts" else []):
        d = md.distribution(name)
        add([name, d.version, d.read_text("direct_url.json")])
    return h.hexdigest()


def protect_legacy_root(root):
    if root.exists() and any(root.iterdir()) and not (root / "protocol-v2.json").exists():
        raise ValueError(f"Legacy run root is read-only: {root}; choose a fresh --output")


def validate_measurement(path, unit, placement, quick, visible):
    import csv
    import math
    stage, arm, mode, length = unit
    data = read(path / "measurement.json")
    if (data["placement"], data["arm"], data["length"], data["mode"]) != (
            placement, arm, length, "probe" if stage == "probe" else mode):
        raise ValueError(f"Measurement identity mismatch: {path}")
    if placement == "turing-pair" and data["visible_uuids"] != visible:
        raise ValueError(f"Unexpected measured devices: {path}")
    if stage == "measure" and data["profile_kind"] != ("smoke" if quick else "formal"):
        raise ValueError(f"Measurement repetition protocol mismatch: {path}")
    if stage == "measure" and mode != "counts":
        warm, repeat = (1, 3) if quick else (20, 100)
        with (path / "measurement.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != warm + repeat or any(int(r["iteration"]) != i or
                r["warmup"] != str(i < warm) for i, r in enumerate(rows)):
            raise ValueError(f"Incomplete timing records: {path}")
        for k, stat in data["stats"].items():
            if (stat["n"] != repeat or not all(math.isfinite(float(v)) for v in stat.values())
                    or not all(math.isfinite(float(r[k])) for r in rows)):
                raise ValueError(f"Invalid timing samples: {k} in {path}")
    return data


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
            calibration = list(csv.DictReader(f))
        max_gap = max(abs(float(r["delta"])) for r in calibration)
        exceptions = [
            f'{r["task"]} / {r["arm"]} 偏差 {float(r["delta"]):+.2f} pp，按授权列为未对齐。'
            for r in calibration
            if r["alignment"] == "unaligned_authorized"
        ]
        report = [
            "# Fourier-LLaVA 五臂结果",
            "",
            f"设备放置：{next(iter(outcomes.values()))['placement']}。速度比以本表 Vanilla 为基准。",
            "",
            f"校准十格最大绝对偏差 {max_gap:.2f} 个百分点。",
            *exceptions,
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
        help="Authorized GPU indices; timing pins the first available device or ordered pair",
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
    p.add_argument("--placement", choices=("single", "turing-pair"),
                   default=os.environ.get("FOURIER_PLACEMENT", "single"))
    p.add_argument("--min-card-free-mib", type=int, default=9000,
                   help="Estimated per-card admission floor for turing-pair")
    p.add_argument("--quick", action="store_true", help="Vanilla/F144 deployment smoke, isolated output")
    p.add_argument("--allow-vanilla-scienceqa-mismatch", action="store_true",
                   help="Record Vanilla ScienceQA-IMG as unaligned and continue if it exceeds 2 pp")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    offline()
    default_root = "five-arm-turing-pair" if a.placement == "turing-pair" else "five-arm"
    default_root += "-v2" + ("-quick" if a.quick else "")
    root = (a.output or RUNS / default_root).expanduser().resolve()
    if root.is_relative_to(HERE.parents[4]):
        p.error("Choose output outside Git")
    stages = units()[: {1: 2, 2: 4, 3: 6, 4: 7}[a.through]]
    if a.quick:
        stages = [[u for u in group if u[1] in ("vanilla", "f144")] for group in
                  [units()[0], units()[1], units()[-1]]]
    if a.command in ("plan", "status"):
        for group in stages:
            print(group[0][0], len(group), "units")
            for u in group:
                mark = root / key(u) / "done.json"
                if a.command == "plan":
                    print(" ", key(u), f"FOURIER_PLACEMENT={a.placement}",
                          *args_for(u, root / key(u) / "attempt"))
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
    width = 2 if a.placement == "turing-pair" else 1
    if len(cards) < width:
        p.error("turing-pair needs at least two authorized GPU IDs")
    if a.min_card_free_mib <= 0:
        p.error("Specify a positive per-card memory floor")
    protect_legacy_root(root)
    for arm in {u[1] for group in stages for u in group}:
        checkpoint(arm)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "pipeline.lock").open("a")
    import fcntl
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

    devices = {card: query(card, "--query-gpu=uuid,driver_version,name") for card in cards}
    turing = ["2080 Ti" in devices[c] for c in cards]
    if (width == 2 and not all(turing)) or (width == 1 and any(turing)):
        p.error("Use --placement turing-pair with authorized RTX 2080 Ti cards only")
    stamps = {u: signature(u, a.placement) for group in stages for u in group}
    import platform
    from importlib import metadata, util
    from protocol import ASSETS, LOCK
    llava = Path(util.find_spec("llava").origin).parent
    def source_git(*args):
        return subprocess.check_output(["git", "-C", str(llava), *args], text=True).strip()
    if source_git("rev-parse", "HEAD") != "c121f0432da27facab705978f83c4ada465e46fd" or source_git("diff", "HEAD", "--name-only"):
        raise RuntimeError("Unexpected LLaVA checkout or local changes")
    clip_id = "openai/clip-vit-large-patch14-336"
    clip = (ASSETS / "models" / clip_id).resolve(strict=True)
    from prepare_weights import digest
    for name, item in LOCK[clip_id]["files"].items():
        blob = "git_blob" in item
        if digest(clip / name, blob) != item["git_blob" if blob else "sha256"]:
            raise ValueError(f"Unexpected CLIP bytes: {name}")
    if clip.name != LOCK[clip_id]["revision"]:
        raise RuntimeError(f"Unexpected CLIP revision: {clip}")
    identity = dict(schema=2, placement=a.placement, quick=a.quick, host=platform.node(),
                    platforms=sorted({s.partition(",")[2].strip() for s in devices.values()}),
                    packages={p: metadata.version(p) for p in ("torch", "torchvision", "accelerate", "transformers", "datasets")},
                    llava=source_git("rev-parse", "HEAD"), clip=str(clip))
    schema = root / "protocol-v2.json"
    identity["cuda_wheels"] = {d.metadata["Name"]: d.version for d in metadata.distributions()
                               if d.metadata.get("Name", "").startswith("nvidia-")}
    identity["dataset_lock"] = hashlib.sha256((HERE / "datasets.lock.json").read_bytes()).hexdigest()
    identity["asset_lock"] = hashlib.sha256((HERE / "weights.lock.json").read_bytes()).hexdigest()
    if schema.exists() and read(schema) != identity:
        raise ValueError("Changed environment or platform; select a fresh output root")
    atomic(schema, identity)
    subprocess.run([sys.executable, str(HERE / "offline_tasks.py")], check=True)
    outcomes = {}

    def one(u, card):
        box = root / key(u)
        box.mkdir(exist_ok=True)
        mark = box / "done.json"
        stage, arm, target, n = u
        assigned = card.split(",")
        info = " | ".join(devices[c] for c in assigned)
        fingerprint = stamps[u]
        check()
        path = box / str(time.time_ns())
        path.mkdir()
        command = args_for(u, path)
        rec = dict(
            unit=u,
            device=info,
            placement=a.placement,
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
            CUDA_VISIBLE_DEVICES=",".join(devices[c].split(",")[0] for c in assigned),
            FOURIER_PLACEMENT=a.placement,
            FOURIER_MIN_FREE_MIB=str(a.min_card_free_mib),
            FOURIER_SHORT_PROFILE="1" if a.quick else "0",
            FOURIER_NATIVE_SMOKE="1" if stage == "smoke" else "0",
            VTC_ATTEMPT=str(path),
            VTC_TRACE=str(path / "trace.jsonl"),
            TOKENIZERS_PARALLELISM="false",
        )
        if stage == "probe" and width == 2:
            with (path / "topology.txt").open("w") as topology:
                subprocess.run(["nvidia-smi", "topo", "-m"], stdout=topology, stderr=subprocess.STDOUT,
                               timeout=15, check=True)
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
            data = validate_measurement(path, u, a.placement, a.quick, env["CUDA_VISIBLE_DEVICES"].split(","))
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
            if stage == "smoke" and rec["empty_answers"] == n:
                raise RuntimeError(f"All {n} smoke answers empty: {path}")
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
                data = validate_measurement(path, u, a.placement, a.quick, [s.split(",")[0] for s in rec["device"].split(" | ")])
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
        if pinned is not None:
            lookup = {v: k for k, v in devices.items()}
            previous = pinned.split(" | ")
            if len(previous) != width or any(d not in lookup for d in previous):
                raise ValueError(f"Resume timing requires authorized device {pinned}")
            pinned_card = ",".join(lookup[d] for d in previous)
        dispatch(
            pending,
            cards,
            lambda c: not query(c, "--query-compute-apps=pid") and (
                width == 1 or int(query(c, "--query-gpu=memory.free").split()[0]) >= a.min_card_free_mib),
            one,
            check,
            stop,
            serial=stage == "measure",
            pinned=pinned_card,
            width=width,
            reserve=lambda c: reserve_card(Path.home() / ".cache/vtc-gpu-locks" / platform.node(),
                                           devices[c].split(",")[0].strip()),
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
                for arm in {u[1] for u in group}:
                    right = load(Path(outcomes[("smoke", arm, t, 5)]["path"]), t, 5)
                    for i in range(5):
                        pair(left, right, i)
        if stage == "calibrate":
            table = []
            for (s, arm, t, n), r in outcomes.items():
                if s == stage:
                    ref = ANCHORS[t][arm]
                    score = 100 * r["score"]
                    delta = score - ref
                    alignment = "within_tolerance"
                    if abs(delta) > 2:
                        alignment = "unaligned_blocked"
                        if a.allow_vanilla_scienceqa_mismatch and (arm, t) == ("vanilla", "scienceqa_img"):
                            alignment = "unaligned_authorized"
                    table.append(
                        dict(arm=arm, task=t, n=n, paper=ref, score=score, delta=delta,
                             absolute_gap_pp=abs(delta), alignment=alignment)
                    )
            write_csv(root / "calibration.csv", table)
            if any(x["alignment"] == "unaligned_blocked" for x in table):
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
        if stage == "measure" and a.quick:
            for arm in ("vanilla", "f144"):
                for n in (16, 64):
                    clean, segmented = [read(Path(outcomes[("measure", arm, m, n)]["path"]) / "measurement.json") for m in ("clean", "segments")]
                    if clean["tokens"] != segmented["tokens"]:
                        raise ValueError(f"Quick profile token mismatch: {arm}/{n}")
            continue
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
                probe = read(Path(outcomes[("probe", arm, "repo", 1)]["path"]) / "measurement.json")
                for field in ("cache_bytes", "decode_cache_bytes", "visual", "pixels", "prompt", "mask"):
                    if probe[field] != c[field]:
                        raise ValueError(f"SDPA/eager mismatch {arm}/{field}")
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
                        corrected_flops_estimate=c["calflops"] + c["clip_missing_bmm_flops"] + c["fft_only_estimate"],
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
                            instrumented_residual_ms=seg["stats"]["instrumented_wall_ms"]["mean"] - seg["stats"]["segments_ms"]["mean"],
                            instrumentation_drift_ms=seg["stats"]["instrumented_wall_ms"]["mean"] - e2e,
                            continuous_ms=ms(arm, "continuous", 1, "continuous_ms"),
                            prefill_speedup=ms("vanilla", "segments", n, "prefill_ms")
                            / pre,
                            ttft_speedup=ms("vanilla", "clean", 1, "clean_ms") / tt,
                            e2e_speedup=ms("vanilla", "clean", n, "clean_ms") / e2e,
                            **{
                                k + "_bytes_max": v["max"]
                                for k, v in clean["stats"].items()
                                if k.startswith(("cuda0_", "cuda1_")) or k in ("allocated", "reserved", "peak_allocated", "peak_reserved", "delta_allocated", "delta_reserved")
                            },
                        )
                    )
            for c in counts:
                c["raw_relative_gap"] = c["raw_flops"] / 1e12 / c["paper_T"] - 1
                c["check_operator_coverage"] = abs(c["raw_relative_gap"]) > 0.10
            for r in rows:
                r["check_timing_drift"] = abs(r["instrumentation_drift_ms"]) > max(
                    25, 0.1 * r["clean_ms"]
                )
            write_csv(root / "efficiency.csv", rows)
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
