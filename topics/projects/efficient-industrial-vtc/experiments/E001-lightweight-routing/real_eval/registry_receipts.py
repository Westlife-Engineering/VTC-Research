"""Validate closed launcher receipts without loading models, images or predictions."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import json
import math
import re
import shlex

from ivt.spec import BASELINE, E1, ROOT, digest, sha


E2 = E1.parent / "E002-defect-context"
EXPERIMENTS = {"E001": E1, "E002": E2}
RESIDUAL = "diagnostics.residual"
RESIDUAL_DESIGN = "diagnostics.residual_design"
RESIDUAL_REPLAY = "diagnostics.residual_replay"
EPOCH_PROBE = "diagnostics.epoch_probe"
AUX_NAMESPACES = {RESIDUAL: "E002/residual-design", RESIDUAL_DESIGN: "E002/residual-design",
                  RESIDUAL_REPLAY: "E002/residual-design", EPOCH_PROBE: "E002/epoch-design"}
JOB_NAMESPACES = {*EXPERIMENTS, *AUX_NAMESPACES.values()}
MODULES = {
    "real_eval.quality": ("E001", "inference", "REAL-RUN.md"),
    "real_eval.timing": ("E001", "evaluation", "REALTIME.md"),
    "realbank.build": ("E001", "evaluation", "REALBANK.md"),
    "diagnostics.runner": ("E002", "inference", "PILOT.md"),
    "diagnostics.controls": ("E002", "inference", "CONTROLS.md"),
    "diagnostics.graph_b1": ("E002", "evaluation", "GRAPH.md"),
    RESIDUAL: ("E002", "inference", "RESIDUAL.md"),
    RESIDUAL_DESIGN: ("E002", "inference", "RESIDUAL-DESIGN.md"),
    RESIDUAL_REPLAY: ("E002", "inference", "RESIDUAL-DESIGN.md"),
    EPOCH_PROBE: ("E002", "inference", "EPOCH-RUN.md"),
}
REPO_URL = "https://github.com/Westlife-Engineering/VTC-Research"
REVISION = "6713deac4c5fb286c2139b2d674258a25af5ddde"
DATASET = f"Real-IAD@{REVISION}"
DESIGN_SHA = "23aef23296a2e2b0ec73b70846a14428c8dfc94c66ac2acdbcd7ab59b6cce256"
LOCK_SHA = "3635c7f0c9255b3b1e0087c3b65d452e2e3b167b0387df11bfd7a6947b6a9abf"
CATALOG_SHA = "f99d73e3b2cce6613627473c97d7a2068556b41db986c99571e7e56f773c40da"
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-gpu41-[0-9a-f]{32}")
HASH = re.compile(r"[0-9a-f]{64}")
BANK_LINE = re.compile(
    r"([a-z0-9_]+) (?:retained|[0-9]+ references, [0-9]+ normal probes, [0-9]+ bytes, manifest) ([0-9a-f]{64})"
)
TIMING_SCHEMA = "realiad-e001-timing-v1"
GRAPH_COUNTS = dict(initial=2805, repeat=2256, uncached=24)
ARCHIVE = "bank.safetensors"
S0_FINAL = "1c7644a088b819288b5350810f60edbe68c4a705fa7aa93efb1510682b893e67"
AUX_CAL = "3ab65ab2c575d1b63607988017c2f3abe38bbd43bd711b6010fcbcd054097146"
AUX_HOST = "efb8160a5a8f4d3973d95e8664c75e38405967f8fa9968aabb8550c0b638da09"
RESIDUAL_SCHEMA = "e002-design-quick-residual-v1"
RESIDUAL_DESIGN_SCHEMA = "e002-residual-rest-v1"
RESIDUAL_DESIGN_PARTS = 16
RESIDUAL_DESIGN_PAIRS = 92
RESIDUAL_REPLAY_SCHEMA = "e002-residual-cross-replay-v1"
RESIDUAL_REPLAY_REQUESTS = "e002-residual-cross-requests-v1"
EPOCH_SCHEMA = "e002-design-mllm-checkpoint-v1"
EPOCH_PAIRS = 96
EPOCH_ARMS = [["full", 0, 1]]
EPOCH_CHECKPOINTS = {}
for head, recall in (("pointwise", 7), ("local", 7), ("global", 9)):
    for epoch, choice in ((4, "validation_best"), (recall, "recall_best"), (20, "epoch_20"), (140, "terminal")):
        EPOCH_CHECKPOINTS[f"{head}-{epoch:03d}"] = (head, epoch, choice, 20 if epoch <= 20 else 140)
        EPOCH_ARMS.extend([[head, epoch, 3], [head, epoch, 8]])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def uri(path):
    return "ssh://gpu41" + str(path)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def fingerprint(value):
    return isinstance(value, str) and HASH.fullmatch(value) is not None


def path_below(root, name):
    rel = Path(name)
    require(not rel.is_absolute() and ".." not in rel.parts, f"invalid evidence path {name}")
    path = root / rel
    require(path.resolve() == path, f"noncanonical evidence path {path}")
    return path


def read_object(path):
    data = json.loads(path.read_bytes())
    require(isinstance(data, dict), f"expected object at {path}")
    return data


def proof(path, expected=None):
    size = path.stat().st_size
    actual = sha(path)
    require(expected is None or expected == actual, f"digest mismatch at {path}")
    return dict(uri=uri(path), sha256=actual, size_bytes=size, retention="key", state="available")


def args_after(cmd, key):
    return [cmd[i + 1] for i, token in enumerate(cmd[:-1]) if token == key]


def option(cmd, key, default=None):
    values = args_after(cmd, key)
    require(len(values) <= 1, f"duplicate option {key}")
    return next(iter(values), default)


@dataclass
class Job:
    folder: Path
    request: dict
    exit: dict
    evidence: dict = field(default_factory=dict)
    snapshot: dict = field(default_factory=dict)
    pins: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)

    @property
    def files(self):
        return self.exit["files"]

    @property
    def module(self):
        return self.request["module"]

    @property
    def run_id(self):
        return self.folder.name

    def artifact(self, name, expected=None, *, readback=True):
        size, recorded = self.files[name]
        path = path_below(self.folder, name)
        require(type(size) is int and size >= 0 and fingerprint(recorded)
                and path.stat().st_size == size and (expected is None or expected == recorded),
                f"launcher artifact mismatch at {path}")
        if readback and name not in self.evidence:
            self.evidence[name] = proof(path, recorded)
        return path

    def json(self, name, expected=None):
        return read_object(self.artifact(name, expected))

    @property
    def source(self):
        experiment = EXPERIMENTS[MODULES[self.module][0]]
        return (experiment / (self.module.replace(".", "/") + ".py")).relative_to(ROOT).as_posix()

    @property
    def command(self):
        q = self.request
        env = [f"CUDA_VISIBLE_DEVICES={q['device']}", f"IVT_GPU={q['device']}",
               f"REAL_OUTPUT={self.folder / 'output'}"]
        return "cd " + shlex.quote(q["cwd"]) + " && env " + shlex.join([*env, *q["cmd"]])


def auxiliary_request(job):
    args = job.request["cmd"][job.request["cmd"].index("-m") + 2:]
    tag = job.request["tag"]
    if job.module == RESIDUAL:
        require(len(args) >= 2 and args[0] == "run" and args[1] in ("local", "global")
                and args[2:] in ([], ["--verified-graph"]) and tag == f"quick-{args[1]}",
                f"invalid residual launcher request for {job.run_id}")
        return dict(role="design", scope="quick", head=args[1], verified_graph=bool(args[2:]))
    if job.module == RESIDUAL_DESIGN:
        require(len(args) == 3 and args[0] == "run" and args[1] in ("local", "global")
                and re.fullmatch(r"0|[1-9][0-9]*", args[2]),
                f"invalid residual design launcher request for {job.run_id}")
        head, index = args[1], int(args[2])
        require(index < RESIDUAL_DESIGN_PARTS and tag == f"rest-{head}-{index:02d}",
                f"invalid residual design launcher tag or part for {job.run_id}")
        return dict(role="design", scope="rest", head=head, index=index, total=RESIDUAL_DESIGN_PARTS,
                    verified_graph=True)
    if job.module == RESIDUAL_REPLAY:
        require(len(args) == 5 and args[0] == "run" and args[1] == "--requests" and Path(args[2]).is_absolute()
                and args[3] == "--sha256" and fingerprint(args[4]) and tag == "cross-replay",
                f"invalid cross-replay launcher request for {job.run_id}")
        return dict(role="design", scope="cross-replay", requests_sha256=args[4], verified_graph=True)
    first, last = int(option(args, "--first-pair", "-1")), int(option(args, "--last-pair", "-1"))
    require(0 <= first < last <= EPOCH_PAIRS and args == ["run", "--first-pair", str(first), "--last-pair", str(last)]
            and tag == f"pairs-{first:02d}-{last:02d}", f"invalid epoch launcher request for {job.run_id}")
    return dict(role="design", scope="all", pairs=[first, last], verified_graph=True)


def load_job(root, namespace, run_id):
    require(namespace in JOB_NAMESPACES and RUN_ID.fullmatch(run_id), f"invalid Real-IAD Run {run_id}")
    folder = path_below(root, f"{namespace}/real-jobs/{run_id}")
    request = read_object(path_below(folder, "request.json"))
    exit_file = path_below(folder, "exit.json")
    require(exit_file.is_file(), f"launcher exit receipt absent for {run_id}")
    closed = read_object(exit_file)
    module = request["module"]
    require(module in MODULES and AUX_NAMESPACES.get(module, MODULES[module][0]) == namespace,
            f"unsupported module {module} for launcher namespace {namespace}")
    require(request["run_id"] == closed["run_id"] == run_id and request["experiment"] == namespace,
            f"launcher identity mismatch for {run_id}")
    cmd = request["cmd"]
    require(isinstance(cmd, list) and all(isinstance(part, str) for part in cmd)
            and "-m" in cmd and option(cmd, "-m") == module
            and re.fullmatch(r"[a-zA-Z0-9_-]+", request["tag"])
            and re.fullmatch(r"[0-9a-f]{40}", request["git"])
            and re.fullmatch(r"GPU-[0-9a-f-]+", request["device"])
            and type(request["index"]) is int and request["index"] in range(8),
            f"unrecognized launcher request for {run_id}")
    require(type(closed["rc"]) is int and type(closed["conflict"]) is bool
            and all(number(v) for v in (closed["seconds"], closed["end"], request["start"]))
            and closed["seconds"] == closed["end"] - request["start"] and closed["seconds"] > 0,
            f"invalid launcher exit for {run_id}")
    job = Job(folder, request, closed, evidence={"exit.json": proof(exit_file)})
    job.artifact("request.json")
    job.snapshot = job.json("snapshot.json")
    require(digest(job.snapshot) == request["source"], f"snapshot identity mismatch for {run_id}")
    sources = [job.source, (E1 / "real_eval/job.py").relative_to(ROOT).as_posix()]
    if module in AUX_NAMESPACES:
        directory = Path(job.source).parent
        sources.extend(str(directory / name) for name in ("runner.py", "editplan.py", "operators.py"))
        job.context.update(auxiliary_request(job))
        if job.context["verified_graph"]:
            sources.extend(str(directory / name) for name in ("graph_b1.py", "accelerated.py"))
        if module == EPOCH_PROBE:
            sources.extend(str(directory / name) for name in ("epoch_io.py", "residual.py"))
        if module in (RESIDUAL_DESIGN, RESIDUAL_REPLAY):
            sources.extend(str(directory / name) for name in
                           ("epoch_probe.py", "geometry.py", "host_records.py", "panel.py", "residual.py"))
        training = (E2.parent / "E003-real-iad-scorer").relative_to(ROOT)
        if module == RESIDUAL_REPLAY:
            sources.append(str(directory / "residual_design.py"))
            sources.extend(str(training / name) for name in ("s0/e001.py", "s0/records.py"))
        else:
            sources.extend(str(training / name) for name in ("valgate.py", "s0/fit4096.py", "s0/head.py"))
    for rel in sources:
        require(fingerprint(job.snapshot[rel]), f"invalid source digest for {rel}")
        proof(path_below(folder / "source", rel), job.snapshot[rel])
    for name in ("pip.freeze", "s2prune.diff", "assets.json"):
        require(fingerprint(job.snapshot[name]), f"invalid provenance digest for {name}")
        path = path_below(root / "provenance", name)
        job.pins[name] = proof(path, job.snapshot[name])
    require(read_object(root / "provenance/assets.json")["model"] == BASELINE,
            "launcher model differs from frozen Qwen2.5-VL revision")
    for name in ("tracked.diff", "output.log", "monitor.csv"):
        job.artifact(name)
    for name in ("--panel-sha256", "--calibration-sha256", "--prelock-sha256", "--final-sha256", "--pilot-run"):
        value = option(job.request["cmd"], name)
        if value is not None:
            check = RUN_ID.fullmatch(value) if name == "--pilot-run" else fingerprint(value)
            require(check, f"invalid requested {name} for {run_id}")
            job.context[name[2:].replace("-", "_")] = value
    return job


def bind_protocol(job, summary, schema):
    require(fingerprint(summary["protocol_sha256"]), "missing protocol digest")
    data = job.json("output/protocol.json", summary["protocol_sha256"])
    require(data["schema"] == schema, f"unexpected protocol schema for {job.run_id}")
    for key in ("calibration_sha256", "prelock_sha256"):
        if key in job.context:
            require(data.get(key) == job.context[key], f"protocol differs from requested {key}")
    if "cohort_sha256" in data:
        expected = job.context.get("panel_sha256", DESIGN_SHA)
        require(data["cohort_sha256"] == expected, f"unexpected cohort for {job.run_id}")
    return data


def output_count(summary, key, run_id):
    count = summary[key]
    require(type(count) is int and count > 0, f"empty or invalid {key} for {run_id}")
    return count


def check_quality(job, summary):
    cmd = job.request["cmd"]
    scope = option(cmd, "--scope")
    proj = option(cmd, "--proj", "both")
    group = "calibration" if scope == "calibration" else ("control" if "--controls" in cmd else "original")
    arms = ["full"]
    if "--arms" in cmd:
        arms = []
        for arg in cmd[cmd.index("--arms") + 1:]:
            if arg.startswith("--"):
                break
            arms.append(arg)
    require(summary["cohort_sha256"] == DESIGN_SHA
            and summary["scope"] == scope and summary["group"] == group
            and (summary["index"], summary["total"], summary["edge"])
            == (int(option(cmd, "--index", "0")), int(option(cmd, "--total", "1")), int(option(cmd, "--edge", "672")))
            and summary["projections"] == (["last", "all"] if proj == "both" else [proj])
            and summary["arms"] == arms and summary["names"] and fingerprint(summary["outputs_sha256"]),
            f"unexpected quality scope for {job.run_id}")
    job.artifact("output/answers.jsonl.gz", summary["outputs_sha256"])
    return {**{k: summary[k] for k in ("group", "scope", "cohort_sha256", "index", "total",
                                       "edge", "arms", "projections")},
            "images": len(summary["names"]), "requests": output_count(summary, "requests", job.run_id)}


def check_timing(job, summary):
    data = bind_protocol(job, summary, TIMING_SCHEMA)
    keys = ("scope", "edge", "shard", "candidate", "projection", "suite", "lengths", "direction", "role")
    require(summary["schema"] == TIMING_SCHEMA and summary["gpu"] == job.request["device"]
            and data["design_sha256"] == DESIGN_SHA
            and (data["model"], data["dtype"], data["attention"], data["tf32"], data["batch"])
            == (BASELINE, "bfloat16", "sdpa", False, 1), f"timing protocol mismatch for {job.run_id}")
    lengths = data["lengths"]
    require(lengths and lengths == [n for n in (1, 8, 0) if n in lengths]
            and output_count(summary, "rows", job.run_id)
            == len(lengths) * (len(data["timed"]) + len(data["warm"])),
            f"timing row counts differ from protocol for {job.run_id}")
    expected = {"timing.jsonl.gz"}
    if 0 in lengths and data["suite"] == "wall":
        expected.add("natural-first-bf16.bin.gz")
    if data.get("setup_full_requests"):
        expected.add("setup.json")
    require(set(summary["files"]) == expected, "unexpected timing artifact set")
    for name, fp in summary["files"].items():
        # The accepted pair checker already read the full first-logit stream.
        require(fingerprint(fp), f"missing timing digest for {name}")
        job.artifact("output/" + name, fp, readback=name != "natural-first-bf16.bin.gz")
    require(set(summary["clean"]) == {str(n) for n in lengths}, "missing timing health results")
    for n in lengths:
        health = job.json(f"output/health-{n}.json")
        require(type(health["clean"]) is bool and summary["clean"][str(n)] is health["clean"],
                "timing health disagrees with summary")
    return {**{k: data[k] for k in keys}, "cohort_sha256": data["design_sha256"],
            "rows": summary["rows"], "clean": summary["clean"], "affinity": summary["affinity"],
            "setup_full_requests": data.get("setup_full_requests", 0)}


def check_views(job, summary, protocol, *, epoch=False):
    views = summary["images"]
    require(views and [item["view_id"] for item in views] == protocol["names"]
            and len(set(protocol["names"])) == len(views), f"incomplete diagnostic panel for {job.run_id}")
    seen, counts = set(), Counter()
    for i, view in enumerate(views):
        require(job.json(f"output/view-{i:03d}.json") == view, "diagnostic view differs from summary")
        questions = output_count(view, "questions", job.run_id)
        specs = [view["artifact"]] if epoch else view["artifacts"]
        require(epoch or len(specs) == questions + 1,
                "diagnostic view missing artifacts")
        output_count(view, "initial", job.run_id)
        for item in specs:
            name = item["name"]
            require(Path(name).name == name and name.endswith(".json.gz") and name not in seen
                    and fingerprint(item["sha256"])
                    and (not epoch or name == digest(view["view_id"])[:32] + "-epoch.json.gz"),
                    f"invalid or repeated diagnostic artifact {name}")
            seen.add(name)
            path = job.artifact("output/" + name, item["sha256"])
            require(path.stat().st_size == item["bytes"], f"diagnostic output size mismatch at {path}")
        counts.update({k: view[k] for k in ("initial", "repeats", "uncached", "questions")})
    return len(views), dict(counts)


def check_replay(job, protocol, summary, counts, expected, peak, *, allow_eager_only=False):
    graph = protocol.get("graph")
    stats = summary.get("graph")
    require(expected == bool(graph) == bool(stats), "runner backend mismatch")
    if graph:
        source = Path(job.source).parent
        graph_calls = stats["routes"].get("graph", 0)
        layout_check = (graph_calls > 0 and stats["eager_layouts"]) or (
            allow_eager_only and graph_calls == 0 and not stats["eager_layouts"])
        require(RUN_ID.fullmatch(graph["job"]) and fingerprint(graph["exit_sha256"])
                and fingerprint(graph["validation_sha256"])
                and graph["engine_sha256"] == job.snapshot[str(source/"graph_b1.py")]
                and graph["adapter_sha256"] == job.snapshot[str(source/"accelerated.py")]
                and layout_check
                and sum(stats["routes"].values()) == counts["initial"] + counts["repeats"]
                and max(stats["peak_device_bytes"], peak) < 22_000_000_000,
                "unverified offline graph replay")
        return dict(graph_proof=graph, graph_routes=stats["routes"], eager_checks=len(stats["eager_layouts"]))
    return {}


def auxiliary_peak(job, summary):
    peak = summary["peak_reserved"]
    require(type(peak) is int and type(summary["peak_allocated"]) is int
            and 0 < summary["peak_allocated"] <= peak, "invalid auxiliary GPU memory accounting")
    return max(peak, job.exit["peak"])


def check_runner(job, summary):
    protocol = bind_protocol(job, summary, "real-iad-e002-interventions-v1")
    cmd = job.request["cmd"]
    require(protocol["scope"] == option(cmd, "--scope")
            and (protocol["index"], protocol["total"]) == (int(option(cmd, "--index", "0")),
                                                           int(option(cmd, "--total", "1")))
            and protocol["sealed"] is ("prelock_sha256" in job.context)
            and protocol["projection"] == "last" and fingerprint(protocol["host_sha256"]),
            "intervention protocol does not match the launcher request")
    if "final_sha256" in job.context:
        require(protocol["s0"]["final_sha256"] == job.context["final_sha256"],
                "intervention used another S0 checkpoint")
    views, counts = check_views(job, summary, protocol)
    extra = check_replay(job, protocol, summary, counts, "--verified-graph" in cmd, job.exit["peak"])
    return {**{k: protocol[k] for k in ("scope", "cohort_sha256", "sealed", "index", "total",
                                      "selectors", "projection", "s0", "host_sha256")},
            "views": views, "counts": counts, **extra}


def check_auxiliary(job, summary):
    epoch = job.module == EPOCH_PROBE
    rest = job.module == RESIDUAL_DESIGN
    schema = {EPOCH_PROBE: EPOCH_SCHEMA, RESIDUAL: RESIDUAL_SCHEMA,
              RESIDUAL_DESIGN: RESIDUAL_DESIGN_SCHEMA}[job.module]
    protocol = bind_protocol(job, summary, schema)
    require(summary["schema"] == schema
            and (protocol["role"], protocol["scope"], protocol["projection"], protocol["cohort_sha256"],
                 protocol["host_sha256"], protocol["calibration_sha256"])
            == ("design", job.context["scope"], "last", DESIGN_SHA, AUX_HOST, AUX_CAL)
            and all(number(protocol[key]) for key in ("threshold", "band")) and protocol["band"] >= 0,
            f"unexpected E002 design protocol for {job.run_id}")
    context = {key: protocol[key] for key in ("cohort_sha256", "projection", "host_sha256", "calibration_sha256",
                                              "threshold", "band")}
    views, counts = check_views(job, summary, protocol, epoch=epoch)
    peak = auxiliary_peak(job, summary)
    for row in summary["images"]:
        initial, repeats, uncached = (row[key] for key in ("initial", "repeats", "uncached"))
        require(type(repeats) is int and 0 <= repeats <= initial * 3 and repeats % 3 == 0
                and type(uncached) is int and 0 <= uncached <= initial,
                f"invalid per-view generation counts for {job.run_id}")
        if epoch:
            require(initial == row["questions"] * len(EPOCH_ARMS)
                    and repeats % (3 * len(EPOCH_ARMS)) == 0 and uncached in (0, len(EPOCH_ARMS)),
                    "epoch generation counts differ from the frozen arm roster")
        else:
            prefix = digest(row["view_id"])[:32]
            kinds = ("plan", "binary", "type") if rest and row["questions"] == 2 else (
                "plan", "binary", "location", "type")
            names = {f"{prefix}-{kind}.json.gz" for kind in kinds}
            require(row["questions"] == len(kinds) - 1
                    and initial == row["questions"] * output_count(row, "paths", job.run_id)
                    and 0 < uncached <= row["paths"] and {spec["name"] for spec in row["artifacts"]} == names,
                    "residual generation counts or view artifacts differ from the design scope")
    if epoch:
        first, last = job.context["pairs"]
        require(protocol["pairs"] == [first, last] and views == 2 * (last - first)
                and protocol["sealed"] is False and protocol["final_sha256"] == S0_FINAL
                and (protocol["model_revision"], protocol["dataset_revision"], protocol["edge"], protocol["grid"],
                     protocol["repeats"], protocol["arms"]) == (BASELINE, REVISION, 672, [24, 24], 3, EPOCH_ARMS)
                and (views != 2 * EPOCH_PAIRS or (counts["questions"], counts["uncached"]) == (566, 200))
                and set(protocol["checkpoints"]) == set(EPOCH_CHECKPOINTS), "epoch shard or checkpoint roster differs")
        context.update(checkpoints=protocol["checkpoints"], arm_count=len(EPOCH_ARMS))
    else:
        checkpoint = protocol["checkpoint"]
        if rest:
            index = job.context["index"]
            pairs, extra = divmod(RESIDUAL_DESIGN_PAIRS, RESIDUAL_DESIGN_PARTS)
            require(type(protocol["index"]) is int and type(protocol["total"]) is int
                    and (protocol["index"], protocol["total"]) == (index, RESIDUAL_DESIGN_PARTS)
                    and views == 2 * (pairs + (index < extra)),
                    "residual design shard differs from the launcher")
        else:
            require(views == 8 and counts["questions"] == 24, "unexpected residual design scope or checkpoint")
        require(protocol["editor_slot"] == "s0"
                and (checkpoint["head"], checkpoint["epoch"], checkpoint["choice"], checkpoint["end"],
                     checkpoint["final_sha256"]) == (job.context["head"], 4, "validation_best", 140, S0_FINAL),
                "unexpected residual design scope or checkpoint")
        context["checkpoint"] = checkpoint
    graph = check_replay(job, protocol, summary, counts, job.context["verified_graph"], peak)
    return dict(context, sealed=False, views=views, counts=counts, **graph)


def check_cross_replay(job, summary):
    protocol = bind_protocol(job, summary, RESIDUAL_REPLAY_SCHEMA)
    keys = ("cohort_sha256", "host_sha256", "calibration_sha256", "projection", "edge", "grid")
    require(summary["schema"] == RESIDUAL_REPLAY_SCHEMA
            and (protocol["role"], protocol["scope"]) == ("design", "cross-replay") and protocol["sealed"] is False
            and tuple(protocol[key] for key in keys) == (DESIGN_SHA, AUX_HOST, AUX_CAL, "last", 672, [24, 24])
            and type(protocol["repeats"]) is int and protocol["repeats"] == 3
            and protocol["requests_sha256"] == job.context["requests_sha256"],
            f"unexpected cross-replay protocol for {job.run_id}")
    manifest = job.json("output/requests.json", protocol["requests_sha256"])
    require(manifest.keys() == {"schema", "design_sha256", "source_sha256", "rows"}
            and manifest["schema"] == RESIDUAL_REPLAY_REQUESTS and manifest["design_sha256"] == DESIGN_SHA
            and fingerprint(manifest["source_sha256"]) and manifest["source_sha256"] == protocol["source_sha256"],
            f"cross-replay request source differs from the protocol for {job.run_id}")
    rows = manifest["rows"]
    require(isinstance(rows, list) and rows and all(
        isinstance(row, dict) and row.keys() == {"question_id", "path", "keep", "expected_sha256"}
        and isinstance(row["question_id"], str) and row["question_id"] and isinstance(row["path"], str) and row["path"]
        and fingerprint(row["expected_sha256"]) for row in rows), f"invalid cross-replay request rows for {job.run_id}")
    pairs = {(row["question_id"], row["path"]) for row in rows}
    counts = {key: output_count(summary, key, job.run_id) for key in ("requests", "questions", "repeats")}
    mismatches = summary["mismatches"]
    require(len(pairs) == len(rows) == counts["requests"]
            and counts["questions"] == len({question for question, _ in pairs})
            and counts["repeats"] == protocol["repeats"] * counts["requests"]
            and type(mismatches) is int and 0 <= mismatches <= counts["repeats"],
            f"invalid cross-replay completion counts for {job.run_id}")
    artifact = summary["artifact"]
    require(artifact["name"] == "replays.json.gz" and fingerprint(artifact["sha256"])
            and type(artifact["bytes"]) is int and artifact["bytes"] > 0,
            f"invalid cross-replay output archive for {job.run_id}")
    path = job.artifact("output/replays.json.gz", artifact["sha256"])
    require(path.stat().st_size == artifact["bytes"], f"cross-replay output size mismatch at {path}")
    graph = check_replay(job, protocol, summary, dict(initial=0, repeats=counts["repeats"]), True,
                         auxiliary_peak(job, summary), allow_eager_only=True)
    routes = graph["graph_routes"]
    require(routes.keys() <= {"graph", "unsupported", "priming", "headroom", "long"}
            and all(type(count) is int and count > 0 for count in routes.values()),
            f"invalid cross-replay route counts for {job.run_id}")
    return dict({key: protocol[key] for key in keys}, sealed=False, source_sha256=protocol["source_sha256"],
                counts=counts, mismatches=mismatches, **graph)


def check_controls(job, summary):
    data = bind_protocol(job, summary, "e002-review-full-controls-v1")
    cmd = job.request["cmd"]
    require(data["controls_code_sha256"] == job.snapshot[job.source]
            and (data["arm"], data["edge"], data["projection"]) == ("full", 672, "last")
            and data["scope"] == "all"
            and (data["index"], data["total"]) == (int(option(cmd, "--index", "0")),
                                                   int(option(cmd, "--total", "1")))
            and fingerprint(data["controls_sha256"]) and fingerprint(summary["outputs_sha256"]) and data["names"],
            "unexpected Full control protocol")
    job.artifact("output/answers.jsonl.gz", summary["outputs_sha256"])
    return {**{k: data[k] for k in ("scope", "cohort_sha256", "index", "total", "controls_sha256",
                                  "arm", "projection", "host_sha256")},
            "views": len(data["names"]), "requests": output_count(summary, "requests", job.run_id)}


def check_graph(job, summary):
    mode = option(job.request["cmd"], "--mode", "graph")
    pilot = summary["pilot"]
    require(mode == summary["mode"] and pilot["run_id"] == job.context["pilot_run"]
            and summary["calibration_sha256"] == job.context["calibration_sha256"]
            and summary["code_sha256"] == job.snapshot[job.source]
            and fingerprint(summary["host_sha256"])
            and fingerprint(pilot["launcher_sha256"]) and fingerprint(pilot["summary"])
            and summary["counts"] == GRAPH_COUNTS and summary["exact_rows"] == sum(GRAPH_COUNTS.values()),
            "incomplete or mismatched B1 verifier receipt")
    graph = summary["graph"]
    if mode == "graph":
        require(graph["routes"]["graph"] > 0 and graph["captures"] > 0
                and sum(graph["routes"].values()) == summary["exact_rows"], "B1 graph route was unverified")
    else:
        require(mode == "eager" and graph is None, "invalid eager comparison receipt")
    return dict(mode=mode, counts=summary["counts"], graph=graph, pilot_exit_sha256=pilot["launcher_sha256"],
                pilot_summary_sha256=pilot["summary"], cohort_sha256=DESIGN_SHA,
                host_sha256=summary["host_sha256"])


def check_bank(job, root):
    cmd = job.request["cmd"]
    expected = args_after(cmd, "--category")
    requested_methods = args_after(cmd, "--method") or ["AP192", "P61-160510", "merger-only"]
    matches = [BANK_LINE.fullmatch(line) for line in (job.folder / "output.log").read_text().splitlines()]
    pairs = [m.groups() for m in matches if m]
    manifests = dict(pairs)
    require(len(manifests) == len(pairs), "duplicate bank products in launcher log")
    if job.exit["rc"] and not manifests:
        return dict(complete=False, categories=[])
    output = (Path(job.request["cwd"]) / option(cmd, "--output")).resolve()
    allowed = root / "E001" / "realbank"
    require(allowed in output.parents, "bank output outside Real-IAD builds")
    complete = set(manifests) == set(expected) if expected else len(manifests) == 24
    archive_map = {}
    for category, expected in sorted(manifests.items()):
        path = path_below(output, category + "/bank.json")
        job.evidence["bank/" + category] = proof(path, expected)
        record = read_object(path)
        require((record["schema"], record["category"], record["partition"], record["revision"],
                 record["dataset_revision"], record["file"])
                == ("realiad-e001-bank-v1", category, "train-bank", BASELINE, REVISION, ARCHIVE)
                and set(record["methods"]) == set(requested_methods)
                and fingerprint(record["sha256"]) and record["source_catalog_sha256"] == CATALOG_SHA
                and record["source_lock_sha256"] == LOCK_SHA
                and record["host_assets_sha256"] == job.snapshot["assets.json"]
                and path_below(path.parent, ARCHIVE).stat().st_size == record["bytes"],
                f"unexpected bank manifest at {path}")
        archive_map[category] = [record["bytes"], record["sha256"]]
    return dict(output=uri(output), categories=sorted(manifests), methods=sorted(requested_methods),
                manifest_map_sha256=digest(manifests), archive_map_sha256=digest(archive_map),
                referenced_archive_bytes=sum(item[0] for item in archive_map.values()),
                source_lock_sha256=LOCK_SHA, source_catalog_sha256=CATALOG_SHA, complete=complete)


CHECKS = {
    "real_eval.quality": check_quality,
    "real_eval.timing": check_timing,
    "diagnostics.runner": check_runner,
    "diagnostics.controls": check_controls,
    "diagnostics.graph_b1": check_graph,
    RESIDUAL: check_auxiliary,
    RESIDUAL_DESIGN: check_auxiliary,
    EPOCH_PROBE: check_auxiliary,
}


def disposition(job, root):
    """Return the individual receipt status, separate from scientific acceptance."""
    if job.module == "realbank.build":
        job.context.update(check_bank(job, root))
    if job.module in AUX_NAMESPACES and "output/protocol.json" in job.files:
        job.artifact("output/protocol.json")
    if job.module == RESIDUAL_REPLAY and "output/requests.json" in job.files:
        job.artifact("output/requests.json", job.context["requests_sha256"])
    if job.exit["conflict"]:
        return "failed", "GPU conflict"
    for name in ("mismatch", "oom", "deadline"):
        if f"output/{name}.json" in job.files:
            job.artifact(f"output/{name}.json")
            return ("incomplete" if name == "deadline" else "failed"), name
    if job.module == RESIDUAL_REPLAY and "output/summary.json" in job.files:
        job.context.update(check_cross_replay(job, job.json("output/summary.json")))
        if job.context["mismatches"]:
            return "failed", "cross-replay result mismatches"
        if not job.exit["rc"]:
            return "passed", "runner completion verified"
    if job.exit["rc"]:
        return "failed", "launcher failed"
    if job.module == "realbank.build":
        return ("passed", "bank manifests verified") if job.context["complete"] else (
            "incomplete", "bank product manifests missing")
    if "output/summary.json" not in job.files:
        return "incomplete", "completion evidence absent"
    job.context.update(CHECKS[job.module](job, job.json("output/summary.json")))
    return "passed", "runner completion verified"
