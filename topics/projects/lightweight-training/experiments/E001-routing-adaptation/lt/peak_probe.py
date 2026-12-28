"""A12. Admit new peak/schedule jobs to the frozen three-question replay."""
from pathlib import Path
from unittest.mock import patch

from . import fit_probe as fp, rate_probe as rp
from .continuation import same
from .locks import REAL, REVISION, ROOT, digest
from .rate_training import STREAM
from .scale_probe import read
from .score_io import check

VERSION = "peak-probe-v1"
NETS = ("m512", "t320")
SCHEDULES = ("constant", "warm_cosine")
MODES = ("base", "slow", "fast")
STEPS = (96, 192, 384)
PLAN_SHA = "2f25728e01833088411a831df67cf759c01a036f0bef6b5017c10dde938fd26f"
TRAIN_SHA = "b6527c0a22772c6f18f533c5725f9b8f6bd581b51a9380d66bb4d0f46877ebf4"


def prereg():
    d = ROOT/"scores/a12-prereg"
    check(d.resolve() == d and digest(d/"PEAK-EVAL.md") == PLAN_SHA
          and digest(d/"a12-train.json") == TRAIN_SHA
          and NETS == rp.SCHEDULE_ARCHES and STEPS == rp.STEPS
          and rp.RATES == dict(base=.0001, slow=.00005, fast=.0002), "peak preregistration")


def plan(stage, arch, schedule, mode, step):
    # A7 releases the constant winner. A8 releases the central cosine endpoint
    # but may have selected step 288, which is excluded here.
    check(stage in fp.HOLD and arch in NETS and schedule in SCHEDULES
          and mode in MODES and type(step) is int and step in STEPS
          and (schedule == "warm_cosine" and (mode != "base" or stage == "recheck" and step != 384)
               or schedule == "constant" and mode != "base" and stage == "recheck" and step == 384),
          "unsupported peak endpoint")
    owner = ("A12" if schedule == "warm_cosine" else "A7") + f"-{mode}-{arch}"
    if mode == "base":
        owner = f"A8-warm_cosine-{arch}"
    return dict(action="eval", label=f"A12-{stage}-{schedule}-{mode}-{arch}-{step}", arch=arch,
                adapter=f"a12_{schedule}_{mode}_{arch}_{step}", peak_probe=VERSION,
                fit_step=step, fit_stage=stage, fit_owner=owner, peak_schedule=schedule, peak_mode=mode,
                panels=[fp.HOLD[stage]] + ([rp.ANCHOR] if stage == "select" else []),
                fields=list(fp.SINGLES), k=64, deterministic=True, require_cache=True,
                routes=list(fp.ROUTES), micro_eval=3, seed=42)


def parent_snapshot(c):
    init, step = Path(c["init"]), c["fit_step"]
    d = init.parent
    check(init.resolve() == init and d.parent == ROOT/"runs" and isinstance(c["parents"], list)
          and d.name in c["parents"] and init.name == f"step-{step:05d}.pt", "peak parent path")
    files = read(d/"evidence.json")
    for name in ("config.json", "result.json", "exit.json", "stream.json", init.name):
        check((d/name).resolve() == d/name and files[name]["sha256"] == digest(d/name), "parent "+name)
    parent, result = read(d/"config.json"), read(d/"result.json")
    if c["peak_schedule"] == "constant":
        rp.policy(c["peak_mode"])
        spec = read(rp.LOCK_DIR/"a7-train.json")
    elif c["peak_mode"] == "base":
        rp.policy("warm_cosine")
        spec = read(rp.SCHEDULE_DIR/"a8-warm.json")
    else:
        spec = read(ROOT/"scores/a12-prereg/a12-train.json")
    job, = (j for j in spec["jobs"] if j["label"] == c["fit_owner"])
    expected = dict(spec["common"], **job)
    parents = expected.pop("parents")
    if "resume" in parent:
        parents.append(Path(parent["resume"]).parent.name)
    allowed = {"parents","source_dir","source_hash","commit","env_hash","model_revision","dataset_revision",
               "side","ref_k","taps","slots","precision","attention","start","stop","stride","manifests",
               "timeout_seconds","soft_limit","resume","resume_sha256"}
    check(set(parent) <= set(expected) | allowed and same({k:parent[k] for k in expected}, expected)
          and set(parents) == set(parent["parents"]) and len(parents) == len(parent["parents"])
          and ("resume" in parent) == ("resume_sha256" in parent)
          and parent.get("schedule", "constant") == c["peak_schedule"]
          and parent["lr"] == rp.RATES[c["peak_mode"]] and parent["arch"] == c["arch"]
          and all(parent[k] == c[k] for k in ("seed","env_hash","fields","routes","k","model_revision",
              "dataset_revision","side","ref_k","taps","slots","precision","attention","start","stop","stride"))
          and parent["manifests"] == {str(ROOT/"manifests/a2_original_3072.jsonl"):fp.DATA["a2_original_3072"][1]}
          and result["stream"] == files["stream.json"]["sha256"] == STREAM
          and result["initial_step"] < step <= result["step"] <= result["total_steps"] == 384
          and result["complete"] == (result["step"] == 384)
          and read(d/"exit.json")["status"] == ("passed" if result["complete"] else "incomplete")
          and files[init.name]["sha256"] == c["init_sha256"], "unmatched peak snapshot")


def precheck(c):
    prereg()
    stage = c["fit_stage"]
    recipe = plan(stage, c["arch"], c["peak_schedule"], c["peak_mode"], c["fit_step"])
    expected = dict(recipe, manifests=rp.expected(stage), start=0, stop=None, stride=1,
                    side=448, taps=[16], ref_k=[16], slots=[0], model_revision=REVISION,
                    dataset_revision=REAL, precision="BF16 host / FP32 adapter", attention="sdpa",
                    timeout_seconds=1740)
    extras = {"init","init_sha256","parents","env_hash","commit","source_dir","source_hash","soft_limit"}
    if stage == "recheck":
        extras.update(("fit_choice","fit_choice_sha256"))
    check(__debug__ and set(c) == expected.keys() | extras and same({k:c[k] for k in expected}, expected)
          and list(c["manifests"]) == list(expected["manifests"]) and 0 < c["soft_limit"] <= 1580,
          "peak protocol or panel")
    if stage == "recheck":
        from .peak_choice import audit_receipt
        path = Path(c["fit_choice"])
        check(digest(path) == c["fit_choice_sha256"], "peak choice digest")
        choice = audit_receipt(path)
        check(choice["evaluations"].get(c["label"]) == c["init_sha256"], "unselected peak snapshot")
    parent_snapshot(c)


# Single-job process. Scope the admission override to the existing replay only.
def check_lock(c, rows):
    with patch.object(rp, "precheck", precheck):
        return rp.check_lock(c, rows)


def evaluate(host, rows, c, out, start):
    with patch.object(rp, "precheck", precheck):
        result = rp.evaluate(host, rows, c, out, start)
    check(result["fit_probe"] == rp.VERSION, "replay version")
    return dict(result, fit_probe=VERSION)
