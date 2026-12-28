"""A10. Admit only registered gradient checkpoints to the A6 three-question replay."""
from pathlib import Path
from unittest.mock import patch

from . import fit_probe as fp, null_gradient as ng, rate_probe as rp
from .continuation import same
from .locks import REAL, REVISION, ROOT, digest
from .scale_probe import read
from .score_io import check

VERSION = "gradient-probe-v1"
NETS = ("m512", "t320")
MODES = ng.MODES
STEPS = (96, 192, 288, 384)
PLAN_SHA = "0886097f6a21131f94875b2db5d78a8f98a4e5ec76c202e42b05a8ea2563f11d"
TRAIN_SHA = "7a40c49c76a58794e8a51a0ace0c194c6bcc00da79b1fc93ffd5538d457afc6f"


def prereg():
    d = ROOT/"scores/a10-prereg"
    check(d.resolve() == d and digest(d/"NULL-GRADIENT-EVAL.md") == PLAN_SHA
          and digest(d/"a10-train.json") == TRAIN_SHA and tuple(ng.STEPS) == STEPS
          and tuple(ng.BASE) == NETS and MODES == ("negative","positive","both","matched_negative"),
          "gradient preregistration")


def plan(stage, arch, mode, step):
    check(stage in fp.HOLD and arch in NETS and mode in MODES
          and type(step) is int and step in STEPS, "unsupported gradient endpoint")
    return dict(action="eval", label=f"A10-{stage}-{mode}-{arch}-{step}", arch=arch,
                adapter=f"a10_{mode}_{arch}_{step}", gradient_probe=VERSION, fit_step=step,
                fit_stage=stage, fit_owner=f"A10-{mode}-{arch}", gradient_mode=mode,
                panels=[fp.HOLD[stage]] + ([rp.ANCHOR] if stage == "select" else []),
                fields=list(fp.SINGLES), k=64, deterministic=True, require_cache=True,
                routes=list(fp.ROUTES), micro_eval=3, seed=42)


def parent_snapshot(c):
    init = Path(c["init"])
    d, step = init.parent, c["fit_step"]
    check(init.resolve() == init and d.parent == ROOT/"runs" and isinstance(c["parents"], list)
          and d.name in c["parents"] and init.name == f"step-{step:05d}.pt", "gradient parent path")
    files = read(d/"evidence.json")
    for name in ("config.json", "result.json", "exit.json", ng.TRACE, init.name):
        check((d/name).resolve() == d/name and files[name]["sha256"] == digest(d/name), "parent "+name)
    parent = read(d/"config.json")
    result = read(d/"result.json")
    base = ng.precheck(parent)
    check(parent["label"] == c["fit_owner"] and parent["action"] == "train"
          and result["null_gradient"] == parent["null_gradient"] == c["gradient_mode"]
          and result["stream"] == base["stream"] and result["gradient_sha256"] == files[ng.TRACE]["sha256"]
          and all(parent[k] == c[k] for k in ("arch","seed","env_hash","fields","routes","k",
                                            "model_revision","dataset_revision","side","ref_k","taps","slots"))
          and result["initial_step"] < step <= result["step"] <= 384
          and result["complete"] == (result["step"] == 384)
          and read(d/"exit.json")["status"] == ("passed" if result["complete"] else "incomplete")
          and files[init.name]["sha256"] == c["init_sha256"], "unmatched gradient snapshot")


def precheck(c):
    prereg()
    stage = c["fit_stage"]
    recipe = plan(stage, c["arch"], c["gradient_mode"], c["fit_step"])
    expected = dict(recipe, manifests=rp.expected(stage), start=0, stop=None, stride=1,
                    side=448, taps=[16], ref_k=[16], slots=[0], model_revision=REVISION,
                    dataset_revision=REAL, precision="BF16 host / FP32 adapter", attention="sdpa",
                    timeout_seconds=1740)
    extras = {"init","init_sha256","parents","env_hash","commit","source_dir","source_hash","soft_limit"}
    if stage == "recheck":
        extras.update(("fit_choice","fit_choice_sha256"))
    check(__debug__ and set(c) == expected.keys() | extras and same({k:c[k] for k in expected}, expected)
          and list(c["manifests"]) == list(expected["manifests"])
          and 0 < c["soft_limit"] <= 1580, "gradient protocol or panel")
    if stage == "recheck":
        from .gradient_choice import audit_receipt
        path = Path(c["fit_choice"])
        check(digest(path) == c["fit_choice_sha256"], "gradient choice digest")
        choice = audit_receipt(path)
        check(choice["evaluations"].get(c["label"]) == c["init_sha256"], "unselected checkpoint")
    parent_snapshot(c)


# Each worker has one job. Bind only the admission check for the duration of
# the A7 row check / A6 numerical replay. Keep the A10 receipt version distinct.
def check_lock(c, rows):
    with patch.object(rp, "precheck", precheck):
        return rp.check_lock(c, rows)


def evaluate(host, rows, c, out, start):
    with patch.object(rp, "precheck", precheck):
        result = rp.evaluate(host, rows, c, out, start)
    check(result["fit_probe"] == rp.VERSION, "replay version")
    return dict(result, fit_probe=VERSION)
