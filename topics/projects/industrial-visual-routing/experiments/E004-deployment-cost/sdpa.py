"""Full, matched post-protocol attention-backend sensitivity. Never edit sealed files."""

from __future__ import annotations
from shared.driver import (
    T,
    R,
    iso,
    dispatch,
    inventory,
    newrun,
    output,
    atomic,
    os,
    sys,
    shutil,
    shlex,
    Path,
    argparse,
    digest,
    load,
    IND,
)
from shared.holdout import check_seal, verify, config_hash, LOCK
from shared.evidence import verify_config, idrun, spec
from timing_health import labels
import difflib, hashlib

E = Path(os.environ["E4"])
ADD = R / "inputs/backend-protocol.json"
ENGINE = "shared/engine.py"
OLD = "e633f50ad374425da6f074cd9bde4b60abb8c45878db60cb4f9d39c64157706b"


def variant(src):
    assert digest(src) == OLD
    text = src.read_text()
    changes = [
        ("BF16 eager Qwen", "BF16 SDPA Qwen"),
        (
            "q.load_model(str(MODELS[scale]))",
            'q.load_model(str(MODELS[scale]), attention_implementation="sdpa")',
        ),
        (
            'assert self.model.config._attn_implementation == "eager"',
            'assert self.model.config._attn_implementation == "sdpa"',
        ),
        (
            'assert "Sdpa" not in type(self.model.visual.blocks[0].attn).__name__',
            """assert all(type(b.attn).__name__ == "Qwen2_5_VLVisionSdpaAttention" for b in self.model.visual.blocks)
        assert all(type(b.self_attn).__name__ == "Qwen2_5_VLSdpaAttention" for b in self.lm.layers)
        print("backend", self.model.config._attn_implementation, type(self.model.visual.blocks[0].attn).__name__, len(self.model.visual.blocks), type(self.lm.layers[0].self_attn).__name__, self.layers, flush=True)""",
        ),
    ]
    target = text
    for a, b in changes:
        assert target.count(a) == 1
        target = target.replace(a, b)
    compile(target, str(src), "exec")
    patch = "".join(
        difflib.unified_diff(
            text.splitlines(True), target.splitlines(True), fromfile=ENGINE, tofile=ENGINE
        )
    )
    return target, dict(before=OLD, after=hashlib.sha256(target.encode()).hexdigest(), diff=patch)


def project(scale, split):
    eager = idrun(split + scale[0])
    cfg = verify_config(eager)
    assert cfg["scale"] == scale and cfg["backend"] == "eager" and cfg["kind"] == split
    assert cfg["files"]["inputs/industrial-lock.json"] == verify(scale, split, cfg["jobs"])
    names = labels(scale)
    jobs = []
    ids = set()
    for job in cfg["jobs"]:
        assert set(names) <= set(job["labels"]) and not job["parity"]
        for i in job["ids"]:
            assert i not in ids
            ids.add(i)
        jobs.append(dict(job, labels=names, predictions=len(names) * len(job["ids"])))
    assert len(ids) == {"test": 6827, "cal": 11508}[split]
    return jobs


def design():
    check_seal()
    _, patch = variant(T / ENGINE)
    return dict(
        industrial_lock=digest(LOCK),
        plan=digest(E / "SDPA.md"),
        launcher=digest(E / "sdpa.py"),
        backend="sdpa",
        patch=patch,
        scales={
            s: dict(
                arms=labels(s),
                **{k: config_hash(project(s, k)) for k in ["cal", "test"]},
                main=config_hash(verify_config(idrun("time" + s[0]))["jobs"]),
                segments=config_hash(verify_config(idrun("parts" + s[0]))["jobs"]),
            )
            for s in ["3B", "7B"]
        },
    )


def apply_backend(run):
    file = run / "snapshot" / ENGINE
    target, amend = variant(file)
    assert load(ADD)["protocol"]["patch"] == amend
    shutil.copy2(file, file.with_suffix(".unmodified"))
    file.write_text(target)
    assert digest(file) == amend["after"]
    return amend


def check_backend(run, cfg):
    a = load(ADD)["protocol"]
    assert digest(ADD) == cfg["files"]["inputs/backend-protocol.json"]
    assert cfg["backend"] == a["backend"] == "sdpa" and cfg["engine_patch"] == a["patch"]
    file = run / "snapshot" / ENGINE
    v, patch = variant(file.with_suffix(".unmodified"))
    assert file.read_text() == v and a["patch"] == patch and cfg["code"][ENGINE] == patch["after"]
    assert cfg["batch"] == 1 and cfg["dtype"] == "bfloat16" and cfg["seed"] == 42
    assert digest(run / "snapshot/bench/sdpa.py") == a["launcher"]
    for f in run.glob("attempt-??/[0-7].json"):
        p = load(f)
        assert p["exit_code"] == 0 and p["config_sha"] == digest(run / "config.json")
        assert "backend sdpa Qwen2_5_VLVisionSdpaAttention" in f.with_suffix(".log").read_text()
        assert "Qwen2_5_VLSdpaAttention" in f.with_suffix(".log").read_text()


def build_run(tag, scale, split, parents):
    assert load(ADD)["protocol"] == design()
    base = idrun(split + scale[0])
    cfg = verify_config(base)
    jobs = project(scale, split)
    if split == "test":
        assert parents
        cal = verify_config(idrun(parents[0]))
        check_backend(idrun(parents[0]), cal)
        assert cal["kind"] == "sdpa_cal" and cal["scale"] == scale
    for p in parents:
        assert (idrun(p) / "complete.json").exists()
    run = newrun(tag)
    path = run / "snapshot/bench"
    path.mkdir()
    for name in ("sdpa.py", "SDPA.md", "timing_health.py", "segment_scope.py"):
        shutil.copy2(E / name, path / name)
    amend = apply_backend(run)
    cfg.update(
        tag=tag,
        run_id=run.name,
        kind="sdpa_" + split,
        backend="sdpa",
        engine_patch=amend,
        jobs=jobs,
        arms={l: spec(l).dump() for l in labels(scale)},
        created=iso(),
        command=shlex.join(sys.orig_argv),
        parents=[base.name, *[idrun(x).name for x in parents]],
    )
    assert cfg["interpreter"] == os.environ["PY"] and cfg["base"] == output("git", "rev-parse", "HEAD")
    cfg["code"] = inventory(run, IND)["code"]
    cfg["files"]["inputs/backend-protocol.json"] = digest(ADD)
    cfg["files"]["inputs/timing.json"] = digest(R / "inputs/timing.json")
    assert config_hash(jobs) == load(ADD)["protocol"]["scales"][scale][split]
    atomic(run / "config.json", cfg)
    print(iso(), run, len(jobs), sum(j["predictions"] for j in jobs), flush=True)
    return run


def main():
    if sys.argv[1:] == ["seal"]:
        assert not ADD.exists()
        p = design()
        assert len(p["scales"]["7B"]["arms"]) == 15 and len(p["scales"]["3B"]["arms"]) == 5
        atomic(ADD, dict(protocol=p, created=iso(), command=shlex.join(sys.orig_argv)))
        print(digest(ADD), p["scales"])
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("scale", choices=["3B", "7B"])
    parser.add_argument("split", choices=["cal", "test"])
    parser.add_argument("--parents", nargs="*", default=[])
    parser.add_argument("--devices", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    dispatch(build_run(args.tag, args.scale, args.split, args.parents), args.devices)


if __name__ == "__main__":
    main()
