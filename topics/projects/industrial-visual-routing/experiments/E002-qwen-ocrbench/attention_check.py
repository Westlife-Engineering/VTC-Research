"""Repeat the archived public R2 checkpoint and worker, changing only attention dispatch."""

from __future__ import annotations
import argparse, difflib, hashlib, os, shlex, shutil, sys
from pathlib import Path
from shared.driver import newrun, iso, output, DEADLINE, dispatch
from shared.evidence import R, idrun, prepared, verify_config, R2, parity, digest, load, atomic

FOLDER = Path(os.environ["E2"])
LOCK = R / "inputs/r2-backend.json"
PRIMARY = "1bca15515798a4e5f4b939346475619015d2aaecf1f47966ee7934d85a084c60"
ENGINE = "shared/engine.py"
REFERENCE = "shared/parity.py"


def replace_one(source, subs):
    for a, b in subs:
        assert source.count(a) == 1, (a, source.count(a))
        source = source.replace(a, b)
    return source


def change(src, key):
    old = (src / key).read_text()
    if key == ENGINE:
        subs = [
            ("B1 BF16 eager", "B1 BF16 SDPA"),
            (
                "q.load_model(str(MODELS[scale]))",
                'q.load_model(str(MODELS[scale]),attention_implementation="sdpa")',
            ),
            (
                "self.model.config._attn_implementation=='eager'",
                "self.model.config._attn_implementation=='sdpa'",
            ),
            (
                "assert 'Sdpa' not in type(self.model.visual.blocks[0].attn).__name__",
                """assert all(type(b.attn).__name__=='Qwen2_5_VLVisionSdpaAttention' for b in self.model.visual.blocks)
        assert all(type(b.self_attn).__name__=='Qwen2_5_VLSdpaAttention' for b in self.lm.layers)
        print('r2 backend',self.model.config._attn_implementation,type(self.model.visual.blocks[0].attn).__name__,type(self.lm.layers[0].self_attn).__name__,flush=True)""",
            ),
        ]
    else:
        assert key == REFERENCE
        subs = [
            (
                "def fixed_reference(",
                """def triangular(hidden):
    n=hidden.shape[1]
    return torch.triu(torch.full((1,1,n,n),torch.finfo(hidden.dtype).min,dtype=hidden.dtype,device=hidden.device),diagonal=1)

def fixed_reference(""",
            ),
            (
                "position_ids=pos[:,:,keep],attention_mask=p.attention_mask[:,keep],",
                "position_ids=pos[:,:,keep],attention_mask=triangular(orig[:,keep]),",
            ),
            (
                "official=model(input_ids=p.input_ids,attention_mask=p.attention_mask,pixel_values=pv,",
                """assert torch.all(p.attention_mask==1)
        official=model(input_ids=p.input_ids,attention_mask=triangular(p.input_embeds),position_ids=p.position_ids,pixel_values=pv,""",
            ),
        ]
    body = replace_one(old, subs)
    compile(body, key, "exec")
    return body, dict(
        before=digest(src / key),
        after=hashlib.sha256(body.encode()).hexdigest(),
        diff="".join(
            difflib.unified_diff(old.splitlines(True), body.splitlines(True), fromfile=key, tofile=key)
        ),
    )


def protocol():
    base = idrun("ocr")
    cfg = verify_config(base)
    assert (
        digest(base / "config.json") == PRIMARY and cfg["backend"] == "eager" and cfg["scale"] == "7B"
    )
    assert len(cfg["jobs"]) == 72 and sum(r["predictions"] for r in cfg["jobs"]) == 5000
    assert all(j["labels"] == R2 and j["source"] == "OCRBench" for j in cfg["jobs"])
    assert cfg["interpreter"] == os.environ["PY"] and output("git", "rev-parse", "HEAD") == cfg["base"]
    ids = [r["id"] for r in prepared("OCRBench", "probe")]
    assert len(ids) == len(set(ids)) == 8
    probe = dict(
        source="OCRBench",
        split="probe",
        ids=ids,
        name="0000-OCRBench-probe-O_D-000",
        labels=R2,
        num_shards=1,
        shard=0,
        parity=True,
        predictions=40,
    )
    return dict(
        primary=base.name,
        config=PRIMARY,
        receipt=digest(base / "complete.json"),
        reference=probe,
        changes={k: change(base / "snapshot", k)[1] for k in (ENGINE, REFERENCE)},
        documents={
            k: digest(FOLDER / k)
            for k in ("SDPA.md", "attention_check.py", "attention_effect.py", "rescore_ocr.py")
        },
    )


def check(module, trial, ref):
    assert set(trial["arms"]) == set(R2) and trial["backend"] == "sdpa"
    expected = load(LOCK)["protocol"]
    wanted = {ENGINE, REFERENCE} if trial["kind"] == "r2_parity" else {ENGINE}
    assert trial["patches"] == {k: expected["changes"][k] for k in wanted}
    for k, h in ref["code"].items():
        if k in wanted:
            assert digest(module / "snapshot" / (k + ".original")) == h == trial["patches"][k]["before"]
            h = trial["patches"][k]["after"]
        assert trial["code"][k] == h
    for k in ("base", "scale", "model", "model_dir", "dtype", "interpreter", "batch", "seed", "arms"):
        assert trial[k] == ref[k]
    assert trial["files"]["inputs/r2-backend.json"] == digest(LOCK)
    assert all(trial["files"][f] == h for f, h in ref["files"].items())
    assert trial["jobs"] == ([expected["reference"]] if REFERENCE in wanted else ref["jobs"])


def verify(module, probe):
    trial = verify_config(module)
    assert trial["kind"] == ("r2_parity" if probe else "r2_attention")
    check(module, trial, verify_config(idrun("ocr")))
    workers = list(module.glob("attempt-??/[0-7].json"))
    assert workers
    for rec in workers:
        row = load(rec)
        assert row["exit_code"] == 0 and row["config_sha"] == digest(module / "config.json")
        assert (
            "r2 backend sdpa Qwen2_5_VLVisionSdpaAttention Qwen2_5_VLSdpaAttention"
            in rec.with_suffix(".log").read_text()
        )
    if probe:
        rows = parity(module)
        assert len(rows) == 40
        assert {(r["arm"], r["id"]) for r in rows} == {
            (a, i) for a in R2 for i in trial["jobs"][0]["ids"]
        }
        return rows
    return trial


def execute(args):
    rule = protocol()
    if args.mode == "lock":
        assert not LOCK.exists()
        atomic(LOCK, dict(created=iso(), protocol=rule))
        print(digest(LOCK))
        return
    assert load(LOCK)["protocol"] == rule
    probe = args.mode == "probe"
    old = idrun("ocr")
    proto = verify_config(old)
    parents = [old.name]
    if not probe:
        test = idrun("checksdpa")
        verify(test, True)
        parents.append(test.name)
    run = newrun(args.tag)
    snap = run / "snapshot"
    for k, h in proto["code"].items():
        shutil.copy2(old / "snapshot" / k, snap / k)
        assert digest(snap / k) == h
    for k, h in rule["documents"].items():
        shutil.copy2(FOLDER / k, snap / k)
        assert digest(snap / k) == h
    patches = {}
    for k in [ENGINE, REFERENCE] if probe else [ENGINE]:
        body, detail = change(old / "snapshot", k)
        shutil.copy2(snap / k, snap / (k + ".original"))
        (snap / k).write_text(body)
        patches[k] = detail
    files = proto["files"].copy()
    for f in (LOCK, R / "inputs/7B-texts.json"):
        files[str(f.relative_to(R))] = digest(f)
    fresh = dict(
        proto,
        kind="r2_parity" if probe else "r2_attention",
        tag=args.tag,
        run_id=run.name,
        created=iso(),
        deadline=DEADLINE,
        command=shlex.join(sys.orig_argv),
        backend="sdpa",
        jobs=[rule["reference"]] if probe else proto["jobs"],
        parents=parents,
        patches=patches,
        files=files,
        code={str(f.relative_to(snap)): digest(f) for f in sorted(snap.rglob("*.py"))},
    )
    check(run, fresh, proto)
    atomic(run / "config.json", fresh)
    print(iso(), run, len(fresh["jobs"]), flush=True)
    dispatch(run, 1 if probe else args.devices)
    verify(run, probe)
    print("Verified", args.tag, load(run / "complete.json")["predictions"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["lock", "probe", "full"])
    cli.add_argument("tag", nargs="?")
    cli.add_argument("--devices", type=int, choices=range(1, 9), default=8)
    args = cli.parse_args()
    if args.mode != "lock":
        assert args.tag
    execute(args)
