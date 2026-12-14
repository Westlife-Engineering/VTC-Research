"""Close immutable local Run records without stage, commit, push, or off-host copies."""

from __future__ import annotations
from shared.resources import *
from shared.resources import process_info as original_receipts


def process_info(tag):
    """Keep launcher exit distinct from unavailable child exits after a hard stop."""
    items = original_receipts(tag)
    for item in items:
        if Path(item["log"]).name == "launcher.log":
            run = idrun(tag)
            note = load((run / item["log"]).with_suffix(".json"))
            assert note["role"] == "launcher" and item["exit"] == note["exit_code"] != 0
            assert item["pid"] is None and not item["uuid"] and item["gpu_hours"] == 0
            item["pid_role"] = "launcher"
            item["time_basis"] = "observed session bounds"
            for child in items:
                if child["uuid"] and child["exit"] is None:
                    path = (run / child["log"]).with_suffix(".json")
                    old = path.parent / "unclosed" / path.name
                    current = load(path)
                    assert digest(old) == current["original"] and current["interrupted"]
                    assert all(current[k] == v for k, v in load(old).items())
                    assert child["end"] == stamp(current["end"])
                    assert current["end"] <= note["end"] and current["telemetry_bounds"][1][3] == "1"
                    child["time_basis"] = "first idle GPU poll after last active sample"
    return items


def read(path):
    with Path(path).open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


import csv, shlex, hashlib

T = Path(os.environ["T"])
ROOT = Path.cwd()
PARENT = "0e1d653f663870b39703ca2483e56fd5c13e6d57"
OLD = ["legacy-ivr-gpu41-s2-mmbench-20261208", "legacy-ivr-gpu41-s2-pope-20261209"]
UP = "de3e6d497bc03e286c29fd79a3e443d76864a140"
MET = "2a3d13e7730f407a0e5a9ecd1df16325a23b784ec7f7f5a7bda92a803e99f23a"


def ref(f):
    return str(Path(f).relative_to(ROOT))


def uri(p):
    return "ssh://gpu41" + str(p)


def sha_object(info):
    return hashlib.sha256(
        json.dumps(info, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def submit(record):
    dst = R / "registration" / f"{record['run_id']}.json"
    dst.parent.mkdir(exist_ok=True)
    if dst.exists():
        assert load(dst) == record, record["run_id"]
    else:
        atomic(dst, record)
    subprocess.run(
        [
            os.environ["TP"],
            "tools/register_run.py",
            "--topic",
            T.name,
            "--experiment",
            record["experiment_id"],
            "--record",
            str(dst),
        ],
        check=True,
    )


def legacy():
    for index, key in enumerate(["HIST", "LT"]):
        base = Path(os.environ[key])
        old = (
            Path(os.environ["O"])
            / "experiments"
            / ("REPORT-GPU41.md" if index == 0 else "REPORT-GPU41-LATENCY.md")
        )
        tab = read(Path(os.environ["E1"]) / "results/historical.csv")
        ds = ["MMBench", "POPE"][index]
        content = [e for e in tab if e["source"] == ds]
        for x in content:
            k = x["arm"]
            if ds == "MMBench":
                (p,) = base.glob(f"s-{k}/attempt-*/output/per_sample.csv")
            else:
                p = base / f"followup/quality/{k}/per_sample.csv"
            assert digest(p) == x["sha"]
        submit(
            dict(
                experiment_id="E001",
                run_id=OLD[index],
                kind="historical",
                parent_run_ids=[],
                status="passed",
                artifact_uri=uri(base),
                historical_gap="旧 survey 以批次路径和 CSV 记录，缺少本项目的单次资源与环境字段。仅引用已校验的 576/64 质量子集，不计入本次用量。",
                source_records=[ref(old)],
                acceptance=dict(task=ds, reference=content),
            )
        )


def frozen_assets():
    # Use the frozen inference inputs rather than inferring dataset revision from a pathname.
    p = R / "inputs/dataset-identity.json"
    if not p.exists():
        out = {}
        for d in IND + PUBLIC:
            rows = load(manifest(d))
            revisions = sorted(set(s["revision"] for s in rows))
            assert len(revisions) == 1
            out[d] = dict(
                revision=revisions[0],
                sha256=digest(manifest(d)),
                items=len(rows),
                splits=dict(Counter(s["split"] for s in rows)),
                uri=uri(manifest(d)),
            )
        atomic(p, out)
    return load(p)


def index_artifacts(tag):
    run = idrun(tag)
    entries = []
    for p in sorted(run.rglob("*")):
        if (
            not p.is_file()
            or p.name == "artifacts.json"
            or p.suffix == ".lock"
            or "__pycache__" in p.parts
        ):
            continue
        entries.append(
            dict(path=str(p.relative_to(run)), size_bytes=p.stat().st_size, sha256=digest(p))
        )
    meta = run / "artifacts.json"
    total = sum(x["size_bytes"] for x in entries)
    summary = dict(files=entries, bytes=total)
    if meta.exists():
        assert load(meta) == summary, tag
    else:
        atomic(meta, summary)
    return dict(
        state="available",
        retention="key",
        uri=uri(meta),
        sha256=digest(meta),
        size_bytes=meta.stat().st_size,
        contained_bytes=total,
        contained_files=len(entries),
    )


def finalize(
    tag, e, kind, sources, accept, metrics=None, fail=None, extra_parents=(), scales=None, ds=None
):
    run = idrun(tag)
    p = process_info(tag)
    progress_row = progress(tag)
    assert p and all(row["end"] for row in p)
    assert progress_row["state"] == ("failed" if fail else "finished"), tag
    assert progress_row["rows"] == progress_row["planned"] or fail
    assets = frozen_assets()
    if tag == "first":
        config = run / "stability-config.json"
        obj = dict(
            note="Reconstructed from executed launcher, source, logs and read-only MMBench history.",
            model=REV["7B"],
            dtype="bfloat16",
            attention="eager",
            batch=1,
            seed=42,
            max_new_tokens=1024,
            source="MMBench",
            split="en/dev",
            n=4329,
            budgets=[576, 64],
            same_first=8,
            code={f: digest(run / f) for f in ["start.sh", "stability.py"]},
            parents=[OLD[0]],
            action=f"bash {run}/start.sh",
        )
        if not config.exists():
            atomic(config, obj)
        assert load(config) == obj
        ds = ["MMBench"]
    else:
        config = run / "config.json"
    cfg = load(config)
    parents = cfg.get("parents", [])
    if tag == "replay":
        parents = [cfg["parent"], *OLD]
        ds = ["MMBench", "POPE", "TextVQA"]
    parents = list(dict.fromkeys([*parents, *extra_parents]))
    if not ds:
        ds = sorted(set(j["source"] for j in cfg.get("jobs", []) if "source" in j)) or list(IND)
    scales = scales or [cfg.get("scale", "7B")]
    probe = cfg.get("kind", "")
    env = R / (
        "peer/base.env"
        if cfg.get("peer")
        else "analysis.env"
        if cfg.get("interpreter") == os.environ["AP"]
        else "inference.env"
        if tag in ("first", "replay", "score1", "score1a")
        else "inference-complete.env"
    )
    sources = [Path(s) for s in sources]
    ex = Path(os.environ["E" + str(e)])
    snapshot = run / "snapshot"
    if not snapshot.exists():
        snapshot = run
    binarysha = {
        str(t.relative_to(run)): digest(t)
        for t in sorted(snapshot.rglob("*"))
        if t.is_file() and t.suffix in (".py", ".sh")
    }
    assert binarysha
    start = progress_row["start"]
    end = progress_row["end"]
    cfg_sha = digest(config)
    cmd = cfg.get("command", cfg.get("action"))
    data = dict(
        experiment_id=f"E{e:03}",
        run_id=run.name,
        kind=kind,
        status="failed" if fail else "passed",
        tag=tag,
        parent_run_ids=parents,
        artifact_uri=uri(run),
        git_commit=PARENT,
        config_hash=cfg_sha,
        config_uri=uri(config),
        command=cmd,
        model_revision={k: REV[k] for k in scales},
        dataset_revision={d: assets[d] for d in ds},
        evaluator_revision=dict(
            s2prune=UP,
            metrics_sha=MET,
            patch=digest(R / "s2.diff"),
            source_snapshot=sha_object(binarysha),
        ),
        hardware=dict(
            host="gpu41",
            uuids=sorted(set(x["uuid"] for x in p if x["uuid"])),
            hardware="RTX 3090 24 GiB" if any(x["uuid"] for x in p) else "CPU",
            gpu_driver="620.70.06",
        ),
        environment=dict(uri=uri(env), sha256=digest(env)),
        gpu_hours=progress_row["gpu_hours"],
        attempts=[
            dict(
                id="attempt-01", start=start, end=end, success=not bool(fail), workers=p, exception=fail
            )
        ],
        working_tree_hash=sha_object(binarysha),
        snapshot_uri=uri(snapshot),
        source_records=[ref(ex / "PLAN.md"), *[ref(v) for v in sources]],
        metrics=metrics or [],
        acceptance=dict(tag=tag, rows=progress_row["rows"], expected=progress_row["planned"], **accept),
        evidence=[index_artifacts(tag)],
    )
    assert cmd and all((ROOT / q).is_file() for q in data["source_records"])
    submit(data)


def metric(task, split, arm, name, value, unit, source):
    return dict(
        task=task, split=split, arm=str(arm), name=name, value=float(value), unit=unit, source=source
    )


def e1():
    legacy()
    dest = Path(os.environ["E1"]) / "results"
    logs = [f.read_text().splitlines() for f in idrun("first").glob("attempt-01/*.log")]
    hashes = [next(a.split()[4] for a in log if " 16 0 " in a) for log in logs]
    assert len(logs) == 8 and len(set(hashes)) == 1 and all(l[-2].split()[3] == "0" for l in logs)
    finalize(
        "first",
        1,
        "replay",
        [],
        dict(checks=8770, unique=8658, drift=0, common_prefix_sha=hashes[0], pid_scope="launcher only"),
    )
    finalize(
        "replay",
        1,
        "replay",
        [dest / "checks.csv"],
        dict(shards=192, pilot=816, official=31987, pilot_repeated=816, over_cap_candidates=0),
    )
    finalize(
        "score1",
        1,
        "score-only",
        [],
        dict(accepted=False),
        fail="TextVQA 没有相同旧表，首个合并器误查历史路径。",
        ds=["MMBench", "POPE", "TextVQA"],
    )
    metrics = []
    for line in read(dest / "public.csv"):
        d = line["source"]
        split = {"MMBench": "en/dev", "POPE": "adversarial", "TextVQA": "val"}[d]
        names = {
            "MMBench": {"mean": "accuracy"},
            "TextVQA": {"mean": "soft_vqa"},
            "POPE": {"f1": "F1", "mean": "accuracy", "tpr": "TPR", "fpr": "FPR"},
        }[d]
        for col, label in names.items():
            metrics.append(
                metric(
                    d, split, line["arm"], label, float(line[col]) * 100, "%", ref(dest / "public.csv")
                )
            )
    finalize(
        "score1a",
        1,
        "score-only",
        [dest / (s + ".csv") for s in ["checks", "historical", "paired", "public", "transitions"]],
        dict(matched=14658, old_drift=0, scored=31987, bootstrap=2000, seed=42),
        metrics,
        ds=["MMBench", "POPE", "TextVQA"],
    )


if __name__ == "__main__":
    if sys.argv[1] == "e1":
        e1()
