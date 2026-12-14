"""Recheck the four indexes, local receipts, run DAG and byte-for-byte published tables."""

from __future__ import annotations
from shared.closeout import *
from shared.holdout import check_seal, LOCK
import argparse, collections

SEAL_SHA = "5c3351b69dabe41b13571643f4e09aa32d5e1cf87ffa6662b2e7fef1f9c2a859"
ASSET_SHA = "bff4c6217e488ce30c491f58a0f8d4233f4acc5d863db6be9bb84c0ca38d7589"
OUT = T / "results"


def write_csv(p, rows):
    assert rows
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(p.name + ".part")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def local(v):
    assert v.startswith("ssh://gpu41/")
    return Path(v.removeprefix("ssh://gpu41"))


def registrations():
    out = {}
    metric_count = 0
    for num, ex in EXP.items():
        d = ex / "results"
        lines = [json.loads(l) for l in (d / "runs.jsonl").read_text().splitlines()]
        files = {p.stem: load(p) for p in (d / "runs").glob("*.json")}
        assert len(lines) == len(files) == len(set(x["run_id"] for x in lines))
        assert {x["run_id"]: x for x in lines} == files
        checks = load(d / "acceptance.json")
        assert set(checks) == set(files)
        from_runs = []
        for rid, v in files.items():
            assert rid == v["run_id"] and v["experiment_id"] == f"E{num:03d}"
            assert checks[rid] == v["acceptance"]
            assert v == load(R / "registration" / (rid + ".json")) and rid not in out
            out[rid] = v
            assert all((ROOT / f).is_file() for f in v["source_records"])
            for m in v.get("metrics", []):
                assert math.isfinite(m["value"]) and (ROOT / m["source"]).is_file()
                from_runs.append(dict(run_id=rid, **{k: str(z) for k, z in m.items()}))

        def key(m):
            return tuple(sorted(m.items()))

        entries = read(d / "metrics.csv")
        assert sorted(map(key, entries)) == sorted(map(key, from_runs)), ex
        metric_count += len(entries)
    done = set()

    def visit(id_, trail):
        if id_ in done:
            return
        assert id_ not in trail and id_ in out, (trail, id_)
        for prev in out[id_]["parent_run_ids"]:
            visit(prev, [*trail, id_])
        done.add(id_)

    for rid in out:
        visit(rid, [])
    assert len(done) == len(out)
    return out, metric_count


def audit_launchers(run, cfg):
    """Compare the actual worker command and pin with the resolved Run."""
    if not cfg.get("jobs"):
        return
    for p in run.glob("attempt-??/[0-7].json"):
        receipt = load(p)
        cmd = receipt["command"]
        assert cmd[:2] == ["taskset", "-c"] and cmd[3:6] == [cfg["interpreter"], "-u", "-m"], (run, p)
        assert cmd[6:9] == [cfg.get("worker", "shared.worker"), str(run), str(p.parent)]
        assert receipt["config_sha"] == digest(run / "config.json")
        assert receipt["pythonpath"].split(os.pathsep)[0] == str(run / "snapshot")
        assert int(p.stem) == receipt["index"]
    if cfg["kind"] in ("sdpa_timing", "sdpa_cal", "sdpa_test") or (
        cfg["kind"] in ("profile", "backend_diagnostic", "host_control") and cfg["backend"] == "sdpa"
    ):
        attachment = R / "inputs/backend-protocol.json"
        assert digest(attachment) == cfg["files"]["inputs/backend-protocol.json"]
        assert cfg["backend"] == "sdpa"
        policy = load(attachment)["protocol"]
        assert policy["industrial_lock"] == SEAL_SHA
        assert digest(EXP[4] / "SDPA.md") == policy["plan"]
        assert digest(EXP[4] / "sdpa.py") == policy["launcher"]
        assert cfg["engine_patch"] == policy["patch"]
        assert digest(run / "snapshot/shared/engine.unmodified") == policy["patch"]["before"]
        assert cfg["code"]["shared/engine.py"] == policy["patch"]["after"]
    if cfg["kind"] in ("r2_parity", "r2_attention"):
        extension = R / "inputs/r2-backend.json"
        policy = load(extension)["protocol"]
        assert cfg["backend"] == "sdpa" and cfg["files"]["inputs/r2-backend.json"] == digest(extension)
        base = R / policy["primary"]
        assert (
            digest(base / "config.json") == policy["config"]
            and digest(base / "complete.json") == policy["receipt"]
        )
        orig = load(base / "config.json")
        probe = cfg["kind"] == "r2_parity"
        assert cfg["jobs"] == ([policy["reference"]] if probe else orig["jobs"])
        changed = {"shared/engine.py", "shared/parity.py"} if probe else {"shared/engine.py"}
        assert cfg["patches"] == {k: policy["changes"][k] for k in changed}
        for k, h in orig["code"].items():
            if k in changed:
                assert (
                    digest(run / "snapshot" / (k + ".original")) == h == policy["changes"][k]["before"]
                )
                h = policy["changes"][k]["after"]
            assert cfg["code"][k] == h
        for name, h in policy["documents"].items():
            assert digest(EXP[2] / name) == digest(run / "snapshot" / name) == h
    if cfg["kind"] == "backend_diagnostic":
        diagnostic = R / "inputs/drift-checks.json"
        assert digest(diagnostic) == cfg["files"]["inputs/drift-checks.json"]
        policy = load(diagnostic)["protocol"]
        for key, filename in (
            ("dispatch", "bridge.py"),
            ("worker", "bridge_worker.py"),
            ("declaration", "DRIFT.md"),
        ):
            assert policy[key] == digest(EXP[4] / filename) == digest(run / "snapshot/bench" / filename)
    if cfg["kind"] == "host_control":
        lockfile = R / "inputs/host-control.json"
        assert digest(lockfile) == cfg["files"]["inputs/host-control.json"]
        policy = load(lockfile)["protocol"]
        assert cfg["card"] == policy["card"] and cfg["suite"] == "main"
        for name, h in policy["files"].items():
            assert digest(EXP[4] / name) == digest(run / "snapshot/bench" / name) == h
        (worker,) = list(run.glob("attempt-??/[0-7].json"))
        v = load(worker)
        assert [v["index"], v["uuid"]] == cfg["card"]
        assert [
            f
            for f in R.glob("20*/attempt-??/[0-7].json")
            if f != worker and load(f)["start"] < v["end"] and load(f).get("end", 0) > v["start"]
        ] == []
    if cfg["kind"] in ("timing", "sdpa_timing", "host_control"):
        is_segment = cfg["suite"] == "segments"
        assert cfg["worker"] == ("bench.measure_segments" if is_segment else "bench.measure")
        if is_segment:
            add = load(R / "inputs/segment-scope.json")
            assert cfg["amendment"] == add["amendment"]
            assert cfg["code"]["bench/measure_segments.py"] == cfg["amendment"]["generated"]
            assert cfg["code"]["bench/measure.py"] == cfg["amendment"]["original"]


def audit_retests(runs):
    batches = defaultdict(list)
    summaries = {}
    for key, rec in runs.items():
        if "tag" not in rec or rec["status"] != "passed":
            continue
        cfg = load(local(rec["config_uri"]))
        if cfg.get("kind") in ("timing", "sdpa_timing") and cfg["suite"] != "iso":
            batches[cfg["backend"], cfg["scale"], cfg["suite"]].append((cfg["created"], key))
        if rec["tag"].removeprefix("sd") in ("bench7", "bench3", "split7", "split3"):
            summary = load(R / key / "outputs/summary.json")
            backend = "sdpa" if rec["tag"].startswith("sd") else "eager"
            scope = (backend, summary["scale"], summary["suite"])
            assert scope not in summaries
            summaries[scope] = cfg["parents"][1:]
    assert (
        set(batches)
        == set(summaries)
        == {
            (backend, s, k)
            for backend in ("eager", "sdpa")
            for s in ("7B", "3B")
            for k in ("main", "segments")
        }
    )
    for scope, items in sorted(batches.items()):
        previous = []
        for _, rid in sorted(items):
            cfg = load(R / rid / "config.json")
            if previous:
                assert cfg["parents"] == previous
                assert cfg["parent_receipts"] == {p: digest(R / p / "complete.json") for p in previous}
            else:
                assert "parent_receipts" not in cfg
            previous.append(rid)
        assert summaries[scope] == previous


def audit(tag, v, full):
    run = idrun(tag)
    config = local(v["config_uri"])
    assert run.name == v["run_id"] and v["artifact_uri"] == uri(run)
    assert config.parent == run and v["config_hash"] == digest(config)
    cfg = load(config)
    audit_launchers(run, cfg)
    assert v["git_commit"] == PARENT == cfg.get("base", PARENT)
    assert v["environment"]["sha256"] == digest(local(v["environment"]["uri"]))
    assert v["hardware"]["host"] == "gpu41"
    for d, desc in v["dataset_revision"].items():
        assert desc["sha256"] == digest(manifest(d))
    for model, rev in v["model_revision"].items():
        assert REV[model] == rev
    status_row = progress(tag)
    assert status_row["state"] == {"passed": "finished", "failed": "failed"}[v["status"]], tag
    assert math.isclose(status_row["gpu_hours"], v["gpu_hours"], abs_tol=1e-10)
    assert status_row["rows"] == v["acceptance"]["rows"]
    assert v["attempts"][0]["workers"] == process_info(tag)
    if v["status"] == "passed":
        assert v["acceptance"]["rows"] == v["acceptance"]["expected"]
        assert all(x["exit"] == 0 for x in v["attempts"][0]["workers"])
    else:
        assert v["attempts"][0]["exception"] and any(x["exit"] for x in v["attempts"][0]["workers"])
    (idx,) = v["evidence"]
    src = run / "artifacts.json"
    records = load(src)
    assert (
        idx["uri"] == uri(src)
        and digest(src) == idx["sha256"]
        and src.stat().st_size == idx["size_bytes"]
    )
    table = {q["path"]: q for q in records["files"]}
    assert len(table) == len(records["files"]) == idx["contained_files"]
    assert sum(f["size_bytes"] for f in table.values()) == records["bytes"] == idx["contained_bytes"]
    for path, meta in table.items():
        p = run / path
        assert p.is_file() and p.stat().st_size == meta["size_bytes"], p
        if (
            full
            or p.suffix in (".py", ".sh", ".done", ".json", ".csv")
            and meta["size_bytes"] <= 204800
        ):
            assert digest(p) == meta["sha256"], p
    for p, h in cfg.get("files", {}).items():
        assert digest(R / p) == h, (tag, p)
    snap = local(v["snapshot_uri"])
    if isinstance(cfg.get("code"), dict):
        for f, h in cfg["code"].items():
            assert table[str((snap / f).relative_to(run))]["sha256"] == h, (snap, f)
    if (run / "complete.json").is_file():
        receipt = load(run / "complete.json")
        assert receipt["config"] == v["config_hash"]
        for name, q in receipt.get("outputs", {}).items():
            assert table[name]["sha256"] == q["sha"] and table[name]["size_bytes"] == q["bytes"]
    return table, status_row


def sources(records):
    # A shared validation table can be linked to multiple Runs. Identify the
    # original output by digest, favoring the same basename when it is shared.
    index = defaultdict(list)
    for tag, table in records.items():
        for name, v in table.items():
            if name.startswith("outputs/"):
                index[v["sha256"]].append((tag, name))
    matches = []
    for i, ex in EXP.items():
        d = ex / "results"
        for p in sorted(d.rglob("*")):
            if (
                not p.is_file()
                or "runs" in p.relative_to(d).parts
                or p.name in ("acceptance.json", "runs.jsonl", "metrics.csv")
            ):
                continue
            h = digest(p)
            options = index[h]
            assert options, ("No source for published table", p)
            options.sort(key=lambda o: (Path(o[1]).name != p.name, o))
            t, source = options[0]
            matches.append(
                dict(
                    experiment=f"E{i:03d}",
                    path=str(p.relative_to(T)),
                    tag=t,
                    run=idrun(t).name,
                    original=source,
                    bytes=p.stat().st_size,
                    sha256=h,
                    identical_outputs=len(options),
                )
            )
    return matches


def verify_archive(full=False, partial=False, write=False):
    assert digest(LOCK) == SEAL_SHA and digest(EXP[3] / "results/assets.lock.json") == ASSET_SHA
    check_seal()
    addon = R / "inputs/segment-scope.json"
    assert digest(addon) == "05aafbd77e3bb87f4db26fefe4e4646aa2d05af4fe724c9e385a967f59078bee"
    update = load(addon)
    assert update["industrial_lock"] == SEAL_SHA
    assert digest(R / "qa-scope.log") == update["cpu_test"]
    for script, h in update["modules"].items():
        assert digest(EXP[4] / script) == h
    runs, n = registrations()
    if not partial:
        audit_retests(runs)
    tags = {v["tag"]: v for rid, v in runs.items() if rid not in OLD}
    assert len(tags) + len(OLD) == len(runs)
    ids = {p.stem[:-3] for p in R.glob("*-id")}
    pending = sorted(ids - set(tags))
    if not partial:
        assert not pending, pending
    assert set(tags) <= ids
    files = {}
    receipts = []
    for tag, v in sorted(tags.items(), key=lambda p: p[1]["run_id"]):
        table, m = audit(tag, v, full)
        files[tag] = table
        rec = v["evidence"][0]
        receipts.append(
            dict(
                experiment=v["experiment_id"],
                tag=tag,
                kind=v["kind"],
                status=v["status"],
                run=v["run_id"],
                parents=" ".join(runs[y].get("tag", y) for y in v["parent_run_ids"]),
                start=m["start"],
                end=m["end"],
                GPUs=len(v["hardware"]["uuids"]),
                gpu_hours=f"{m['gpu_hours']:.8f}",
                expected=m["planned"],
                emitted=m["rows"],
                reason=v["attempts"][0]["exception"] or "",
                config_hash=v["config_hash"],
                manifest=rec["uri"],
                bytes=rec["contained_bytes"],
                files=len(table),
                sha256=rec["sha256"],
            )
        )
    copies = sources(files)
    verdict = dict(
        runs=len(tags),
        historical=len(OLD),
        by_status=dict(Counter(v["status"] for v in tags.values())),
        generated_metrics=n,
        published=len(copies),
        checksummed_bytes=sum(x["bytes"] for x in receipts),
        files=sum(map(len, files.values())),
        ignored_pending=pending,
        config_matches=len(tags),
        lock=SEAL_SHA,
        segment_addendum=digest(addon),
        full_scan=full,
        remote_replica=False,
    )
    if write:
        assert not partial and full and not pending
        OUT.mkdir(exist_ok=True)
        write_csv(OUT / "runs.csv", receipts)
        write_csv(OUT / "sources.csv", copies)
        atomic(OUT / "archive.json", verdict)
    if not partial and (OUT / "archive.json").exists():
        old = load(OUT / "archive.json")
        assert all(old[k] == v for k, v in verdict.items() if k != "full_scan")
        assert {r["path"]: r["sha256"] for r in read(OUT / "sources.csv")} == {
            r["path"]: r["sha256"] for r in copies
        }
    return verdict


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true", help="hash every byte in the Run manifests")
    p.add_argument("--partial", action="store_true", help="allow named runs still in progress")
    p.add_argument(
        "--write", action="store_true", help="produce the compact verified indexes for local closeout"
    )
    a = p.parse_args()
    print(json.dumps(verify_archive(a.full, a.partial, a.write), indent=1))
