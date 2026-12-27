"""DOSE5. Bind the two failed receipts and retries without altering any historical record."""

import csv, difflib, json, os
from pathlib import Path
from common import ROOT, OUT, save, sha
from scorecard import parents, table


def digest(path):
    return sha(path.read_bytes())


def verify(rid):
    d = ROOT / "runs" / rid
    reg = Path(os.environ["IED_EXP"]) / "results" / "runs" / f"{rid}.json"
    assert reg.read_bytes() == (d / "run.json").read_bytes()

    def read(name):
        return json.loads((d / name).read_bytes())

    r = read("run.json")
    c = read("config.json")
    attempt = read("attempt.json")
    assert r["run_id"] == c["run_id"] == rid and c["launch"] == r["command"]
    assert c["parent_run_ids"] == r["parent_run_ids"]
    assert c["tag"] == r["tag"]
    assert r["artifact_uri"] == str(d)
    assert digest(d / "config.json") == r["config_hash"]
    assert attempt["status"] == r["status"] and attempt["wall_s"] == r["acceptance"]["wall_s"] < 1800
    assert attempt["exit_code"] == r["acceptance"]["exit_code"]
    assert attempt["start"] == c["start"] == r["acceptance"]["started"]
    artifacts = read("artifacts.json")
    for name, item in list(artifacts.items()) + [(Path(x["uri"]).name, x) for x in r["evidence"]]:
        f = d / name
        assert f.stat().st_size == item["size_bytes"] and digest(f) == item["sha256"]
    assert {"artifacts.json", "stdout.log"} <= set(Path(x["uri"]).name for x in r["evidence"])
    index = read("source.json")
    assert digest(d / "source.json") == r["working_tree_hash"] == c["source"]
    for name, h in index.items():
        assert digest(d / "source" / name) == h
    entry = Path(c["command"][3]).relative_to(d / "source").as_posix()
    note = dict(
        tag=c["tag"],
        run_id=rid,
        status=r["status"],
        parents=" ".join(r["parent_run_ids"]),
        device=c["hardware"]["uuid"],
        seconds=attempt["wall_s"],
        files=len(artifacts),
        snapshot_files=len(index),
        record=digest(reg),
        config=digest(d / "config.json"),
        receipt=digest(d / "artifacts.json"),
        attempt=digest(d / "attempt.json"),
        log=digest(d / "stdout.log"),
        source=c["source"],
        entry=entry,
        entry_sha=index[entry],
    )
    return d, c, index, note


def changes(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def main():
    ids = parents()[:5]
    v = [verify(i) for i in ids]
    assert [z[1]["tag"] for z in v] == [
        "DOSE5-time",
        "DOSE5-time-r1",
        "DOSE5-time-check",
        "DOSE5-time-check-r1",
        "DOSE5-peak",
    ]
    table("audit.csv", [r[3] for r in v])
    delta = []
    for j in (0, 2):
        d, a, x, n = v[j]
        e, b, y, m = v[j + 1]
        assert (n["status"], m["status"]) == ("failed", "passed")
        assert a["parent_run_ids"] == b["parent_run_ids"] and ids[j] not in b["parent_run_ids"]
        assert (
            a["command"][:3] == b["command"][:3]
            and a["command"][4:] == b["command"][4:]
            and n["entry"] == m["entry"]
        )
        assert a["launch"].replace(a["tag"], b["tag"], 1) == b["launch"]
        assert set(changes(a, b)) <= {
            "command",
            "env",
            "free_bytes",
            "hardware",
            "launch",
            "run_id",
            "source",
            "start",
            "tag",
        }
        assert a["hardware"]["name"] == b["hardware"]["name"]
        for code, p, q in (("config", a, b), ("environment", a["env"], b["env"]), ("snapshot", x, y)):
            for key in changes(p, q):
                delta.append(dict(pair=j // 2, domain=code, key=key, before=p.get(key), after=q.get(key)))
    table("differences.csv", delta)
    failed, passed, old, new, peak = [q[0] for q in v]
    assert (failed / "latency.jsonl").stat().st_size == 0
    assert "AssertionError" in (failed / "stdout.log").read_text()
    assert "No module named 'windows.simulate'" in (old / "stdout.log").read_text()
    prior, after = [(x / "source/dose/real_time.py").read_text() for x in (failed, passed)]
    assert "x.topk(max(ks)).values.double()" in prior and "values.cpu().numpy().astype(float)" in after
    (OUT / "timer.diff").write_text(
        "".join(difflib.unified_diff(prior.splitlines(True), after.splitlines(True)))
    )
    assert v[2][2]["dose/real_time_check.py"] == v[3][2]["dose/real_time_check.py"]
    assert v[2][2]["dose/windows.py"] == v[3][2]["dose/window_layers.py"] and "dose/windows.py" not in v[3][2]
    for k in ("real", "window_effect"):
        assert (old / f"source/dose/{k}.py").read_text().replace("dose.windows", "dose.window_layers") == (
            new / f"source/dose/{k}.py"
        ).read_text()
    receipt = json.loads((new / "summary.json").read_bytes())
    assert receipt["run"] == ids[1] and receipt["exact_scores"] == 2340
    assert v[2][1]["parent_run_ids"] == [ids[1]]
    assert v[0][1]["parent_run_ids"][0] == v[4][1]["parent_run_ids"][0]
    events = [json.loads(line) for line in (passed / "latency.jsonl").read_text().splitlines()]
    assert len(events) == 780 and events[0]["phase"] == "warm" and events[0]["arm"] == "natural"
    precision = list(csv.DictReader((peak / "precision.csv").open()))
    first = precision[:3]
    assert [int(x["k"]) for x in first] == [2, 6, 2] and all(int(x["index"]) == 38 for x in first)
    assert events[0]["score"] == [float(r["host"]) for r in first]
    err = abs(float(first[1]["host"]) - float(first[1]["gpu"]))
    assert err == float(first[1]["abs_error"]) == 2.0**-54
    table("first.csv", first)
    save(
        "summary.json",
        dict(
            audited=ids,
            retries_missing_failed_parent=[ids[1], ids[3]],
            max_seconds=max(x[3]["seconds"] for x in v),
            source_checks=sum(x[3]["snapshot_files"] for x in v),
            artifact_checks=sum(x[3]["files"] for x in v),
            first_six_peak_difference=err,
            first_warm=events[0],
            validated=receipt,
            unchanged_history=True,
        ),
    )


if __name__ == "__main__":
    main()
