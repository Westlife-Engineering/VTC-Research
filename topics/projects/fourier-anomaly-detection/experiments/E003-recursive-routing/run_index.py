"""Offline lookup of E003 run records. Pure standard library, no execution tree needed."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results"
INDEX = BASE / "registry.csv"


def render():
    records = {}
    for path in sorted((BASE / "runs").glob("*.json")):
        raw = path.read_bytes()
        run = json.loads(raw)
        assert run["run_id"] == path.stem and run["experiment_id"] == "E003"
        records[path.stem] = (run, hashlib.sha256(raw).hexdigest())
    assert records
    names = {rid: r["phase"] for rid, (r, _) in records.items()}
    assert len(set(names.values())) == len(names)
    out = io.StringIO(newline="")
    emit = csv.writer(out, lineterminator="\n").writerow
    emit(["phase", "outcome", "kind", "stage", "split", "gpu_hours", "parents",
          "decision", "config", "same_name_tables", "record", "record_sha256"])
    for rid, (r, sha) in records.items():
        name = names[rid]
        parents = " ".join(names[p] for p in r["parent_run_ids"])
        if name == "R00cpu":
            decision, config = "certify.py", ""
        else:
            config = f"configs/{name}.json"
            cfg = json.loads((ROOT / config).read_bytes())
            decision = cfg["decision"]
        assert (ROOT / decision).is_file()
        tables = f"{name}/source.json"
        emit([name, r["status"], r["kind"], r.get("stage", ""), " ".join(r["split"]),
              r["gpu_hours"], parents, "../" + decision, "../" + config if config else "",
              tables if (BASE / tables).is_file() else "", f"runs/{rid}.json", sha])
    return out.getvalue().encode("utf-8")


def check(data):
    assert INDEX.read_bytes() == data
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    for row in rows:
        for key in ("decision", "config", "same_name_tables", "record"):
            if row[key]:
                path = (BASE / row[key]).resolve()
                assert path.is_relative_to(ROOT) and path.is_file(), path
    return dict(rows=len(rows), sha256=hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["create"], ["check"]):
        sys.exit("usage: python -B run_index.py create|check (assertions required)")
    data = render()
    if sys.argv[1] == "create":
        with INDEX.open("xb") as fp:
            fp.write(data)
    print(check(data))
