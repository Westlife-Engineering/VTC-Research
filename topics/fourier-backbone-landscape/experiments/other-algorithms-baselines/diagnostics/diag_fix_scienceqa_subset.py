"""One-off correction of the ScienceQA-IMG crop subset (CPU only).

diag_prepare_scienceqa.py wrote ``docs.select(run).data.table``: the indices of a selection are not
part of ``.data.table``, so the file held all 2,017 rows instead of the 1,750 non-square questions.
This rewrites the parquet as those 1,750 run rows in run order, checks every row against the native
document the preparation record names, and appends the correction to that record (plan.json keeps
its ids and is not rewritten).
"""

import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "fourier-llava"))

import diag_common as common  # noqa: E402
from protocol import offline  # noqa: E402


def main():
    offline()
    from offline_tasks import native
    dest = common.INPUTS / "scienceqa"
    record_path = common.RECORDS / "scienceqa-prep.json"
    record = json.loads(record_path.read_text())
    if "corrections" in record:
        raise SystemExit("The preparation record is already corrected")
    parquet = dest / "subset.parquet"
    old_sha = common.digest(parquet)
    if old_sha != record["files"]["parquet_sha256"]:
        raise ValueError("The parquet is not the file the preparation record describes")
    full = pq.read_table(parquet)
    if full.num_rows != 2017 or full.to_pylist() != native("scienceqa_img").test_docs().data.table.to_pylist():
        raise ValueError("The written file is not the native test order")
    run = [i for _, i in record["run_ids"]]
    nonsquare = {i for i in range(2017) if record["documents"][i]["shape"] != "square"}
    if len(run) != 1750 or run != sorted(set(run)) or set(run) != nonsquare:
        raise ValueError("The prepared run documents are not exactly the non-square questions")
    plan = json.loads((dest / "plan.json").read_text())
    if any(plan["docs"][str(j)]["doc"] != i for j, i in enumerate(run)):
        raise ValueError("plan.json does not follow the run order")
    kept = full.take(run)
    tmp = parquet.with_suffix(".tmp")
    pq.write_table(kept, tmp)
    if kept.num_rows != 1750 or pq.read_table(tmp).to_pylist() != kept.to_pylist():
        raise ValueError("The rewritten parquet differs from the selected rows")
    tmp.replace(parquet)
    record["files"]["parquet_rows"] = 1750
    record["files"]["parquet_sha256"] = common.digest(parquet)
    record.setdefault("corrections", []).append(dict(
        at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        defect="subset.parquet held all 2,017 test rows: docs.select(run).data.table drops the indices of the "
               "selection (diag_prepare_scienceqa.py); the crop run would have evaluated square images and "
               "checked documents against the wrong plan entries",
        detection="diag_resume.py --dry-run refused the file; no crop run had started",
        fix="parquet rewritten as the 1,750 non-square rows in run order (full.take(run)); plan.json, task.yaml "
            "and the expected digests are unchanged",
        old_parquet_sha256=old_sha, old_rows=2017, new_parquet_sha256=record["files"]["parquet_sha256"],
        new_rows=1750, plan_sha256=common.digest(dest / "plan.json")))
    text = json.dumps(record, ensure_ascii=False, indent=1) + "\n"
    record_path.write_text(text)
    (dest / "record.json").write_text(text)
    print(json.dumps(record["corrections"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
