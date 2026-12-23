"""Publish CSV tables and vector figures from one independently pinned S0 result."""
from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
from io import StringIO
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch

from s0.manifest import is_digest
from s0.records import canonical, sha_file

from .report import analyse
from .sources import load_chain


CSV_MAX = 1_000_000


def write_csv(folder, name, rows):
    """Split long aggregate tables without losing rows or changing order."""
    fields = tuple(dict.fromkeys(key for row in rows for key in row))
    if not fields:
        return
    line = StringIO(newline="")
    writer = csv.writer(line, lineterminator="\n")

    def encode(values):
        line.seek(0)
        line.truncate(0)
        writer.writerow(values)
        return line.getvalue().encode("utf-8")

    header = encode(fields)
    part = 1
    payload = bytearray(header)
    for row in rows:
        record = encode(row.get(key) for key in fields)
        if len(payload) + len(record) >= CSV_MAX:
            (folder / f"{name}_{part:03d}.csv").write_bytes(payload)
            part += 1
            payload = bytearray(header)
        if len(payload) + len(record) >= CSV_MAX:
            raise ValueError(f"one {name} CSV row exceeds shareable size")
        payload.extend(record)
    filename = f"{name}.csv" if part == 1 else f"{name}_{part:03d}.csv"
    (folder / filename).write_bytes(payload)


def publish(folder, tables, source):
    if folder.exists():
        raise FileExistsError(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(folder.parent / ".matplotlib"))
    from .charts import figures

    with TemporaryDirectory(prefix=".analysis-", dir=folder.parent) as work:
        stage = Path(work) / "report"
        stage.mkdir()
        for name, rows in tables.items():
            write_csv(stage, name, rows)
        figures(stage, tables)
        source["outputs_sha256"] = {path.name: sha_file(path) for path in sorted(stage.iterdir())}
        (stage / "evidence.json").write_bytes(canonical(source))
        stage.rename(folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="root of the authorized formal S0 experiment")
    parser.add_argument("--data-lock-sha256", required=True)
    parser.add_argument("--final-sha256", required=True)
    parser.add_argument("--name", required=True, help="new report directory name within the run root's tmp-reports")
    args = parser.parse_args(argv)
    if not is_digest(args.data_lock_sha256) or not is_digest(args.final_sha256):
        parser.error("provide independently pinned final and data lock SHA-256 digests")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.name):
        parser.error("provide a simple report directory name")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("set CUDA_VISIBLE_DEVICES='' for this CPU-only analysis")
    runs = args.runs.resolve(strict=True)
    parent = runs / "tmp-reports"
    if parent.is_symlink():
        parser.error("tmp-reports must be a directory within the run root")
    output = parent / args.name
    if output.exists() or output.is_symlink():
        parser.error("choose a new report directory")
    cohort, chain, evidence = load_chain(runs, args.final_sha256, args.data_lock_sha256)
    validation_final = evidence.get("validation_final")
    tables, verified = analyse(cohort, chain, validation_final=validation_final)
    files = Path(__file__).parent.glob("*.py")
    provenance = {
        "schema": "e003-s0-analysis4096-v2" if validation_final is not None else "e003-s0-analysis4096-v1",
        "claim_scope": "local-measurement on the frozen design cohort used for model selection",
        **evidence,
        **verified,
        "analysis_source_sha256": {path.name: sha_file(path) for path in sorted(files)},
        "packages": {"numpy": np.__version__, "torch": str(torch.__version__), "matplotlib": version("matplotlib")},
    }
    publish(output, tables, provenance)
    print(output)


if __name__ == "__main__":
    main()
