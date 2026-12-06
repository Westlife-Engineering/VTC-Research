"""Sample per-card memory and the owner of every GPU compute process."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path


def query(field, values):
    out = subprocess.check_output(
        ["nvidia-smi", f"--query-{field}={values}", "--format=csv,noheader,nounits"], text=True, timeout=20
    )
    return [tuple(x.strip() for x in row) for row in csv.reader(out.splitlines()) if row]


def sample():
    cards = query("gpu", "index,uuid,memory.used,utilization.gpu")
    users = dict(row.split(None, 1) for row in subprocess.check_output(
        ["ps", "-eo", "pid,user"], text=True).splitlines()[1:])
    apps = [[uuid, pid, memory, users.get(pid, "?")]
            for uuid, pid, memory in query("compute-apps", "gpu_uuid,pid,used_memory")]
    return dict(t=time.time(), gpus=cards, apps=apps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--interval", type=float, default=5)
    opts = parser.parse_args()
    with opts.output.open("a", buffering=1) as stream:
        while True:
            try:
                stream.write(json.dumps(sample()) + "\n")
            except (subprocess.SubprocessError, OSError) as err:
                stream.write(json.dumps(dict(t=time.time(), error=str(err))) + "\n")
            time.sleep(opts.interval)


if __name__ == "__main__":
    main()
