"""Separate Python installations of the same 7B weights under one acquired GPU lock."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from common import OUT,expired,save


def main():
    ctrl,archive,*prior=json.loads((OUT/"config.json").read_bytes())["parent_run_ids"]
    results=[]
    names=["b18","b12_16_18","band16_23"]
    if sys.argv[1:]==["--reverse"]:
        names.reverse()
    else:
        assert not sys.argv[1:]
    for policy in names:
        expired()
        folder=OUT/policy
        folder.mkdir()
        env={**os.environ,"IED_OUT":str(folder)}
        command=[sys.executable,"-B","-u",str(Path(__file__).with_name("cold.py")),policy,ctrl,archive]
        subprocess.run(command+[str(time.perf_counter_ns())],env=env,check=True)
        results.append(json.loads((folder/"summary.json").read_bytes()))
    save("summary.json",dict(models=results))


if __name__=="__main__":
    main()
