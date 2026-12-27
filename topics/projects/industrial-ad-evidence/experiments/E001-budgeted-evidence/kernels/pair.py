"""One locked GPU, separate child processes per T03 timing or dispatch backend."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import common


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--profile",action="store_true")
    ap.add_argument("--offset",type=int,default=0)
    ap.add_argument("--sides",type=int,nargs="+",required=True)
    ap.add_argument("--modes",nargs="+",choices=["native","packed","segmented","cached","mixed"],required=True)
    args=ap.parse_args()
    cfg=json.loads((common.OUT/"config.json").read_bytes())
    sources={}
    for run in cfg["parent_run_ids"]:
        data=json.loads(common.parent_file(run,"summary.json").read_bytes())
        if "stats" in data and "mode" in data:
            sources[data["mode"]]=run
    if "mixed" in args.modes:
        assert args.modes==["mixed"] and not args.profile
        sources["mixed"]=sources["native"]
    summary={}
    ids=None
    for mode in args.modes:
        common.expired()
        dest=common.OUT/mode
        dest.mkdir()
        args0=[sys.executable,"-B","-u",str(Path(__file__).with_name("bench.py")),mode,
               "--sides",*map(str,args.sides)]
        args0+=(["--profile"] if args.profile else ["--source",sources[mode],"--offset",str(args.offset)])
        env={**os.environ,"IED_OUT":str(dest)}
        print(mode,args0,flush=True)
        (dest/"invocation.json").write_text(json.dumps(dict(cmd=args0,out=str(dest))))
        subprocess.run(args0,env=env,check=True)
        summary[mode]=json.loads((dest/"summary.json").read_bytes())
        if not args.profile:
            plan=json.loads((dest/"plan.json").read_bytes())
            if ids is None:
                ids=plan["query_ids"]
            assert plan["query_ids"]==ids and summary[mode]["exclusive"]
    common.save("summary.json",dict(backends=summary,queried=ids,modes=args.modes,sides=args.sides,
                                    profile=args.profile,uuid=cfg["hardware"]["uuid"]))


if __name__=="__main__":
    main()
