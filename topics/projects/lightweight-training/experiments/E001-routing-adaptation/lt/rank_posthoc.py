"""Q3 exploratory additions after inspecting arm means. Read the same frozen control inputs."""
import argparse
import os
from pathlib import Path
import sys

from . import rank_calibration as rc
from .control_score import digest, read
from .score_io import check

ORIGINAL = "rank-calibration-Q3-20261228T041616Z-gpu41-85b464c9-2984-47f1-bf41-626458ffc241"
SUMMARY = "208f8b812dffe5b26e4f663faa56cb30025a488f3a2fe78be08fb2f390c7b9ba"


def comparisons():
    wide = tuple(t+".64.wide" for t in ("original","repeat","stratified","stratrepeat"))
    out = dict(original_repeat=wide[:2],stratified_repeat=wide[2:],order_interaction=wide)
    return {**out,**{name:v for name,v in rc.comparisons("Q3").items()
                   if name in ("wide-global_at_wide","wide-global_at_global","wide-global_interaction")}}


def main():
    from .pixel_audit import save
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=4
          and a.out.resolve().parent==root/"scores" and not a.out.exists(),"CPU, new output")
    prior = root/"scores"/ORIGINAL
    check(digest(prior/"summary.json")==SUMMARY,"Q3 summary")
    old = read(prior/"summary.json")
    check(digest(Path(rc.__file__))==old["code"] and all(digest(rc.EXP/"lt"/(n+".py"))==h
          for n,h in old["dependencies"].items()),"frozen analysis code")
    panels,labels,data,meta = rc.collect(root,"Q3")
    check(all(old[k]==v for k,v in meta.items()),"original inputs changed")
    contrasts = comparisons()
    tables = rc.analyze(*rc.align(panels,data),labels,contrasts,old["bootstrap"],old["seed"])
    save(a.out,tables,dict(posthoc=True,original=ORIGINAL,prior_sha256=SUMMARY,comparisons=contrasts,
                           aliases=meta["aliases"],scores=meta["scores"],args=sys.argv,
                           code=digest(Path(__file__)),seed=old["seed"],bootstrap=old["bootstrap"]))
    check(all(digest(a.out/n)==h for n,h in old["outputs"].items() if n!="effects.csv"),"Q3 level drift")
    print(a.out,digest(a.out/"summary.json"))


if __name__=="__main__":
    main()
