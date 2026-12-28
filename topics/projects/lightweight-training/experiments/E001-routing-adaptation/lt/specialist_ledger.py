"""A13. Export checkpoint coverage and per-window diagnostics from the accepted training record."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from .locks import ROOT, digest
from .score_io import check

TRAIN = ROOT / "scores/a13-training"
SHA = "568a0bac38321ca97375d56e0eb18fabc7fde76cb19e42ed9894c29af7b67a33"
PHASES = (24, 48, 96, 144, 192)


def read():
    check(digest(TRAIN/"summary.json")==SHA, "training summary")
    summary = json.loads((TRAIN/"summary.json").read_bytes())
    check(not summary["preflight"] and summary["result"]==digest(TRAIN/"training.json"), "training file")
    return json.loads((TRAIN/"training.json").read_bytes())["reports"]


def export(reports):
    expected = {f"A13-{a}-{r}-{m}" for a in ("m512","t320")
                for r in ("wide","div") for m in ("base","slow")}
    check(set(reports)==expected, "incomplete A13 grid")
    inputs = {}
    for label,rec in sorted(reports.items()):
        steps = rec["steps"]
        _,a,r,m = label.split("-")
        lr = {"base":1e-4,"slow":5e-5}[m]
        check((rec["label"],rec["arch"],rec["route"],rec["lr"])==(label,a,r,lr), "arm assignment")
        check([u["step"] for u in steps]==list(range(1,193)) and
              all(u["lr"]==lr and u["grad"]>0 and u["down"]>0 for u in steps), "recorded updates")
        check(len({rec["saved"][str(i)]["model"] for i in (0,*PHASES)})==6,"checkpoint identity")
        previous = 0
        for end,window in zip(PHASES,rec["windows"],strict=True):
            x = rec["prefixes"][str(end)]
            hist = steps[:end]
            grad = [u["grad"] for u in hist]
            check(window["start"]==previous+1 and window["end"]==end and
                  math.isclose(statistics.fmean(t["ce"] for t in hist[previous:]),window["ce"]),
                  "window boundaries")
            check(all(x[k]==8*end for k in ("events","objects","images","route_views","routed_inputs")) and
                  x["questions"]==x["qids"]==x["semantic"]==24*end and
                  x["query_tokens"]==x["ref_tokens"]==16*24*end and
                  x["nonzero_lr"]==end and math.isclose(x["step_s"],sum(u["seconds"] for u in hist)),
                  "timing or coverage")
            check(inputs.setdefault((r,end),x["input_trace"])==x["input_trace"], "route alignment")
            if end==192:
                check(all(x[k]==v for k,v in rec["summary"].items()),"final coverage")
            yield dict(label=label,arch=a,route=r,mode=m,lr=lr,step=end,**x,
                       nonzero_grad=sum(v>0 for v in grad),
                       gpu_s=sum(v["gpu_s"] for v in rec["runs"]) if end==192 else None,
                       peak_bytes=max(v["peak_bytes"] for v in rec["runs"]) if end==192 else None,
                       online_ce=statistics.fmean(v["ce"] for v in hist),
                       grad_median=statistics.median(grad),grad_max=max(grad),
                       model=rec["saved"][str(end)]["model"],
                       **{"window_"+k:v for k,v in window.items()})
            previous=end


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,required=True)
    path=cli.parse_args().out
    rows=list(export(read()))
    with path.open("x",newline="") as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(path,len(rows),digest(path))


if __name__=="__main__":
    main()
