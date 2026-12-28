"""DScale7. Select on all three original tasks, test the visible quadrant separately."""
import csv
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np

from . import axis_fork as TRAIN, axis_probe as PROBE, view_choice as shared
from . import fit_choice as fc, fit_read as fr, scale_choice as sc
from .axis_probe import ARMS, NETS, STEPS
from .locks import ROOT, digest
from .scale_choice import BASE, FIXED, weights_of
from .score_io import check
from .view_choice import controls, jobs

FAMILY = "DScale7"
SOURCE_FILES = ("axis_probe","axis_fork","axis_questions","view_fork","view_diversity","data_build")
RECEIPT = "axis_choices.json"
OUTPUTS = (shared.OUTPUTS - {shared.RECEIPT}) | {RECEIPT}
PRIMARY = "factored_minus_reword"
JOINT = "factored_minus_coarse_first_minus_coarse_last_plus_replay"

# Bind each entry point to DScale7, including calls made during selection replay.
AXIS = sys.modules[__name__]
resolve = partial(shared.resolve, study=AXIS)
candidates = partial(shared.candidates, study=AXIS)
choose = partial(shared.choose, study=AXIS)
endpoints = partial(shared.endpoints, study=AXIS)
release = partial(shared.release, study=AXIS)
source = partial(shared.source, study=AXIS)
new_run = partial(shared.new_run, study=AXIS)
collect = partial(shared.collect, study=AXIS)
selection = partial(shared.selection, study=AXIS)
main = partial(shared.main, study=AXIS)


def modules():
    return dict(sc.modules(), **{m:digest(Path(__file__).with_name(m+".py")) for m in
                (*SOURCE_FILES,"axis_choice","view_choice","supervision_ledger","fit_training","continuation")})


def audit_receipt(path,scale_path=None):
    c = shared.audit_receipt(path,scale_path,study=AXIS)
    with (path.parent/"sources.csv").open() as file:
        sources = list(csv.DictReader(file))
    for row in sources:
        row["step"] = int(row["step"])
        row["reused"] = int(row["reused"])
        check(row["stage"] == "select" and row["reused"] == int(row["mode"] not in ARMS),
              "wrong selection source")
    check(fr.sha(sources) == c["provenance"] and len(sources) == len(c["candidate_weights"])
          and weights_of(sources) == {(a,m,t):h for a,m,t,h in c["candidate_weights"]},
          "selection provenance")
    for table in ("grid","decisions"):
        with (path.parent/(table+".csv")).open() as file:
            check(list(csv.DictReader(file)) == [{k:str(v) for k,v in r.items()} for r in c[table]],
                  "choice table "+table)
    return c


def check_exposure(a,m,summary,evidence,shared_traces):
    changed = 2304 if m in ("coarse_first","coarse_last") else 4608
    semantic = 0 if m == "reword" else changed
    check(m in ARMS and summary["axis_arm"] == m and summary["arch"] == a
          and summary["changed_prompts"] == changed and summary["changed_semantics"] == semantic,
          "wrong axis supervision")
    full = evidence["full_exposure"]
    check(full["events"] == 5376 and full["questions"] == 16128
          and full["images"] == full["objects"] == full["route_views"] == 3072
          and full["visual_inputs"] == full["query_inputs"] == 3072
          and full["refs"] == 120 and full["ref_objects"] == 24
          and full["qids"] == full["image_prompts"] == 9216 + changed
          and full["semantic"] == 9216 + semantic and full["stems"] <= full["prompts"]
          and evidence["manifest"] == TRAIN.sf.SUFFIX[TRAIN.PANEL], "unexpected exposure")
    fr.stable(shared_traces,m,full["input_trace"])


def branches(path,scale):
    audits,points = shared.branches(path,scale,study=AXIS)
    # Shared controls are read from the already locked selection ledger. Never
    # count their cost again or dispatch them as new DScale7 runs.
    check(set(audits) == {f"{family}-{m}-{a}" for a in NETS
                          for family,arms in (("DScale3",sc.MODES),(FAMILY,ARMS)) for m in arms},
          "training ledger coverage")
    for record in audits.values():
        s = record["summary"]
        check(s["steps"] == s["nonzero_lr"] == s["measured_changes"] == 288
              and s["full_steps"] == s["full_nonzero_lr"] == 672
              and s["events"] == 2304 and s["questions"] == 6912
              and 0 < s["step_s"] <= s["optimizer_s"] < s["wall_s"] < s["gpu_s"]
              and s["gpu_s"] == sum(part["gpu_s"] for part in record["evidence"]["segments"]),
              "training coverage or cost")
    return audits,points


def metric_line(rows,arr,stage):
    visible = np.array([r["visibility"] == "visible" for r in rows])
    return dict(shared.metric_line(rows,arr,stage), visible_loc_ce=float(arr["loc_ce"][visible].mean()))


def contrasts(values,policies):
    """The same object order applies to both first differences and interactions."""
    for z in policies:
        def pair(name,sides):
            effects = {}
            for a in NETS:
                left,right = sides(a)
                yield a,name,z,left,right
                effects[a] = right-left
            yield "interaction",name,z,effects["m512"],effects["t320"]

        yield from pair(PRIMARY,lambda a:(values[a,"reword",z],values[a,"factored",z]))
        yield from pair(JOINT,lambda a:(values[a,"coarse_last",z]-values[a,"replay",z],
                                        values[a,"factored",z]-values[a,"coarse_first",z]))
        for n in (*sc.MODES,BASE):
            for m in ARMS:
                yield from pair(m+"_minus_"+n,lambda a:(values[a,n,"384" if n == BASE else z],values[a,m,z]))


def paired(data,rows,decisions,controls,weights,*,selection=False):
    cells = endpoints(decisions,controls)
    policies = tuple(map(str,FIXED))+("chosen",)
    if selection:
        cells.update({(a,m,"480"):(a,m,480) for a in NETS for m in (*ARMS,*sc.MODES)})
        policies += ("480",)
    check(set(data) == set(cells.values()), "unexpected comparisons")
    state = np.asarray([r["visibility"] for r in rows])
    metrics = (("loc_ce","visible"), ("loc_hit","visible"), ("singles","visible"),
               ("joint_strict","visible"), ("ce","all"), ("vis_alarm","visible"),
               ("vis_alarm","normal"), ("vis_alarm","invisible"), ("type_hit","visible"),
               ("vis_ce","all"), ("type_ce","all"), ("loc_ce","all"), ("hit","all"),
               ("brier","all"), ("loc_hit","all"), ("singles","all"))
    out = []
    for field,subset in metrics:
        keep = state == subset if subset != "all" else np.ones(len(rows),bool)
        indices = np.flatnonzero(keep)
        w = weights[:,keep]
        check(keep.any() and (w.sum(axis=1)>0).all(), "empty product draw")
        w = w/w.sum(axis=1,keepdims=True)
        values = {k:data[v][field][keep] for k,v in cells.items()}
        for a,name,z,left,right in contrasts(values,policies):
            delta = right-left
            lo,hi = fc.ci(w@delta)
            binary = (a in NETS and name != JOINT
                      and field in ("loc_hit","type_hit","singles","joint_strict","vis_alarm"))
            up = indices[delta>0].tolist() if binary else None
            down = indices[delta<0].tolist() if binary else None
            out.append(dict(arch=a,contrast=name,policy=z,metric=field,subset=subset,n=len(delta),
                            before=float(left.mean()),after=float(right.mean()),delta=float(delta.mean()),
                            lo=lo,hi=hi,draws=len(w),up=len(up) if binary else None,
                            down=len(down) if binary else None,
                            up_indices=json.dumps(up) if binary else None,
                            down_indices=json.dumps(down) if binary else None))
    return out


if __name__ == "__main__":
    main()
