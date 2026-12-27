"""Publish in-branch and cross-branch evidence even when both actions change."""
from collections import Counter, defaultdict
import sys
from reference_tables import Export, flow_checks, PAIR, BINARY, project

ROLES = {**BINARY, "A192":"H", "j12_joint":"H"}
KEY = [*PAIR,"size"]
COUNTS = ["images","set_change","score_change","rescued","lost","same_set_alarm_flip",
          "threshold_only_flip","threshold_canceled","fixed_alarm_flip"]
BINARY_ARMS = ("b6_", "e17_", "l11_", "m15_", "c18_", "r14_", "r09_", "r21_")


def routes(flow, actions):
    keep = {tuple(row[k] for k in KEY):row for row in flow
            if row["size"]!="calibration" and all(row[m].startswith(BINARY_ARMS) for m in ("candidate","reference"))}
    assert keep
    joint = defaultdict(lambda:defaultdict(Counter))
    for row in actions:
        key = tuple(row[k] for k in KEY)
        if key not in keep:
            continue
        event = ROLES[row["previous_action"]] + ROLES[row["action"]]
        joint[key][event].update({k:int(row[k]) for k in COUNTS})
    assert joint.keys() == keep.keys()
    summary, breakdown = [], []
    for key,v in sorted(joint.items()):
        base = keep[key]
        head = project(base,KEY)
        for k in COUNTS:
            assert int(base[k]) == sum(s[k] for s in v.values())
        changes = v["LH"] + v["HL"]
        within = v["LL"] + v["HH"]
        summary.append(dict(**head,**project(base,COUNTS),changes=changes["images"],
                            within_set_change=within["set_change"],within_rescued=within["rescued"],
                            within_lost=within["lost"],cross_set_change=changes["set_change"],
                            cross_rescued=changes["rescued"],cross_lost=changes["lost"]))
        for event in ("LL","LH","HL","HH"):
            breakdown.append(dict(**head,ref_to_arm=event,**{k:v[event][k] for k in COUNTS}))
    return summary,breakdown


def export(tag):
    ex=Export(tag)
    flow=flow_checks(ex,tag)
    rows=ex.source(tag,"flows_by_action.csv")
    summary,parts=routes(flow,rows)
    ex.add("changes",summary)
    ex.add("by_gate",parts)
    if tag=="I21":
        ex.add("unchanged",unchanged(parts))
    ex.end()


def unchanged(parts):
    """For each one-side intervention, check the other side never changed LM evidence."""
    output=[]
    for r in parts:
        name=r["candidate"]
        if not name.startswith("r21_"):
            continue
        _,cap,gate,suffix=name.split("_")
        ref="b6_p_bin" if gate=="orig" else f"r14_{cap}_ssf"
        if r["reference"]!=ref:
            continue
        direction=r["ref_to_arm"]
        if direction[0]!=direction[1]:
            assert not r["images"]
        elif suffix.upper()!=direction[0]:
            assert r["set_change"]==r["score_change"]==r["threshold_canceled"]==r["fixed_alarm_flip"]==0
            assert r["same_set_alarm_flip"]==r["threshold_only_flip"]==r["rescued"]+r["lost"]
            output.append(dict(**r,changed_side=suffix.upper(),unchanged_side=direction[0]))
    assert len(output)==2*2*2*2*3
    return output


if __name__=="__main__":
    for tag in sys.argv[1:]:
        export(tag)
