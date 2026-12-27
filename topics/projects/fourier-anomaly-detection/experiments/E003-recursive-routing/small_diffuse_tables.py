"""R70. Audit the six local-vs-merged pairs and report original/current gate membership."""
from collections import Counter,defaultdict
from control import E,sha
from reference_tables import Export,flow_checks
from tables import project


def publish():
    ex=Export("G70")
    s=ex.source("G70","summary.json")
    assert s["images"]==12221 and s["parent_checks"]==73326 and s["gate_checks"]==36663
    assert not s["new_forwards"] and len(s["cells"])==12
    assert sum(x["images"] for x in s["origins"])==73326
    ex.add("origins",s["origins"])
    names={tuple(v):k for k,v in s["cells"].items()}
    contrasts={(a,names[b,h,False]) for (b,h,c),a in names.items() if c}
    assert len(contrasts)==6
    groups=defaultdict(Counter)
    den=defaultdict(Counter)
    keys=("dataset","role","size","arm","old_branch","new_branch")
    nums=("images","to_b","from_b","set_changed","score_changed","binary_set_changed","binary_score_changed")
    actions={"L":"X_RO_2_FO","B":"A5_side_3"}
    for r in ex.source("G70","flows.csv"):
        arm=r["arm"]
        b,h,c=s["cells"][arm]
        assert r["parent"]==names["full",h,c] and r["binary_arm"]==names[b,h,False]
        if not c:
            assert int(r["binary_set_changed"])==int(r["binary_score_changed"])==0
            continue
        reg=r["new_branch"]
        assert (arm,r["binary_arm"]) in contrasts
        u={"ub":"X_OO_8_FO","j":"j12_joint"}[h]
        assert r["new_action"]==dict(actions,U=u)[reg]
        assert r["binary_action"]==(actions["L"] if reg=="L" else u)
        if reg!="B":
            assert int(r["binary_set_changed"])==int(r["binary_score_changed"])==0
        values={k:int(r[k]) for k in nums}
        groups[tuple(r[k] for k in keys)].update(values)
        den[r["dataset"],arm,r["size"],r["new_action"]].update(values)
    assert sum(v["images"] for v in groups.values())==6*12221
    ex.add("membership",[dict(zip(keys,k,strict=True),**v) for k,v in sorted(groups.items())])
    actual=[]
    for r in ex.source("I70","flows_by_action.csv"):
        a,b=r["candidate"],r["reference"]
        if (a,b) not in contrasts:continue
        key=r["dataset"],a,r["size"],r["action"]
        v=den.pop(key)
        assert v["images"]==int(r["images"]) and v["binary_set_changed"]==int(r["set_change"])
        assert v["binary_score_changed"]==int(r["score_change"])
        if r["action"]!=actions["B"]:
            assert r["action"]==r["previous_action"]
            assert all(int(r[k])==0 for k in ("set_change","score_change","order_change","fixed_alarm_flip"))
            assert int(r["rescued"])+int(r["lost"])==int(r["threshold_only_flip"])
        actual.append(r)
    # impact.reports splits actions on A. Calibration is available by policy and product.
    assert sum(int(r["images"]) for r in actual)==6*2381
    assert all(size=="calibration" for (_,_,size,_) in den)
    assert sum(t["images"] for t in den.values())==6*9840
    cal=defaultdict(Counter)
    for (dataset,a,size,action),t in den.items():
        cal[dataset,a].update(t)
    ex.add("local",actual)
    flow=flow_checks(ex,"I70")
    scores=ex.source("S70","summary.json")
    assert len(scores["design"]["pairs"])==91 and len(scores["design"]["factorials"])==15
    check=defaultdict(Counter)
    for r in actual:
        check[r["dataset"],r["candidate"],r["reference"],r["size"]].update({
            k:int(r[k]) for k in ("images","set_change","score_change","rescued","lost","fixed_alarm_flip",
                                  "threshold_only_flip","threshold_canceled")})
    for r in flow:
        if (r["candidate"],r["reference"]) in contrasts:
            if r["size"]=="calibration":
                y=cal.pop((r["dataset"],r["candidate"]))
                assert y["images"]==int(r["images"]) and y["binary_set_changed"]==int(r["set_change"])
                assert y["binary_score_changed"]==int(r["score_change"])
                continue
            v=check.pop((r["dataset"],r["candidate"],r["reference"],r["size"]))
            assert all(int(r[k])==val for k,val in v.items())
    assert not check and not cal
    ex.sources["generator"]=dict(sha256=sha(E/"small_diffuse_tables.py"))
    ex.end()


if __name__=="__main__":publish()
