"""Match each of the three live single-trajectory forks, including physical amounts."""
from arm_checks import P,VISUAL,EVIDENCE,same,eq_or_fail
from control import get,R
from fork_router import ARMS
from online_equivalence import audit_physical

PARENT="c18_p_j"
SOURCE={"G34":ARMS[:1],"G35":ARMS[1:],"R19":[PARENT],"R01":[P]}
LOCAL="A5_side_3"
ACTIONS={"L":["X_RO_2_FO"]*3,"U":["X_OO_8_FO","j12_joint","j12_joint"],
         "B":[LOCAL,LOCAL,"plain_4"]}


def price(n,arm,branch):
    assert n in (12,32) and arm in ARMS and branch in ACTIONS
    middle=n*3*2304*1280*2
    merger=n*576*3584*2
    always=0 if arm==ARMS[2] else 576*8
    actual=always if branch=="B" else 0
    return dict(references=n,middle_bytes=middle,merger_bytes=merger,window_resident_bytes=always,
                window_bytes=actual,statistic_bytes=80,bank_bytes=middle+merger+actual,
                resident_bytes=middle+merger+80+always)


def metadata(products):
    result={}
    for key in sorted(products):
        record=get(R/"bank"/key/"verified.json")
        n=len(record["refs"])
        sizes=price(n,ARMS[0],"B")
        fields=record["fields"]
        assert sizes["middle_bytes"]==sum(fields["layer"+t]["bytes"] for t in ("8","16","24"))
        assert sizes["merger_bytes"]==fields["merger"]["bytes"]
        assert sizes["window_bytes"]==fields["window3"]["bytes"]
        result[key]=dict(n=n,source=record["files"]["bank.safetensors"]["sha"])
    return result


def check(group,basis,desc):
    parent=basis[P]
    branch=parent["branch"]
    assert branch in ACTIONS and set(parent["signals"])==(
        {"MS0297","PKB0131"} if branch=="L" else {"CP31","PKB0131"})
    signals={k:v for k,v in parent["signals"].items() if k!="MS0297"}
    totals={}
    for i,a in enumerate(ARMS):
        row=group[a]
        truth=basis[a]
        same(row,truth,(*VISUAL,*EVIDENCE,"n","text_rows","action","branch","steps","x"))
        same(row,parent,("branch","maps_sha"))
        same(row,basis[PARENT],("maps_sha","merger_sha","gram_sha"))
        if i:
            same(row,truth,("signals","maps_sha"))
        assert row["signals"]==signals and row["gate_arm"]=="b6_p_l"
        op=ACTIONS[branch][i]
        local=op==LOCAL
        assert row["action"]==op and row["selector_action"]==(LOCAL if op=="plain_4" else op)
        assert row["x"] is None and row["k"]==row["steps"]==192 and row["tracks"]=={op:192}
        assert row["residual_used"]==(branch=="L") and row["local_used"]==local and not row["dual"]
        if local:
            assert row["anomaly_sha"]==group[ARMS[0]]["anomaly_sha"] and len(row["anomaly_sha"])==64
            same(row,parent,EVIDENCE)
        else:
            assert row["anomaly_sha"]==row["merger_sha"]
        for k,v in price(desc["n"],a,branch).items():
            assert row[k]==v
        for other in [*group.values(),parent,basis[PARENT]]:
            eq_or_fail(row,other)
            if row["action"]==other["action"]:
                same(row,other,EVIDENCE)
        totals[a]=dict(window=row["window_bytes"],residual=int(branch=="L"),local=int(local))
    return totals


def audit(root,f):
    assert set(f["cpu"])=={"G34","G35"}
    return audit_physical(root,f,"fork_router",ARMS,SOURCE,metadata,check)
