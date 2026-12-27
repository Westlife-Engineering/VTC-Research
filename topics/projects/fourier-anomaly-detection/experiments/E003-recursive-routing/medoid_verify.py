"""R39. Independent pricing and matching against D22, G22, G38 and physical R19."""
from arm_checks import same, VISUAL, EVIDENCE, eq_or_fail
from control import R,get,sha,digest
from study import path_for
from medoid_router import ARMS,GATES
from online_equivalence import audit_physical

EXPECTED=["r22_typical_pkb","r22_typical_no_mean","r38_typical_j"]
SOURCE={"G22":EXPECTED[:2],"G38":EXPECTED[2:],"R19":["c18_p_j"]}
KEY=(*VISUAL,*EVIDENCE,"n","text_rows","action","branch","steps","x","signals","maps_sha")


def price(n):
    assert n in (12,32)
    rows=n*576
    middle=3*rows*1280*2
    merger=rows*3584*2
    return dict(references=n,middle_rows=rows,pair_count=3*2304*rows,merger_bytes=merger,
                middle_bytes=middle,statistic_bytes=80,bank_bytes=middle+merger,
                resident_bytes=middle+merger+80)


def metadata(products):
    desc=get(path_for("D22","out/summary.json"))["products"]
    stats=get(path_for("G22","out/fits.json"))
    assert set(stats)==set(desc) and len(stats)==27
    out={}
    for p in sorted(products):
        bank=get(R/"bank"/p/"verified.json")
        n=len(bank["refs"])
        src=desc[p]
        fit=stats[p]["models"]["typical"]
        assert n==src["n"]==stats[p]["n"]==fit["examples"]
        assert stats[p]["ids"]==src["ids"]==digest([r["id"] for r in bank["refs"]])
        assert src["bank"]==bank["files"]["bank.safetensors"]["sha"]
        assert src["normal"]==sha(R/"bank"/p/"normal.npy")
        assert sha(path_for("D22","out/"+p+".npy"))==src["sha256"]
        layers=[src["fields"][l]["methods"]["typical"] for l in ("layer8","layer16","layer24")]
        key=digest(dict(source=src["bank"],normal=src["normal"],ids=src["ids"],
                        local=src["local_sha"],typical=layers))
        meta=price(n)
        assert sum(x["bytes"] for x in layers)==meta["middle_bytes"] and all(
                    x["count"]==meta["middle_rows"] for x in layers)
        assert meta["merger_bytes"]==bank["fields"]["merger"]["bytes"]
        result={}
        for rule,gate in zip(("pkb","no_mean"),EXPECTED[:2],strict=True):
            mad=fit["fits"][rule]
            assert mad["n"]==n and mad["spread"]>0
            result[gate]=digest(dict(normal=fit["normal_sha"],layers=fit["layers"],
                                     gate=gate,mad=[mad["location"],mad["spread"]]))
        out[p]=dict(price=meta,bank_signature=key,fits=result)
    return out


def check(group,basis,desc):
    totals={}
    for i,a in enumerate(ARMS):
        gate=EXPECTED[min(i,1)]
        row=group[a]
        truth=basis[EXPECTED[i]]
        parent=basis["c18_p_j"]
        same(row,truth,KEY)
        same(row,basis[gate],("branch","signals","maps_sha"))
        same(row,parent,("merger_sha","gram_sha"))
        same(row,group[ARMS[0]],("maps_sha","merger_sha","gram_sha"))
        assert row["gate_arm"]==gate==GATES[i]
        assert row["fit_sha"]==desc["fits"][gate] and row["bank_signature"]==desc["bank_signature"]
        for k,v in desc["price"].items():
            assert row[k]==v
        low=row["branch"]=="L"
        assert row["branch"] in ("L","H")
        assert row["action"]==("X_RO_2_FO" if low else "j12_joint" if i==2 else "X_OO_8_FO")
        assert row["k"]==row["steps"]==192 and row["x"] is None and row["tracks"]=={row["action"]:192}
        assert row["residual_used"]==low and not row["local_used"] and not row["dual"]
        for other in [*group.values(),parent]:
            eq_or_fail(row,other)
            if other["action"]==row["action"]:
                same(row,other,EVIDENCE)
        totals[a]=dict(row_pairs=row["pair_count"],full_middle=4*row["middle_bytes"],
                       full_transferred=row["merger_bytes"]+4*row["middle_bytes"])
    return totals


def audit(root,f):
    assert set(f["cpu"])=={"D22","G22","G38"}
    return audit_physical(root,f,"medoid_router",ARMS,SOURCE,metadata,check)
