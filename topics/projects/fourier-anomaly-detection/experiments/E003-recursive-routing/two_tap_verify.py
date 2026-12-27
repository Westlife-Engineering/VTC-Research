"""R52: check actual two-tap tensors and CP31 against the accepted full evidence."""
import numpy as np
from control import R,get,sha,digest
from arm_checks import VISUAL,EVIDENCE,same,eq_or_fail
from runio import rows,product
from study import path_for
from map_store import Evidence,expand
from online_equivalence import audit_physical
import gate_replay as g
from two_tap_router import ARMS,TRIPLE,BINARY,J,UB,B,LF

PARENT="c18_p_j"
SOURCE={"G30":BINARY,"G50":TRIPLE,"R19":[PARENT]}
STEPS=(*VISUAL,*EVIDENCE,"n","text_rows","action","branch","steps","x","maps_sha")


def cost(n,a,region):
    assert n in (12,32) and a in ARMS and region in (("L","U","B") if a in TRIPLE else ("L","H"))
    m=n*2*2304*1280*2
    k=n*576*3584*2
    extra=4608*int(a in TRIPLE)
    window=extra*int(region=="B")
    return dict(references=n,merger_bytes=k,middle_bytes=m,statistic_bytes=64,window_resident_bytes=extra,
                window_bytes=window,resident_bytes=m+k+64+extra,bank_bytes=m+k+window)


def metadata(products):
    book=get(path_for("G30","out/fits.json"))
    assert len(book)==27
    result={}
    for key in sorted(products):
        record=get(R/"bank"/key/"verified.json")
        n=len(record["refs"])
        x=book[key]["no16"]
        assert x["keep"]==[0,1,3] and x["support"]==n
        fields=record["fields"]
        price=cost(n,TRIPLE[0],"B")
        assert price["merger_bytes"]==fields["merger"]["bytes"] and price["window_bytes"]==fields["window3"]["bytes"]
        assert price["middle_bytes"]==sum(fields[f"layer{i}"]["bytes"] for i in (8,24))
        raw=R/"bank"/key/"normal.npy"
        assert sha(raw)==get(R/"bank/certified.json")["products"][key]
        full=np.load(raw,allow_pickle=False)
        assert g.sha_array(full[:,[0,1,3]])==x["loo_sha"]
        fit=g.stats(full,(0,1,3))
        payload={k:[v.tolist() for v in fit[k]] for k in ("layers","PKB0131")}
        assert payload["layers"]==x["layers"] and payload["PKB0131"]==x["gates"]["pkb"]["mad"]
        result[key]=dict(n=n,fit_sha=digest(payload),support=record["files"]["bank.safetensors"]["sha"])
    return result


def check(group,basis,desc,branch,signals,maps_sha):
    totals={}
    assert branch in ("L","U","B")
    for i,a in enumerate(ARMS):
        row=group[a];ref=basis[a]
        same(row,ref,STEPS)
        same(row,basis[PARENT],("merger_sha","gram_sha"))
        assert row["active_taps"]==[8,24] and row["fit_sha"]==desc["fit_sha"] and row["maps_sha"]==maps_sha
        assert ref["signals"]==dict(PKB0131=signals["PKB0131"])
        desired=dict(ref["signals"])
        if a in TRIPLE:
            assert row["branch"]==branch and ref["cp_pass"]==(None if branch=="L" else branch=="U")
            if branch!="L":desired["CP31"]=signals["CP31"]
        else:
            assert row["branch"]==("H" if branch!="L" else "L")
        assert row["signals"]==desired
        local=(branch=="B" and a in TRIPLE)
        action=LF if branch=="L" else B if local else J if i%2 else UB
        assert row["action"]==action and row["tracks"]=={action:192} and row["steps"]==192
        assert not row["dual"] and row["x"] is None and row["k"]==192
        assert row["local_used"]==local and row["residual_used"]==(branch=="L")
        assert row["anomaly_sha"]==(group[TRIPLE[0]]["anomaly_sha"] if local else row["merger_sha"])
        assert len(row["anomaly_sha"])==64
        for k,v in cost(desc["n"],a,row["branch"]).items():assert row[k]==v
        for other in (*group.values(),basis[PARENT]):
            eq_or_fail(row,other)
            if row["action"]==other["action"]:same(row,other,EVIDENCE)
        totals[a]=dict(window=row["window_bytes"],residual=int(row["residual_used"]),local=int(local),
                       concentration=int("CP31" in desired),removed_bytes=row["middle_bytes"]//2,
                       middle_pairs=2*2304*2304*desc["n"])
    return totals


def audit(root,f):
    assert set(f["cpu"])=={"G50","G30"}
    data={r["id"]:r for r in rows(f["config"]["samples"])}
    fits={}
    with Evidence("Q09") as source:
        assert source.root.name in f["parent_run_ids"]
        def independent(group,basis,desc):
            sample=data[group[ARMS[0]]["id"]]
            full=expand(source.read(sample,full=True)["maxima"])
            assert g.sha_array(full)==basis[PARENT]["maps_sha"]
            key=product(sample)
            if key not in fits:
                fits[key]=g.stats(np.load(R/"bank"/key/"normal.npy",allow_pickle=False),(0,1,3))
            branch,_,signals=g.classify(full,fits[key],(0,1,3),False)
            return check(group,basis,desc,branch,signals,g.sha_array(full[[0,1,3]]))
        return audit_physical(root,f,"two_tap_router",ARMS,SOURCE,metadata,independent)
