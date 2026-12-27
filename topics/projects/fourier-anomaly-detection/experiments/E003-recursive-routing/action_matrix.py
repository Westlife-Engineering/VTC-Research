"""D95. Assemble an A-only response matrix, without exposing any query label to routing."""
from __future__ import annotations

from pathlib import Path
from collections import Counter
import math
import os

import numpy as np

import paired as p
from paired import check
import study as st

P, M, FULL, SMALL = "P61-160510", "merger-only", "Full", "resize616"
LF, UB, SIDE, LL, UR = "X_RO_2_FO","X_OO_8_FO","A5_side_3","X_RO_2_LR","X_OO_8_FR"
DUO, TRIO, JTRIO, CUT = "b6_p_bin", "r34_p_111", "r35_j_local", "r66_typical_uen_mad"
J = "j12_joint"
R01 = [FULL,P,M,"AP192","fg","ag","mean","A192","uniform",LF,LL,SIDE,UR,UB]
ORIGIN = {"R01":R01, "R12":[J], "G06":[DUO], "G34":[TRIO], "G35":[JTRIO], "G66":[CUT], "V00":[SMALL]}
SCORED = dict(zip(ORIGIN, ["S01","S12","S06","S34","S35","S66","SV00"],strict=True))
ARMS = [a for identities in ORIGIN.values() for a in identities]
INDEX = {a:i for i,a in enumerate(ARMS)}
DS = ("VisA","MVTec")
SINGLE = ["uniform","A192","mean","ag","fg",LF,UB,SIDE,LL,UR,J]
POLICY = [P,M,DUO,TRIO,JTRIO,CUT]
POOLS = {"duo":[LF,UB],"trio":[LF,UB,SIDE],"five":[LF,UB,SIDE,LL,UR],
         "jtrio":[LF,J,SIDE],"static":["uniform","A192","mean","AP192"],
         "single":SINGLE, "policy":POLICY, "broad":SINGLE+["AP192"]+POLICY,
         "size":[FULL,SMALL],"cross":[FULL,SMALL,P,M,"uniform","ag"]}
REAL = {"duo":[DUO], "trio":[TRIO], "five":[P,M], "jtrio":[JTRIO]}
EXPECTED = {DUO:[LF,UB],TRIO:[LF,UB,SIDE],P:POOLS["five"],M:POOLS["five"],
            JTRIO:[LF,J,SIDE],CUT:[LF,UB]}
COUNTS = {"VisA":(674,842,506),"MVTec":(236,629,60)}
CUES = ["PKB_p","PKB_m","ag_r"]
KEYS = ("visual_hash","ids_hash","mask_hash","position_hash_full")
assert len(ARMS)==len(INDEX)==20 and all(len(q)==len(set(q)) and set(q)<=set(ARMS) for q in POOLS.values())


def manifest():
    files = [st.manifest(k) for k in ("A","calibration")]
    ids = p.manifests(*files)
    rows = sorted(ids.values(),key=lambda x:x["id"])
    assert len(rows)==12221 and sum(x["role"]=="A" for x in rows)==2381
    return {f.stem:st.sha(f) for f in files},rows


def grouped(rows):
    keys = p.bucket(range(len(rows)),lambda i:(*p.product(rows[i]),rows[i]["role"]))
    products = sorted(set((d,b) for d,b,_ in keys))
    assert len(products)==27 and set(d for d,_ in products)==set(DS)
    for d,b in products:
        ai,ci = keys[d,b,"A"],keys[d,b,"calibration"]
        assert ai and ci
        yield d,b,np.asarray(ai,dtype=int),np.asarray(ci,dtype=int)


def count(alert, y, tiny):
    return int(alert[~y].sum()),int(alert[y].sum()),int(alert[tiny].sum())


def cut(cal):
    assert len(cal)>0 and np.isfinite(cal).all()
    return np.sort(cal,axis=0)[len(cal)-len(cal)//20-1]


def dispatch(name,row,gate):
    # Independent reconstruction from the stored signals, without reading query labels.
    signals=row.get("signals",{})
    if name in (P,M):
        risk=signals["PKB0131"]
        assert math.isfinite(risk)
        if risk < 1.255:
            assert math.isfinite(signals["MS0297"])
            b,action="L",LF if signals["MS0297"]>=0.75 else LL
        elif signals["CP31"]>=0.435696935861624:
            assert type(row["x"]) is int and 0<=row["x"]<=178
            b,action="U",UB if row["x"]>=4 else UR
        else:
            assert 0<=signals["CP31"]<=1
            b,action="B",SIDE
        assert row["steps"]==(370 if b=="U" else 192)
        if b!="L":
            assert 0<=signals["CP31"]<=1
    elif name in (TRIO,JTRIO):
        b=gate["branch"]
        action={"L":LF,"U":J if name==JTRIO else UB,"B":SIDE}[b]
        if name==JTRIO:
            assert signals=={k:v for k,v in gate["signals"].items() if k!="MS0297"}
    elif name in (DUO,CUT):
        if name==DUO:
            assert signals["PKB0131"]==gate["signals"]["PKB0131"]
            high=signals["PKB0131"]>=1.255
        else:
            assert math.isfinite(signals["pool"]) and math.isfinite(signals["cut"])
            high=signals["pool"]>=signals["cut"]
        b,action=("H",UB) if high else ("L",LF)
    else:
        raise ValueError(name)
    assert row["branch"]==b and row["action"]==action
    assert (row["x"] is not None)==(name in (P,M) and b=="U")


def assemble(state):
    samples,rows=manifest()
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and samples==state["samples"]
    assert state["config"]["pred"] == list(ORIGIN)
    ids = {r["id"]:i for i,r in enumerate(rows)}
    shape=(len(ids),len(ARMS))
    scores=np.full(shape,np.nan)
    actions=np.full(shape,-1,dtype=np.int16)
    sets=np.full(shape,-1,dtype=np.int16)
    hit=np.full(shape,-1,dtype=np.int16)
    cues=np.full((len(ids),len(CUES)),np.nan)
    # Full operates on all 576. 'SMALL' has no comparable 672-grid coverage.
    sig,owners={},[{} for _ in rows]
    count_by_source, ignored=Counter(),Counter()
    gates={}
    prefix={}
    prefix_claims={}
    for tag,arms in ORIGIN.items():
        st.check_stop()
        root,f,status,paths=st.info(tag)
        assert root.name in state["parents"] and status["receipt"]==state["receipts"][tag]
        assert all(f["samples"][k]==v for k,v in samples.items())
        files=[q for q in paths if Path(q).name=="predictions.jsonl"]
        assert files and len(files)==len(set(files))
        for j,r in enumerate(p.records(files)):
            if j%10000==0:
                st.check_stop()
            sid,a=r["id"],r["arm"]
            check(sid in ids,"unregistered prediction")
            if a not in arms:
                ignored[tag]+=1
                continue
            index,col=ids[sid],INDEX[a]
            obs=rows[index]
            assert r["role"]==obs["role"] and r["sha256"]==obs["sha256"]
            assert all(r[k]==obs[k] for k in ("label","tiny","product","dataset","group_id") if k in r)
            raw=(r["score"],r["yes"],r["no"])
            assert r["yes"]-r["no"]==r["score"] and all(math.isfinite(s) for s in raw)
            assert np.isnan(scores[index,col]) and r["branch"]
            scores[index,col]=raw[0]
            edge=22 if a==SMALL else 24
            assert r["grid"]==[edge,edge] and r["n"]==edge**2 and r["text_rows"]==37
            sign=tuple(bytes.fromhex(r[k]) for k in KEYS)
            assert all(len(x)==32 for x in sign) and len(bytes.fromhex(r["position_hash"]))==32
            if a!=SMALL:
                assert sig.setdefault(sid,sign)==sign
            selected=r["selected"]
            if a in (FULL,SMALL):
                assert not selected and r["order"]==[] and r["k"]==edge**2
                assert r["position_hash"]==r["position_hash_full"]
            else:
                assert r["k"]==len(selected)==len(r["order"])==192
                assert selected==sorted(set(r["order"])) and 0<=selected[0]<=selected[-1]<576
            if a!=SMALL and obs["label"]:
                expected=obs["target"][0]
                h=len(set(selected)&set(expected)) if selected else len(expected)
                assert len(expected)==r["defect"]>0 and r["hit"]==h
                hit[index,col]=h
            else:
                assert r["hit"] is None and r["defect"] is None
            if a in EXPECTED:
                assert r["action"] in EXPECTED[a]
                if a==P:
                    gates[sid]=dict(branch=r["branch"],signals=r["signals"])
                dispatch(a,r,gates.get(sid))
                if a in (P,M) and r["branch"]=="U":
                    assert prefix_claims.setdefault(sid,r["x"])==r["x"]
                actions[index,col]=INDEX[r["action"]]
            if a in (UR,UB):
                q=prefix.setdefault(sid,{})
                q[a]=set(r["order"][:178])
                if len(q)==2:
                    prefix[sid]=len(q[UR]-q[UB])
            if a==P or a==M:
                cues[index,int(a==M)]=r["signals"]["PKB0131"]
            if a=="ag":
                cues[index,2]=r["r"]
            key=np.asarray(selected,dtype="<u2").tobytes() if selected else a.encode()
            digest=(raw,r["position_hash"])
            read,number=owners[index].setdefault(key,(digest,len(owners[index])))
            assert read==digest
            sets[index,col]=number
            count_by_source[tag]+=1
        assert count_by_source[tag]==len(ids)*len(arms)
    assert len(sig)==len(ids)==len(gates)==len(prefix) and np.isfinite(scores).all() and np.isfinite(cues).all()
    assert all(type(q) is int for q in prefix.values())
    assert all(prefix[sid]==value for sid,value in prefix_claims.items())
    assert ((cues[:,2]>=0)&(cues[:,2]<=1)).all()
    # Validate actual routing by selected row identities, not only equality of scores.
    # Recover a compact selected-set index in origin order for this last check.
    for a in EXPECTED:
        k=INDEX[a]
        cols=actions[:,k]
        assert (cols>=0).all()
        assert np.array_equal(scores[:,k],scores[np.arange(len(ids)),cols])
        assert np.array_equal(hit[:,k],hit[np.arange(len(ids)),cols])
        assert np.array_equal(sets[:,k],sets[np.arange(len(ids)),cols])
    assert np.array_equal(cues[:,0]<1.255,actions[:,INDEX[DUO]]==INDEX[LF])
    targets=np.asarray([len(r["target"][0]) if r["label"] else -1 for r in rows],dtype=np.int16)
    data=dict(ids=np.array([r["id"] for r in rows]),sets=sets,scores=scores,actions=actions,hit=hit,
              target=targets,cues=cues,arms=np.array(ARMS),cue_names=np.array(CUES))
    return rows,data,dict(predictions=int(scores.size),counts=dict(count_by_source),skipped=dict(ignored),
                          unique_input_count=sum(map(len,owners)),cues=CUES,
                          decisions_checked=len(EXPECTED)*len(ids),dual_input_checks=len(prefix_claims))


def verify_scores(rows,data,state):
    totals=Counter()
    scores=data["scores"]
    for d,b,ai,ci in grouped(rows):
        y=np.array([rows[i]["label"] for i in ai],bool)
        tiny=np.array([rows[i]["tiny"] for i in ai],bool)
        alarm=scores[ai]>cut(scores[ci])
        for a,j in INDEX.items():
            for m,x in zip(("fpr","recall","tiny_recall"),count(alarm[:,j],y,tiny),strict=True):
                totals[d,a,m]+=x
    n=0
    for tag,arms in ORIGIN.items():
        s=SCORED[tag]
        root,f,status,_=st.info(s)
        assert root.name in state["parents"] and status["receipt"]==state["receipts"][s]
        assert f["samples"]==state["samples"] and f["receipts"][tag]==state["receipts"][tag]
        source=st.get(st.path_for(s,"out/summary.json"))
        assert source["split"]=="A" and source["resamples"]==2000 and source["seed"]==42
        q={(r["dataset"],r["arm"]):r for r in source["quality"]}
        for d in DS:
            for a in arms:
                for i,m in enumerate(("fpr","recall","tiny_recall")):
                    assert q[d,a]["numerator"][m]==totals[d,a,m]
                    assert q[d,a]["denominator"][m]==COUNTS[d][i]
                    n+=1
    assert n==6*len(ARMS)
    return n


def reload(tag="D95"):
    """Consumers get only checked A and calibration, never the held-out partition."""
    samples,rows=manifest()
    source=st.path_for(tag,"out/matrix.npz")
    with np.load(source,allow_pickle=False) as files:
        data={k:files[k] for k in files.files}
    assert list(data["ids"])==[r["id"] for r in rows]
    assert list(data["arms"])==ARMS and list(data["cue_names"])==CUES
    assert np.isfinite(data["scores"]).all()
    return rows,data
