"""D100. Can ordered donor votes replace the rest of the vision tower for detection?"""
from pathlib import Path
import sys
import numpy as np

import action_matrix as am
import detector_score as ds
import donor_vote as dv
import paired as p
import study as st
from tables import output

TIE={a+"_tie":(a,"d16") for a in ("vote16","split16","shift16")}
BASELINE=("d8","d16","d8d16","PKB_p","PKB_m")
PAIRS=[("vote16",z) for z in (*dv.FIELDS[1:],*BASELINE,am.P,am.M,am.FULL)] + [
    ("vote16_tie",z) for z in ("vote16","d16","split16_tie","shift16_tie","mean16","nearest16")
] + [("vote8","d8"),("vote16_n8","d16"),("nearest16","d16"),("mean16","d16")]
QUOTA=("vote16",("d16","mean16","nearest16","shift16"))
OUTS=("quality","pairs","quota","changes","omitted","products","ties")


def config(name="D100"):
    return dict(name=name,kind="score-only",program="vote_review.py",decision="records/R100.md",
                parents=["D95","D96","D100r"],samples=["support","A","calibration"],pred=[],
                outputs=[n+".csv" for n in OUTS]+["summary.json","alarm.npz"],
                code=["detector_score.py","donor_vote.py","test_detector_score.py","test_donor_vote.py",
                      "action_matrix.py","paired.py","handoff_band.py","tables.py","DONOR_VOTE.md"],
                seed=p.SEED,resamples=p.REPS,reserve_bytes=150_000_000,
                pairs=list(map(list,PAIRS)),quota=[QUOTA[0],list(QUOTA[1])],
                tied={a:list(pair) for a,pair in TIE.items()})


def load(state,rows,data):
    meta=st.info("D100r")[1]
    for k in ("D95","D96"):
        assert meta["receipts"][k]==state["receipts"][k]
    for k in ("action_matrix.py","donor_vote.py","paired.py"):
        assert meta["code"][k]==state["code"][k]
    previous=st.get(st.path_for("D100r","out/audit.json"))
    assert previous["ids"]==st.digest([r["id"] for r in rows])
    with np.load(st.path_for("D100r","out/signals.npz"),allow_pickle=False) as z:
        assert list(z["columns"])==list(dv.FIELDS) and np.array_equal(data["ids"],z["ids"])
        matrix=z["x"]
    assert matrix.shape==(len(rows),len(dv.FIELDS)) and matrix.dtype==np.float64
    fields={a:matrix[:,i].copy() for i,a in enumerate(dv.FIELDS)}
    for a,x in fields.items():
        assert previous["scores"][a]==dv._sha(x)
    fields.update(ds.early(data,BASELINE))
    return fields


def main(path):
    state=st.get(path)
    assert state["config"]==config(state["name"])
    assert state["samples"]=={k:st.sha(st.manifest(k)) for k in config()["samples"]}
    rows,data=am.reload()
    fields=load(state,rows,data)
    out,seen=ds.evaluate(rows,fields,TIE,PAIRS,QUOTA)
    assert set(out)==set(OUTS)
    matched=ds.verify_previous(out,seen,data["ids"])
    assert matched==56  # 5 early detectors plus Full and P61, two datasets, four metrics
    folder=path.parent/"out"
    folder.mkdir()
    np.savez(folder/"alarm.npz",ids=data["ids"],methods=np.asarray(list(seen)),
             alarms=np.column_stack(list(seen.values())))
    for k in OUTS:
        output(folder,k,out[k])
    p.write(folder/"summary.json",dict(verified_d96=matched,arms=list(seen),source=state["receipts"],
            rows={k:len(v) for k,v in out.items()},assay="binary A only",resamples=p.REPS,seed=p.SEED))
    print(len(seen),"decision rules",matched,"verified D96 cells")


if __name__=="__main__":
    main(Path(sys.argv[1]))
