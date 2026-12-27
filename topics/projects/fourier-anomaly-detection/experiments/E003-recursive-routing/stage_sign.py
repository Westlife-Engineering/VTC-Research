"""Readout sign diagnostic for R06 and R15, using already checked runs."""
from sign_control import SPEC,INPUTS,PARENTS,N
from designs import write


def stage():
    write("N16",dict(name="N16",kind="analysis",program="sign_control.py",
          decision="records/N16.md",parents=PARENTS,pred=INPUTS,samples=["A","calibration"],
          cases=[list(q) for q in SPEC],seed=42,draws=N,reserve_bytes=100000000,
          code=["stage_sign.py","test_sign_control.py","paired.py","match_gate.py"],
          outputs=["cells.csv","strata.csv","products.csv","effects.csv","changes.npz","summary.json"]))


if __name__=="__main__":
    stage()
