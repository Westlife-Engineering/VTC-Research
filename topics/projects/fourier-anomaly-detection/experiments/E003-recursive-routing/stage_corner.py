"""Q62. Four equal-budget cycles and their cross-layer permutation."""
import sys

from control import R,sha
from configure import setup
from designs import write,paired,P,M
from stage_b01 import impact
from verify_run import state_for
from phase_inference import family
import map_store as maps
import corner_gate as cg
import corner_verify as cv


DOC="records/R62.md"
CODE=["stage_corner.py","corner_probe.py","corner_verify.py","test_corner_probe.py","CORNER_PROBE.md",
      "corner_gate.py","test_corner_gate.py","CORNER_GATE.md","phase_inference.py","test_phase_inference.py",
      "width_features.py","width_gate.py","width_verify.py","row_verify.py","row_memory.py","row_subset.py",
      "spatial_mean.py","map_store.py","study.py","worker.py","audit_gpu.py","patch_minima.py","patch_shortlist.py",
      "patch_signals.py","support_pairs.py","reference_gate.py","row_gate.py","gate_replay.py","simple_gate.py",
      "binary_inputs.py","binary_gate.py","paired.py","tables.py","switches.py","route_arms.py"]


def gpu(tag):
    tags=["Q62s","Q62v","Q62"]
    i=tags.index(tag)
    pool=list(maps.STAGES)[i]
    mirror=cv.MIRROR[pool]
    root,f,s=state_for(mirror)
    assert f["config"]["map_pool"]==pool and s["status"]=="verified" and sha(root/"review.json")==s["receipt"]
    required=["R00a1","R01",mirror]+([tags[i-1]] if i else [])
    assets=["logs/corner-core-01.log","logs/phase-corner-01.log",
            str((root/"rows.json").relative_to(R)),str((root/"review.json").relative_to(R))]
    setup(tag,required,list(cv.ALL),decision=DOC,round_id="R62",stage="corner_audit",
          samples=["support",*maps.STAGES[pool]],extra=CODE,assets=assets,focus="corner",
          map_pool=pool,prompt_source=state_for("R01")[0].name,maps=mirror,repeat_parent=tags[i-1] if i else None,
          audit=i<2,workers=8,amount=1_500_000_000 if i==2 else 500_000_000)


def replay():
    cfg=cg.config()
    cfg["code"]=list(dict.fromkeys([*cfg["code"],*CODE]))
    write("G62",cfg)
    refs=[cg.PARENT,P,M,"ag","A192",cg.TYPICAL,cg.WHOLE]
    pairs=[*cg.PAIRS,*[(a,b) for a in cg.ARMS for b in refs],(cg.C[0],cg.CYCLE)]
    pred=["R01","G06","G22","G62"]
    label,source,other,arms,checks=family("D62p")
    assert label=="S62" and source==pred[-1] and other=="D"
    assert set(arms["C"]+arms[other])==set(cg.ARMS) and checks[0]==("D","C")
    assert all((x,y) in pairs for a,b in checks for x,y in zip(arms[a],arms[b],strict=True))
    paired("S62",pred,DOC,pairs,amount=2_500_000_000)
    impact("S62",risk=True)
    write("D62p",dict(name="D62p",kind="analysis",program="phase_inference.py",
          samples=["A","calibration"],parents=["S62",*pred],pred=pred,decision=DOC,
          code=["paired.py","tables.py","STATS.md","test_phase_inference.py","stage_corner.py"],
          outputs=["summary.json","delta.csv","by_product.csv","by_phase.csv"],reserve_bytes=100_000_000))


if __name__=="__main__":
    for tag in sys.argv[1:]:
        if tag=="G62":replay()
        else:gpu(tag)
