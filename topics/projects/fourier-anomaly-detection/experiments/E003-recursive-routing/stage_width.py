"""Q56 → G56 → S56/I56/D56p. Freeze named stages and a single projection basis."""
from __future__ import annotations
import sys
from control import R,sha
from configure import setup
from verify_run import state_for
from designs import write,paired,P,M
from stage_b01 import impact
import map_store as maps
import width_features as wf
import width_verify as wv
import width_gate as wg
from phase_inference import family

DOC="records/R56.md"
CODE=["stage_width.py","width_features.py","width_gate.py","width_verify.py","width_probe.py",
      "test_width_features.py","test_width_gate.py","WIDTH_GATE.md","phase_inference.py","test_phase_inference.py",
      "row_verify.py","row_memory.py","row_subset.py","spatial_mean.py","map_store.py","study.py",
      "worker.py","audit_gpu.py","patch_minima.py","patch_shortlist.py","patch_signals.py",
      "support_pairs.py","reference_gate.py","row_gate.py","gate_replay.py","simple_gate.py","binary_inputs.py",
      "binary_gate.py","paired.py","tables.py","switches.py","route_arms.py"]


def gpu(tag):
    tags=["Q56s","Q56v","Q56"]
    i=tags.index(tag)
    pool=list(maps.STAGES)[i]
    mirror=wv.MIRROR[pool]
    required=["R00a1","R01",mirror]+([tags[i-1]] if i else [])
    root,f,s=state_for(mirror)
    assert f["config"]["map_pool"]==pool and s["status"]=="verified" and sha(root/"review.json")==s["receipt"]
    assets=["logs/width-core-01.log","logs/phase-regression-01.log",
            str((root/"rows.json").relative_to(R)),str((root/"review.json").relative_to(R))]
    setup(tag,required,list(wf.ALL),decision=DOC,round_id="R56",stage="width_audit",
          samples=["support",*maps.STAGES[pool]],extra=CODE,assets=assets,focus="width",basis=wf.fingerprint(),
          map_pool=pool,prompt_source=state_for("R01")[0].name,maps=mirror,repeat_parent=tags[i-1] if i else None,
          audit=i<2,workers=8,amount=2_000_000_000 if i==2 else 500_000_000)


def replay():
    cfg=wg.config()
    cfg["code"]=list(dict.fromkeys([*cfg["code"],*CODE]))
    write("G56",cfg)
    refs=[wg.PARENT,P,M,"ag","A192",wg.TYPICAL,wg.WHOLE]
    pairs=[*wg.PAIRS,*[(a,b) for a in wg.ARMS for b in refs]]
    pred=["R01","G06","G22","G56"]
    label,source,other,arms,checks=family("D56p")
    assert label=="S56" and source==pred[-1] and other=="W"
    assert set(arms["C"]+arms[other])==set(wg.ARMS) and checks[0]==("W","C")
    assert all((x,y) in pairs for a,b in checks for x,y in zip(arms[a],arms[b],strict=True))
    paired("S56",pred,DOC,pairs,amount=2_500_000_000)
    impact("S56",risk=True)
    write("D56p",dict(name="D56p",kind="analysis",program="phase_inference.py",
          samples=["A","calibration"],parents=["S56",*pred],pred=pred,decision=DOC,
          code=["paired.py","tables.py","STATS.md","test_phase_inference.py","stage_width.py"],
          outputs=["summary.json","delta.csv","by_product.csv","by_phase.csv"],reserve_bytes=100_000_000))


if __name__=="__main__":
    for tag in sys.argv[1:]:
        if tag=="G56":replay()
        else:gpu(tag)
