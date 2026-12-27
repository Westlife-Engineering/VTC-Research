"""Freeze the physical row audit and two distinct preregistered gate replays."""
from __future__ import annotations
import sys
from control import R,get
from configure import setup
from verify_run import state_for
from study import path_for
from designs import write,paired,P,M
from stage_b01 import impact
import row_gate as rg
from row_verify import ALL,MIRROR,maps
from row_memory import POLICIES

D="records/R22.md"
BASE=["stage_rows.py","row_memory.py","row_subset.py","ROW_SUBSET.md","test_row_subset.py",
      "test_row_memory.py","frontend.py","minimal.py","minimal.cpp","row_gate.py","row_verify.py",
      "spatial_mean.py","test_spatial_mean.py","SPATIAL_MEAN.md","records/R24.md","row_probe.py",
      "map_store.py","support_pairs.py","test_row_gate.py","records/R22.md","study.py"]
PROBE=["audit_gpu.py","worker.py","patch_minima.py","patch_shortlist.py","patch_signals.py","route_arms.py"]
REPLAY=["gate_replay.py","binary_inputs.py","binary_gate.py","switches.py","simple_gate.py",
        "reference_gate.py","paired.py","tables.py","test_simple_gate.py"]
LOG="logs/Q22-synth-01.log"


def d22():
    # D22 computes on support rows only. No prediction file is an input.
    write("D22",dict(name="D22",kind="analysis",program="row_memory.py",pred=[],
          decision=D,parents=["R00a1","D01","D09"],samples=["support"],
          code=sorted(set(BASE+REPLAY+PROBE)),methods=list(POLICIES),
          outputs=["summary.json"],reserve_bytes=50_000_000))


def gpu(tag):
    tags=["Q22s","Q22v","Q22"]
    i=tags.index(tag)
    pool=list(maps.STAGES)[i]
    mirror=MIRROR[pool]
    required=["R00a1","R01",mirror]+([tags[i-1]] if i else [])
    directory=path_for("D22","out/summary.json").parent
    catalog=get(directory/"summary.json")
    material=[directory/"summary.json",directory.parent/"receipt.json"]
    for product in catalog["products"]:
        path=path_for("D22","out/"+product+".npy")
        assert path.parent.parent==directory
        material.append(path)
    setup(tag,required,list(ALL),decision=D,round_id="R22",stage="row_audit",samples=["support",*maps.STAGES[pool]],
          extra=sorted(set(BASE+PROBE+REPLAY)),assets=[str(x.relative_to(R)) for x in material]+[LOG],
          row_directory=str(directory.relative_to(R)),map_pool=pool,focus="row_subset",
          prompt_source=state_for("R01")[0].name,maps=mirror,repeat_parent=tags[i-1] if i else None,
          cpu_parents=["D01","D09","D22"],audit=i<2,workers=8,amount=2_000_000_000 if i==2 else 500_000_000)


def designs(name,source="Q22"):
    code=sorted(set(BASE+REPLAY+PROBE));d=f"records/R{name[1:]}.md";s="S"+name[1:]
    src=["R01","G06","G17"]
    write(name,dict(name=name,kind="replay",program="row_gate.py",pred=src[:2],decision=d,
          parents=src+["Q09","D09","D22",source],samples=["support","A","calibration"],
          maps=source,code=code,arms=rg.names(name),reserve_bytes=900_000_000,
          outputs=["summary.json","fits.json","predictions.jsonl","dispatch.csv","audit.json"]))
    first=rg.SPECS[name][0]
    pairs=[];facts={}
    for m in rg.SPECS[name]:
        arms=[]
        for b,parent in rg.BGS.items():
            a=rg.named(name,m,b);arms.append(a)
            pairs.extend((a,control) for control in (parent,"b6_p_bin",P,M,"ag"))
            if m!=first:pairs.append((a,rg.named(name,first,b)))
            if name=="G22":
                if m=="whole":
                    pairs.extend((a,control) for control in ("r09_r8_loo","r09_r8_out"))
                if m in ("typical","extreme"):
                    pairs.append((a,rg.named(name,"cycle",b)))
                if m=="extreme":pairs.append((a,rg.named(name,"typical",b)))
            else:
                pairs.extend((a,control) for control in ("r10_p_near","r10_p_roll",rg.named("G22","cycle",b)))
        pairs.append((arms[1],arms[0]))
        facts[f"{m}_no_mean"]=[rg.BGS["pkb"],arms[0],rg.BGS["no_mean"],arms[1]]
        if m!=first:
            facts[f"{m}_vs_{first}"]=[rg.named(name,first,"pkb"),arms[0],rg.named(name,first,"no_mean"),arms[1]]
    if name=="G24":
        for b in rg.BGS:
            normal,shift,avg,moved=[rg.named(name,m,b) for m in rg.SPECS[name]]
            facts[f"position_statistic_{b}"]=[normal,shift,avg,moved]
            pairs.extend([(moved,shift),(moved,avg),(avg,shift)])
    pred=src+(["G09"] if name=="G22" else ["G10","G22"])+[name]
    paired(s,pred,d,pairs,facts,amount=2_500_000_000)
    impact(s,risk=True)


if __name__=="__main__":
    for tag in sys.argv[1:]:
        if tag=="D22":d22()
        elif tag.startswith("Q22"):gpu(tag)
        else:designs(tag)
