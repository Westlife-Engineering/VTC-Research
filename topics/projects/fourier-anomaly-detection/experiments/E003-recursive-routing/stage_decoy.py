from designs import write,paired,P,M
from stage_b01 import impact
from decoy_gate import F,PARENTS,KINDS


def build():
    d="records/R10x.md";tags=["R01","G06"]
    write("G10x",dict(name="G10x",kind="replay",program="decoy_gate.py",parents=PARENTS,
          pred=tags,arms=list(F),samples=["support","A","calibration"],decision=d,reserve_bytes=900000000,
          outputs=["predictions.jsonl","summary.json","fits.json","audit.json"],
          code=["stage_decoy.py","binary_gate.py","binary_inputs.py","switches.py","map_store.py",
                "support_pairs.py","gate_replay.py","paired.py","reference_gate.py","records/Q09.md",
                "test_reference_gate.py","test_patch_shortlist.py"]))
    pairs=[];facts={}
    for b in ("p","s"):
        start=f"r10_{b}_"
        n,g,i,h=[start+k for k in ("near",*KINDS)]
        facts[f"{b}_grid_image"]=[n,g,i,h]
        pairs.extend([(g,n),(i,n),(h,g),(h,i),(h,n),(h,start+"roll")])
        for a in (g,i,h):
            pairs.extend((a,r) for r in (f"b6_{b}_bin","b6_p_bin","b6_m_bin",M,P))
    paired("S10x",tags+["G10","G10x"],d,pairs,facts)
    impact("S10x",risk=True)


if __name__=="__main__":
    build()
