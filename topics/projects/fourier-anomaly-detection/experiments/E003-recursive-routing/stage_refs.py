"""Create the preregistered R09/R10 designs, given a specific verified map parent."""
import sys
from designs import write,paired,P,M
from stage_b01 import impact
from reference_gate import SUBSETS,LAYER_SPECS,ARMS,TYPES,CAPS


def reduced():
    pairs=[];factorials={}
    for arm,(method,cap,variant) in SUBSETS.items():
        pairs.extend((arm,x) for x in ("b6_p_bin","b6_m_bin",P,M))
        if variant=="out":
            pairs.append((arm,arm.replace("_out","_loo")))
        if method=="cover":
            pairs.append((arm,arm.replace("_c","_r")))
        if cap<16:
            pairs.append((arm,arm.replace(str(cap),str(2*cap))))
    for n in CAPS:
        factorials[f"selection_statistics_{n}"]=[f"r09_{method}{n}_{kind}"
                                    for kind in ("loo","out") for method in ("r","c")]
    return pairs,factorials


def controls():
    pairs=[];factorials={}
    for arm,(bg,idx) in LAYER_SPECS.items():
        direct=f"b6_{bg}_bin"
        pairs.extend((arm,x) for x in (direct,"b6_p_bin","b6_m_bin",P,M))
        if arm.startswith("r10_s_"):
            pairs.extend([(arm,"r10_gradient"),(arm,"r10_adjacent"),(arm,arm.replace("_s_","_p_"))])
        if arm=="r10_p_near":
            pairs.extend([(arm,"r10_gradient"),(arm,"r10_adjacent")])
    for low,high in [("roll","near"),("within","self"),("self","near"),("within","near")]:
        def named(b,x):
            return "r10_"+b+"_"+x
        for b in ("p","s"):
            pairs.append((named(b,high),named(b,low)))
        factorials[f"{low}_to_{high}_one_to_three"]=[named(b,x) for b in ("s","p") for x in (low,high)]
    return pairs,factorials


def setup(name,source):
    assert name in ARMS
    d=f"records/R{name[1:]}.md"
    code=["stage_refs.py","binary_gate.py","gate_replay.py","binary_inputs.py","switches.py","support_pairs.py",
          "map_store.py","paired.py","test_reference_gate.py","BINARY.md","records/Q09.md","records/U09.md",
          "records/R09R10-review.md"]
    tags=["R01","G06"]
    write(name,dict(name=name,kind="replay",program="reference_gate.py",
          parents=tags+["D01","D09",source],pred=tags,maps=source,decision=d,arms=list(ARMS[name]),
          samples=["support","A","calibration"],code=code,reserve_bytes=1_300_000_000,
          outputs=["summary.json","predictions.jsonl","fits.json","audit.json","analysis.csv"]))
    pairs,facts=reduced() if name=="G09" else controls()
    score="S"+name[1:]
    paired(score,tags+[name],d,pairs,facts)
    impact(score)


if __name__=="__main__":
    for name in ARMS:
        setup(name,sys.argv[1])
