from simple_gate import PARENTS,ARMS,BGS,VARIANTS
from stage_b01 import impact
from designs import write,paired,M,P


def build():
    d="records/R17.md"
    write("G17",dict(name="G17",kind="replay",program="simple_gate.py",parents=PARENTS,pred=["R01","G06"],
          samples=["support","A","calibration"],arms=ARMS,decision=d,reserve_bytes=1200000000,
          code=["test_simple_gate.py","stage_simple.py","reference_gate.py","binary_gate.py","binary_inputs.py",
                "gate_replay.py","switches.py","support_pairs.py","map_store.py","paired.py"],
          outputs=["predictions.jsonl","summary.json","audit.json","fits.json"]))
    pairs=[];facts={}
    for b in BGS:
        base=f"b6_{b}_bin"
        new=[f"e17_{b}_{x}" for x in VARIANTS]
        no_max,no_mean,second,pk,tail=new
        for a in new:
            pairs.extend((a,t) for t in (base,"b6_p_bin",P,M))
            if b=="s":pairs.append((a,a.replace("_s_","_p_")))
        pairs.extend([(second,no_max),(second,no_mean),(tail,second),(tail,pk)])
        facts[f"{b}_no_max_no_mean"]=[base,no_max,no_mean,second]
        facts[f"{b}_pool_tail"]=[base,second,pk,tail]
    paired("S17",["R01","G06","G17"],d,pairs,facts)
    impact("S17",risk=True)


if __name__=="__main__":
    build()
