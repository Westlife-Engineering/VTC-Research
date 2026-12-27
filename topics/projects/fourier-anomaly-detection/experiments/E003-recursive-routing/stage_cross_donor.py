"""Same LOO depth across six cells of R48. Only three of those require new replay."""
from designs import paired,write,P,M
from stage_b01 import impact
from cross_donor import config,ARMS,SPECS


def main():
    cfg=config()
    cfg["code"]=list(dict.fromkeys(cfg["code"]+["stage_cross_donor.py"]))
    write("G48",cfg)
    first,near,cover=ARMS
    orig=[SPECS[a] for a in ARMS]
    assert orig==["r45_first8","r45_near8","r45_cover8"]
    pairs=[(a,b) for a in ARMS for b in ["b6_p_bin",P,M,"ag","A192","r42_full_joint",
                                         "r42_eight_joint","r42_eight_independent",*orig]]
    facts={}
    for new,previous in [(near,first),(cover,first),(cover,near)]:
        pairs.extend([(new,previous),(SPECS[new],SPECS[previous])])
        facts[SPECS[new][4:]+"_vs_"+SPECS[previous][4:]]=[SPECS[previous],previous,SPECS[new],new]
    pairs.extend([(a,"b6_p_bin") for a in orig])
    paired("S48",["R01","G06","G42","G45","G48"],cfg["decision"],pairs,facts,amount=2400000000)
    impact("S48",risk=True)


if __name__=="__main__":main()
