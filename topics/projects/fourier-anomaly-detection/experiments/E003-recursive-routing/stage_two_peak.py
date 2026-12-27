"""G64. The raw sum of two peaks in four representations and two action settings."""
from designs import write,paired,P,M
from stage_b01 import impact
import two_peak as tp
import layer_drop as ld


def main():
    cfg=tp.config()
    write("G64",cfg)
    pairs=[]
    facts={}
    for a,(drop,high) in tp.SPECS.items():
        full="r64_all_"+high
        for mode in ("pkb","nom"):
            old=ld.arm(drop,mode,high)
            pairs.append((a,old))
            if drop!="all":
                facts[f"{drop}_{mode}_{high}"]=[ld.arm("all",mode,high),old,full,a]
        if drop!="all":
            pairs.append((a,full))
        if high=="j":
            b=f"r64_{drop}_ub"
            pairs.append((a,b))
            if drop!="all":facts[f"{drop}_high"]=["r64_all_ub",b,full,a]
        pairs.extend((a,b) for b in (P,M,"ag","A192","b6_p_bin","c18_p_j"))
    pairs.append(("r64_all_ub","r60_uen"))
    paired("S64",["R01","G06","G15","G17","G18","G30","G60","G64"],
           cfg["decision"],pairs,facts,amount=3_000_000_000)
    impact("S64",risk=True)


if __name__=="__main__":main()
