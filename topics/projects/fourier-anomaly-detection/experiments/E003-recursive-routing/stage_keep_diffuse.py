"""R50. A fixed full-scale three-action comparison in each of three layer deletions."""
from designs import write,paired,P,M,FULL
from stage_b01 import impact
from keep_diffuse import config,arm,binary,DROPS,HIGH

def main():
    cfg=config()
    cfg["code"].append("stage_keep_diffuse.py")
    write("G50",cfg)
    facts={};pairs=[]
    for cut in DROPS:
        older="r_"+cut
        for h in HIGH:
            first,now=arm("all",h),arm(cut,h)
            base,abb=binary("all",h),binary(cut,h)
            facts[cut+"_local_"+h]=[base,first,abb,now]
            facts[cut+"_less_"+h]=[P,first,older,now]
            pairs.extend([(first,base),(abb,base),(first,P),(older,P)])
            pairs.extend((now,x) for x in (abb,first,older,P,M,FULL,"ag","A192"))
        u,j=arm(cut,"ub"),arm(cut,"j")
        facts[cut+"_local_action"]=[binary(cut,"ub"),u,binary(cut,"j"),j]
        pairs.extend([(j,u),(binary(cut,"j"),binary(cut,"ub"))])
    paired("S50",["R01","G02","G06","G15","G30","G34","G35","G50"],
           cfg["decision"],pairs,facts,amount=2500000000)
    impact("S50",risk=True)


if __name__=="__main__":main()
