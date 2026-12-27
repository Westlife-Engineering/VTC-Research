"""R70. Hold the unmodified PKB threshold rule across physical reference compositions."""
from itertools import combinations
from designs import write,paired,P,M,FULL
from stage_b01 import impact
from small_diffuse import config,arm,BANKS,ARMS


def main():
    cfg=config()
    cfg["code"]=sorted(set([*cfg["code"],"stage_small_diffuse.py"]))
    write("G70",cfg)
    facts={}
    pairs=[]
    for b in BANKS:
        u=arm(b,"ub",False)
        v=arm(b,"ub",True)
        j=arm(b,"j",False)
        w=arm(b,"j",True)
        facts[b+"_j_local"]=[u,j,v,w]
        pairs.extend([(w,v),(j,u),(w,j),(v,u)])
        for a in [u,v,j,w]:
            pairs.extend((a,z) for z in (P,M,"ag","A192",FULL,"b6_p_bin") if a!=z)
    for f,b in combinations(BANKS,2):
        for h in ("ub","j"):
            x,y=arm(f,h,False),arm(f,h,True)
            z,t=arm(b,h,False),arm(b,h,True)
            facts[f+"_"+b+"_"+h+"_local"]=[x,y,z,t]
            pairs.extend([(z,x),(t,y)])
        for local in (False,True):
            facts[f+"_"+b+("_three" if local else "_binary")+"_j"]=[
                arm(l,h,local) for l in (f,b) for h in ("ub","j")]
    assert set(ARMS)<={x for p in pairs for x in p}
    paired("S70",["R01","G06","G15","G22","G34","G35","G70"],cfg["decision"],pairs,facts,
           amount=2_600_000_000)
    impact("S70",risk=True)


if __name__=="__main__":main()
