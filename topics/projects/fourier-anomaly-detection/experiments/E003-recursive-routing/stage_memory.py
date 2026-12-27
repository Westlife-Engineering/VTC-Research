"""G15 predeclared crosses. No access to held-out roles."""
from dual_memory import ARMS,PARENTS,CODE
from designs import study,paired,P,M
from stage_b01 import impact


def build():
    d="records/R15.md"
    study("G15",PARENTS,d,"dual_memory.py",CODE,outputs=["predictions.jsonl","summary.json","audit.json"],
          kind="replay",amount=1300000000,arms=list(ARMS))
    pairs=[];cross={}
    names=set()
    for b in ("p","s"):
        base=f"b6_{b}_bin"
        dj,jd,da,db,lj=(f"m15_{b}_{x}" for x in ("d_j","j_d","d_a","d_ub","lf_j"))
        la,ua,ub=(f"l11_{b}_{x}" for x in ("lf_a","u_a","u_ub"))
        names.update((dj,jd,da,db,lj))
        for a in (dj,jd,da,db,lj):
            pairs.extend((a,t) for t in (base,P,M))
            if b=="s":
                pairs.extend([(a,a.replace("_s_","_p_")),(a,"b6_p_bin")])
        pairs.extend((dj,t) for t in (jd,da,db,lj,"j12_diverse","j12_joint"))
        pairs.extend(((da,db),(da,la),(da,ua),(db,ub),(lj,la),(lj,"j12_joint"),(la,base)))
        cross[f"{b}_upper_joint"]=[base,db,lj,dj]
        cross[f"{b}_upper_A192"]=[base,db,la,da]
    assert names==set(ARMS)
    paired("S15",PARENTS+["G15"],d,pairs,cross)
    impact("S15",risk=True)


if __name__=="__main__":
    build()
