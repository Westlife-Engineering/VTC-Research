"""R38 matched reference, fit and second action tests."""
import exchange_fit as ex
from designs import paired,write,P,M
from stage_b01 import impact


def design():
    pairs=[]
    facts={}
    cell=ex.arm
    for other in ("full","whole"):
        t="typical"
        f=[cell(q,m) for q,m in ((other,other),(t,other),(other,t),(t,t))]
        facts[other+"_retrieval_fit"]=f
        pairs.extend((f[i],f[j]) for i,j in ((1,0),(2,0),(3,1),(3,2),(3,0)))
        for a in f[1:3]:
            pairs.extend((a,k) for k in (P,M,ex.MOTHERS["ub"]))
    for m in ex.MODES:
        j=cell(m,m,"j")
        u=cell(m,m,"ub")
        pairs.extend((j,k) for k in (u,ex.MOTHERS["j"],ex.MOTHERS["ub"],P,M,"ag","A192"))
        facts[m+"_j"]=[ex.MOTHERS["ub"],u,ex.MOTHERS["j"],j]
        if m!="typical":
            pairs.append((cell("typical","typical","j"),j))
            pairs.append((cell("typical","typical","ub"),u))
    return pairs,facts


def build():
    d="records/R38.md"
    write("G38",dict(name="G38",kind="replay",program="exchange_fit.py",decision=d,samples=ex.SAMPLES,
                     arms=ex.ARMS,parents=ex.PARENTS,pred=ex.PRED,outputs=ex.OUTPUTS,
                     code=ex.CODE+["stage_exchange.py"],reserve_bytes=1_300_000_000))
    paired("S38",["R01","G17","G18","G22","G38"],d,*design(),amount=2_400_000_000)
    impact("S38",risk=True)


if __name__=="__main__":build()
