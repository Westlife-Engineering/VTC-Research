"""R45. Compare adaptive donor choice to matched offline prefixes and original doors."""
import query_library as q
from designs import write,paired,P,M
from stage_b01 import impact


def design():
    pairs=[(a,b) for a in q.ARMS for b in (q.PARENT,P,M,"ag","A192",q.WITNESS,"r42_eight_joint","r42_full_joint")]
    pairs.extend((a,q.EIGHT) for a in (q.NEAR,q.FAR,q.COVER))
    pairs.extend([(q.NEAR,q.FAR),(q.COVER,q.NEAR),(q.COVER,q.FAR),(q.ONE,q.FIRST),(q.ONE,q.NEAR),(q.FIRST,q.EIGHT)])
    return pairs,{"nearest_by_budget":[q.EIGHT,q.NEAR,q.FIRST,q.ONE]}


def main():
    cfg=q.config()
    write("G45",dict(cfg,code=cfg["code"]+["stage_library.py","tables.py","donor_match.py"]))
    paired("S45",["R01","G06","G42","G45"],cfg["decision"],*design(),amount=2400000000)
    impact("S45",risk=True)


if __name__=="__main__":main()
