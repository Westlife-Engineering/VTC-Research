"""NY01. Text parsing never inspects the tray or its labels."""
import re
from targetpoint.local_measure import target

def parse(a,loose=False):
    if a['stop']!='eos':return None
    text=a['raw'].strip()
    sep=r'[ ,;|\n\t\r]+' if loose else ' '
    if re.fullmatch('[0-9](?:'+sep+'[0-9]){14}',text):
        return list(map(int,re.findall('[0-9]',text)))
    return None

def stats(v,goals):
    gold=target(*goals)
    assert len(v)==15
    xs=[int(x==t) for x,t in zip(v,gold)]
    both=xs[goals[0]-1]*xs[goals[1]-1]
    return dict(correct=sum(xs),h0=xs[goals[1]-1],h1=sum(x for x,t in zip(xs,gold) if t==1),
        h2=xs[goals[0]-1],both=both,unique=int(both and v.count(0)==v.count(2)==1),
        swapped=int(v[goals[0]-1]==0 and v[goals[1]-1]==2),all15=int(v==gold),
        n0=v.count(0),n1=v.count(1),n2=v.count(2),other=sum(x>2 for x in v),invalid=v.count(-1),
        ones=int(v==[1]*15),one_each=int(v.count(0)==v.count(2)==1 and v.count(1)==13))

def compare(u,v):
    """'v' is still in the order emitted for the reverse presentation."""
    assert len(u)==len(v)==15
    return dict(same_order=sum(x==y for x,y in zip(u,v)),
                followed=sum(x==y for x,y in zip(u,v[::-1])),
                same_exact=int(u==v),followed_exact=int(u==v[::-1]),
                same_target=sum(x==y and x in (0,2) for x,y in zip(u,v)),
                followed_target=sum(x==y and x in (0,2) for x,y in zip(u,v[::-1])))
