from collections import Counter
import torch
from scaleclock.service import CONFIGS,MODES,stages,compress,choose

def test_schedule():
    arms=list(CONFIGS)
    schedule=list(stages(arms))
    assert schedule==list(stages(arms))
    assert len(schedule)==12*(10+96)
    assert Counter((a,m) for phase,i,a,m in schedule if phase=='warm')=={(a,m):10 for a in arms for m in MODES}
    for turn in '12':
        forward=[(i,a,m) for phase,i,a,m in schedule if phase=='f'+turn]
        backward=[(i,a,m) for phase,i,a,m in schedule if phase=='r'+turn]
        assert forward==backward[::-1] and len(set(forward))==288
        for j in range(12):
            assert set(Counter((a,m) for i,a,m in forward[j::12]).values())=={2}

def test_square():
    for side,k in CONFIGS.values():
        n=side//28
        sub=n//int(k**.5)
        v=torch.arange(n*n,dtype=torch.float16).reshape(-1,1)
        out,ix=compress(v,side,k)
        assert len(out)==len(ix)==k
        assert torch.equal(ix,v.view(n,n)[::sub,::sub].flatten().long())
        assert torch.equal(out[:,0],(ix.float()+(sub-1)*(n+1)/2).half())

def test_repeated_questions():
    qs=['ad','object','analysis','analysis']
    assert choose(qs,'ad')==['ad']
    assert choose(qs,'all')==qs
