"""OL. Check physical swaps, validity, layout confounds, and type-specific sensitivity."""
from itertools import product
from amend.panel import SETS
from matchref.design import design,widths,prompts
from matchref.measure import exchange,raw_stats,letter,match,skew,margins

def test_schedule():
    a=[dict(ticket=str((c,i,u,v)),category=c,order=i,defect=u,where=v)
       for c,i,u,v in product(SETS,range(3),range(2),range(2))]
    jobs,keys=design(a)
    assert len(jobs)==24 and len(keys)==96
    for g in jobs:
        other=jobs[(g['group']+12)%24]
        assert g['targets']==other['targets'] and set(g['refs']).isdisjoint(other['refs'])
        spec=[r for r in keys if r['group']==g['group']]
        assert sorted(r['desired'] for r in spec)==[[0,0],[0,1],[1,0],[1,1]]
        assert sorted(r['kind'] for r in spec)==['agree']*2+['split']*2
        words=' '.join(prompts(g['category']))
        assert not any(k in words for k in ('left','right','upper','lower',*SETS[g['category']][3]))
    assert widths('ref1',0)==widths('ref0',1)==('mean','mean','full')

def test_match():
    assert letter(dict(raw=' A. ',stop='eos'))==-1
    assert letter(dict(raw=' A. ',stop='eos'),True)==0
    assert letter(dict(raw='AA',stop='eos'),True)==-1
    assert letter(dict(raw='B',stop='cap'),True)==-1
    assert match([[0,1],[0,0],[1,1]])==-1
    assert match([[1],[1],[1]])==-1
    assert match([[1],[-1],[1]])==-1
    assert match([[0],[1],[0]])==1

def test_switch():
    # margins contain an additive prompt bias and a target-specific common bias
    def row(j):
        target=[j,1-j]
        return dict(gold=target,raw=[target,target],arm='ref0',kind='split',code=j*3,group=5,
            margin=[[4+j,1+j],[5+j,2+j]])
    r=[row(k) for k in (0,1)]
    assert raw_stats(r,False)['both_stable']==2
    assert exchange(r)['all_eight']==1 and exchange(r)['joint_tie']==2
    assert skew(r)['choose_wide']==4
    assert margins(r)['both2']==0
    r[1]['margin']=[[0,1],[0,1]]
    assert exchange(r)['joint_win']==2
    r[1]['raw'][1]=[-1,-1]
    assert raw_stats(r,False)['changed']==3 and not exchange(r)['all_eight']

def test_orthogonal():
    from matchref.measure import decompose
    rows=[]
    for a,b in product((0,1),repeat=2):
        x,y=1-2*a,1-2*b
        rows.append(dict(group=0,gold=[a,b],margin=[[3+x,4+y],[-3+x,-4+y]]))
    d={(r['task'],r['term']):r['mean'] for r in decompose(rows)}
    assert d['type','common']==3 and d['place','common']==4
    assert d['type','type']==d['place','place']==1
    assert d['type','place']==d['place','type']==d['place','interaction']==0
