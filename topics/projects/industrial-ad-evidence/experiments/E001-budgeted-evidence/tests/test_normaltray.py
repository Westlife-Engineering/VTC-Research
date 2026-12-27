"""OH01. Preallocation signs, disjoint selectors, ties and target denominators."""
import numpy as np
from normaltray.measure import layouts,unique_top,macro,assemble,yellow
from normaltray.rule import freeze,keep
from normaltray.panel import code

def answer(d,weight=1):
    logits=[0.]*10
    logits[d]=weight
    return dict(scores=logits,raw=str(d),stop='eos')

def plate(j):
    return dict(ticket=str(j),texture=list(range(15)),full16=dict(answers=[answer(1,i+1) for i in range(15)]),
                mean4=dict(answers=[answer(1) for _ in range(15)]))

def test_rules():
    assert keep(np.zeros(15))==list(range(1,6))
    p=freeze([plate(i) for i in range(12)])
    assert p['layout']['both']==[15,14,13,12,11]
    assert p['layout']['anti_both']==[1,2,3,4,5]
    masks,bins=layouts(p)
    assert masks[bins['uniform']].sum(0).tolist()==[1001]*15
    assert not masks[bins['mean4']].any() and masks[bins['full16']].all()
    assert np.all(masks[bins['match_both']].sum(1)==5)
    assert len(bins['match_both'])==336  # 2 corners and 3 non-corner edges

def test_weight():
    z=np.array([[[1,1,0],[1,3,2],[3,1,4]]])
    a=unique_top(z,np.array([1,1,2]))
    assert a.tolist()==[[False,True,True]]
    assert macro(a,np.array([1,1,2])).tolist()==[.75]
    assert code(dict(kind='logical_anomalies',masks=[dict(major=7),dict(major=1)],name='missing_pushpin'))=='-1,7'

def test_complex():
    m=np.array([[False]*15,[True]*15])
    a,b,c=map(plate,range(3))
    b['full16']['answers'][7]=answer(0)
    c['full16']['answers'][7]=answer(2)
    labels=[dict(goal=1,role='normal',cells=[]),dict(goal=0,role='single',cells=[8]),
            dict(goal=2,role='multi',cells=[8,14])]
    n,q=assemble([a,b,c],labels,m)
    assert not n['false_tray'].any()
    assert q[0][1]['joint'].tolist()==[0,1]
    assert q[0][1]['slot_auc'].tolist()==[.5,1.]
    assert q[1][1]['target_hit'].tolist()==[0,1]
    assert q[1][1]['slot_hit'].tolist()==[0.,.5]
    assert not q[1][1]['tray_perfect'].any()
    y=yellow([dict(role='single',cells=[1],goal=d,yellow=[0]+[1]*14) for d in (0,2)])
    assert [t['locate'] for t in y]==[1,0]
