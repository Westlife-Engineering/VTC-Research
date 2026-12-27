def test_design():
    from linguaqa.design import form,prompts,KEYS
    from fruitqa.design import qa
    a=form('A')
    assert a[:5]==[qa()[k] for k in KEYS] and a[-1]==form('B')[-1]==qa()['mixed']
    assert len(set(a+form('B')))==21
    for z in ('ZA','ZB'):
        assert all('油桃' in s and '橘子' in s for s in prompts()[z])
        assert prompts()[z][3].rfind('油桃')<prompts()[z][3].rfind('橘子')
        assert prompts()[z][4].rfind('油桃')>prompts()[z][4].rfind('橘子')

def test_readout():
    from linguaqa.measure import readout
    assert readout('both',' 1  2。')==readout('both','1 2.')=='1 2'
    for x in ['二','２','2个','2.0','0 2']:
        assert not readout('total',x)
    assert not readout('both','02') and readout('total','0')=='0'

def test_reversal():
    from linguaqa.measure import reversal
    import numpy as np
    x=reversal(*map(np.array,([1,1,1,0,1],[0,0,1,1,0],[1,1,1,0,0],[1,0,0,1,1])))
    assert x['changed']==3 and x['source_both']==3 and x['opposite']==1
    assert x['lost_first_only']==x['lost_second_only']==x['both_lost']==x['both_gained']==1

def test_matched():
    from fruitqa.score import permutation
    import numpy as np
    labels=np.array([0,1,1,0])
    scores=np.eye(3)[labels]
    x,_,trials=permutation(scores,labels)
    y,_,_=permutation(scores+np.array([2,3,4]),labels)
    assert x==y==1 and len(trials)==4 and np.all(trials==1)
