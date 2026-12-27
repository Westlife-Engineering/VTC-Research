def test_masks():
    import numpy as np
    from targetpoint.inventory import best
    a=np.array([[False,True],[False,True]])
    b=~a
    assert best([(a,b),(b,a)])==dict(best_a=1,best_b=1,best_two=1,best_same=0)
    assert best([(a,a),(b,b)])['best_same']==1

def test_grid():
    import numpy as np
    from targetpoint.cells import cell,check
    assert cell(0,0)==1 and cell(.5,.5)==8 and cell(.99,.999)==15 and cell(1,.5) is None
    m=np.zeros((90,150),bool)
    m[30:60,60:90]=True
    assert check(m)==(8,1.0,True)

def test_decode():
    from targetpoint.score import decode
    def test(s,q='cell_empty'):
        return decode(q,dict(raw=s,stop='eos'))['value']
    assert test('3 5')==15 and test('1 1')==1 and test('2 1')==6
    assert not any(test(s) for s in ('0 1','4 2','3, 5','1 1 1','21'))
    assert test('[{"bbox_2d":[0,0,392,392],"label":"defect"}]','box_double')==8

def test_assignment():
    from targetpoint.score import rates
    t=[(1,2),(3,4),(5,6),(7,9),(8,10)]
    p=[(1,2),(4,3),(6,6),(None,None),(1,2)]
    d=rates(t,p)
    assert d['joint']==d['equal']==d['invalid_pair']==d['exchanged']==d['distinct_wrong']==1
    assert d['mismatch_expectation']==.25 and d['double']==1 and d['empty']==2
