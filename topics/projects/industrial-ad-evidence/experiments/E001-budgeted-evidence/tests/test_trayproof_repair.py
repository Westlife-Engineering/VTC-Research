from trayproof.repair import substitute,tables
from trayproof.design import match,fields
from trayproof.effects import trace

def test_slot():
    g = [0,2]+[1]*13
    r = dict(gold=g,**{'4':dict(counts=g)})
    d = {'4':dict(counts=[2]+[1]*14)}
    assert tables(r,d,'gold','normal',0)==[1,2]+[1]*13
    assert tables(r,d,'read4','normal',0)==[2,2]+[1]*13
    assert tables(r,d,'read4','ideal',0)==[1,2]+[1]*13
    assert fields(substitute(g,0,1))==(1,2) and g[0]==0

def test_chain():
    y = [2]+[1]*14
    after = [()]+[(0,2)]*14
    assert trace(y,(0,2),after)['strict']
    after[-1] = ()
    t = trace(y,(0,2),after)
    assert t['chain'] and not t['strict']
    assert not trace(y,None,after)['chain'] and not trace(y,(),after)['chain']
    assert not trace(y,(0,0),after)['chain']
    assert trace([1]*15,(),[()]*15)['strict']

def test_remaining():
    y = [2,0]+[1]*13
    t = trace(y,(0,2),[(1,0),(0,2)]+[(0,2)]*13)
    assert t['strict']
    assert not trace(y,(0,2),[(),(0,2)]+[(0,2)]*13)['chain']
    assert not trace(y,(0,2),[(0,2)]*15)['chain']

def test_residual():
    from trayproof.effects import rank_after,compare
    r = {'4':dict(margins=[[6,-1],[0,2]]),'gold':[0,2]}
    d = {'4':dict(margins=[[-1,0],[0,0]])}
    z = rank_after(r,d,'4',0,2)
    assert z['top'] and not z['over'] and z['below']
    a = compare([z],[z])
    assert a['equal']==1 and a['win']==0 and a['hit']==0
