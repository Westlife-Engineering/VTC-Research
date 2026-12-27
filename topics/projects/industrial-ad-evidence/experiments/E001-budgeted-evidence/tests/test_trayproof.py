from trayproof.design import parse,fields,gate,match

def test_strict():
    a = lambda s, stop='eos': parse(dict(raw=s,stop=stop))
    assert a(' PASS\n')==() and a('FAIL O 2')==(14,2)
    assert a('FAIL O 1') is None and a('FAIL A 3')==(0,3)
    assert a('FAIL A 0','cap') is None and a('FAIL') is None
    assert a('FAIL  B 2') is None and a('FAIL O 2\nFAIL A 0') is None

def test_any_violation():
    y = [1]*13+[0,2]
    assert match(y,(13,0)) and match(y,(14,2))
    assert not any(match(y,p) for p in [None,(),(13,2),(14,0),(1,1)])
    assert match([1]*15,()) and not match([1]*15,None)
    assert fields(y)==(13,0) and fields([1]*15)==() and fields([2,-1]) is None

def test_gate():
    assert gate([[1,2],[0,3]],3)==()
    assert gate([[1,2],[3,2]],2)==(1,0)
    assert gate([[1,3],[3,2]],2) is None
