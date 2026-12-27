from pairingqa.design import SETUPS
from pairingqa.metrics import inspect,target,attribution,parse

def fake(fn):
    out={}
    for k in SETUPS:
        items=[]
        for j in range(2):
            v=fn(k,j)*(-1 if j else 1)
            w='AB' if v>=0 else 'BA'
            items.append(dict(scores=[v,0],tokens=[32+int(v<0)],stop='eos',raw=','.join(w[:len(k)])))
        out[k]=items
    return out

def test_true():
    assert target('XY',0)=='AB' and target('YX',1)=='AB'
    d=fake(lambda k,j:1 if k[0]=='X' else -1)
    for b in (False,True):
        x=inspect(d,b)
        assert x['four']==x['sep_both']==x['strict_all']==1
        assert x['assignment']==x['trials'] and not x['same']
    t=attribution(d)
    assert t['first']==t['sep']==1 and t['second']==0
    assert t['first_flip']==4 and not t['second_flip']

def test_cancel():
    d=fake(lambda k,j:1+2*j)
    for b in (False,True):
        x=inspect(d,b)
        assert x['correct']==2 and not x['four'] and x['tied']==2 and x['same']==2
    t=attribution(d)
    assert t['first']==t['second']==t['interaction']==0
    d=fake(lambda k,j:(1 if k[-1]=='Y' else -1)+3*j)
    t=attribution(d);q=inspect(d,True)
    assert t['first']==0 and t['second']==t['sep']==1 and q['sep_both']==1
    assert q['four']==0 and q['evidence']==1

def test_parse():
    assert parse('A, B.',2)=='AB' and parse(' B. ',1)=='B'
    assert not parse('AB',2) and parse('AB',2,True)=='AB' and not parse('A',2)
    assert not parse('Answer: A, B',2,True) and parse('A,A',2)=='AA'
    d=fake(lambda k,j:1)
    d['XY'][0]['raw']='A, A';d['YX'][1]['raw']='B'
    x=inspect(d,True)
    assert (x['invalid'],x['repeat'],x['proper'],x['one_letter'])==(1,1,2,1)

def test_mapped():
    from pairingqa.map_score import expand
    for raw,want in [('A.','A,B'),('B','B,A'),('C',''),('A,B','')]:
        assert expand(dict(raw=raw))['raw']==want
    for k in ('XY','YX'):
        for j in (0,1):
            word=target(k,j)
            assert parse(expand(dict(raw=word[0]))['raw'],2)==word
