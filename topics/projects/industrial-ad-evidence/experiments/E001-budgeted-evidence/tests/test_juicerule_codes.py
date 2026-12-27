from juicerule.codes import interpret, prompts
from juicerule.score_codes import count

def test_codes():
    assert len(set(prompts().values()))==24
    for key,seq in [('first','KBCO'),('last','BCOK')]:
        assert ''.join(interpret(key,dict(raw=v,stop='eos')) for v in 'ABCD')==seq
    assert interpret('first',dict(raw='A.',stop='eos'))=='?'
    assert interpret('keep',dict(raw='Y',stop='eos'))==interpret('replace',dict(raw='N',stop='eos'))=='K'

def test_joint():
    rows=[dict(ticket=0,gold='B',original='O',first='B',last='C'),
          dict(ticket=0,gold='K',original='O',first='K',last='K')]
    a=count(rows,'mean','first+last','action')
    b=count(rows,'mean','first+last','binary')
    assert a['right']==1 and a['changed']==1 and a['all6']==0 and a['gained']==1
    assert b['right']==2 and b['changed']==0 and b['all6']==1 and b['gained']==1
