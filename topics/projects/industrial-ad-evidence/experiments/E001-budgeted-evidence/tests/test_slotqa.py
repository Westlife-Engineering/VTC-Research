def test_actions():
    from slotqa.design import STATES,WORDS
    from slotqa.measure import parse,derive,gold,ranking
    assert [derive(s) for s in STATES]==list('ABCDE')
    assert derive('TT')==derive('?T')==derive('EF')=='?'
    assert gold('FT')['count']==gold('TF')['count']=='2'
    assert gold('ET')['above']==gold('FE')['above']=='N'
    assert parse('reverse',dict(raw='A ',stop='eos'))=='E'
    assert parse('upper',dict(raw='A',stop='eos'))=='?'
    assert parse('action',dict(raw='A.',stop='eos'))=='?'
    z={'reverse':dict(scores=list(range(len(WORDS))))}
    assert ranking(z,'reverse','B','C')==1

def test_repair_truth():
    from slotqa.measure import gold,evaluate
    from slotqa.design import STATES
    for s in STATES:
        q=gold(s)
        ans={k:dict(raw=v,stop='eos') for k,v in q.items()}
        ans['reverse']['raw']='EDCBA'[STATES.index(s)]
        _,_,a=evaluate(ans,s,{})
        assert a['both_actions']==a['fields']==a['derived_direct']==1
        ans['upper']=dict(raw='?',stop='eos')
        _,_,b=evaluate(ans,s,{})
        assert b['fields']==b['valid']==0 and b['wrong_fields_correct_action']==1

def test_preservation():
    import torch
    from slotqa.read import spatial
    v=torch.arange(196).reshape(-1,1).half()
    y,i=spatial(v,'body')
    assert y.flatten().tolist()==[14*r+c for r in range(6,13) for c in range(3,10)]
    assert i.numel()==49
    z,j=spatial(v,'mean')
    assert z.flatten().tolist()==(j+7.5).tolist() and len(j)==49
