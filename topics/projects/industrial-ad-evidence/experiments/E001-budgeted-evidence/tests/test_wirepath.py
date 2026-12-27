def test_answer_path():
    from wirepath.measure import canon,scores,parse
    y=dict(color='yellow',L=2,R=2,left=1,right=2)
    ans={k:dict(raw=str(a),stop='eos') for k,a in {**y,'record':'Yellow 1 2'}.items()}
    z=scores(canon(ans,False),y)
    assert z['pair']==z['record']==z['all5']==1
    z=scores(canon(ans,True),y)
    assert z['opposite']==1 and not z['record_pair']
    ans['left']['raw']='1.'
    assert canon(ans,False)['left'] is None and canon(ans,False,True)['left']==1
    assert parse('color',dict(raw='the wire',stop='eos'),True) is None
    assert parse('record',dict(raw='yellow 1',stop='eos'),True) is None
    assert parse('record',dict(raw='yellow 1 2',stop='cap'),True) is None

def test_layout():
    import torch
    from wirepath.design import MASKS,spatial
    v=torch.arange(196).reshape(-1,1)
    for m,c in MASKS.items():
        z,ix=spatial(v,m)
        assert ix.tolist()==[j*14+i for j in range(3,11) for i in c]
        assert len(z)==len(set(ix.tolist()))==48 and torch.equal(z.flatten(),ix)
    assert set(MASKS['ends']).isdisjoint(MASKS['middle'])
    assert set(MASKS['left']).isdisjoint(MASKS['right'])

def test_mirror():
    from wirepath.measure import orientation
    a=dict(left=dict(scores=[0,4,2]),right=dict(scores=[0,1,3]))
    b=dict(left=a['right'],right=a['left'])
    assert orientation(a,b,1,2)['delta']==4
    assert orientation(a,b,1,2)['both']==1
    assert orientation(a,a,1,2)['tie']==1
