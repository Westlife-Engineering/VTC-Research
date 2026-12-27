import torch
from traybalance.design import ARMS, KINDS, triplet, transform
from traybalance.measure import measure, response, independent


def test_group():
    for i in range(15):
        for j in range(15):
            if i==j:
                continue
            gold = [1]*15
            gold[i],gold[j] = 0,2
            (_,a),(_,b),(_,c) = triplet(dict(gold=gold),dict(gold=[1]*15))
            assert a==c==sorted([i,j]) and not set(a).intersection(b)


def test_transform():
    z = torch.arange(32).reshape(2,16,1).float()
    for arm in ARMS:
        y = transform(z,arm)
        assert y.shape==(2,16 if arm=='full' else 8,1)
        assert y.mean()==z.mean()
        assert torch.equal(y,transform(z.flip(0),arm))==(arm in ('cross','shared'))
    assert transform(z,'local')[:,0,0].tolist()==[.5,16.5]
    assert transform(z,'cross')[:,0,0].tolist()==[8.,9.]
    z.fill_(1)
    changed = z.clone()
    changed[0] -= 1
    changed[1] += 1
    assert torch.equal(transform(z,'cross'),transform(changed,'cross'))
    assert not torch.equal(transform(z,'local'),transform(changed,'local'))


def test_scope():
    samples = [dict(counts=[0,2],query=dict(ticket=str(i)),cells=[0,1]) for i in range(3)]
    answers = {}
    for k in KINDS:
        for b in (0,1):
            for s in (0,1):
                for t,v in [('move',k=='target'),('give',b==1),('take',b==0)]:
                    a = dict(tokens=[int(s if v else 1-s)],scores=[0,0])
                    a['scores'][a['tokens'][0]] = 3
                    answers[k,t,b,s] = response(dict(swap=s,answer=a),[0,1])
    row,gaps = measure(samples,answers)
    assert row['complete'] and row['all_gaps'] and gaps['give']==[6,6]
    for s in (0,1):
        answers['target','give',1,s] = answers['target','give',0,s]
    row,gaps = measure(samples,answers)
    assert not row['complete'] and not row['give_win'] and gaps['give']==[0,0]
    true = [[2,-2],[-2,2]]
    false = [[-2,-2],[-2,-2]]
    values = {str(i):{'4':dict(margins=z)} for i,z in enumerate([true,false,false])}
    assert independent(samples,values,'4')['complete']
    samples[0]['counts'].reverse()
    assert not independent(samples,values,'4')['direction']
