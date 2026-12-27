from common import save
from priordraft.score import outcomes,paired
from priordraft.design import KEYS,parse
from scorecard import parents


def answer(raw,stop='eos'):
    return dict(raw=raw,stop=stop)


def case(side,lines):
    truth=dict(category='tile',defect=int(side!=-1),where=side)
    return outcomes('tile',truth,dict(zip(KEYS,map(answer,lines),strict=True)))


def test_decision():
    assert parse('tile',answer('Yes. Left.'))==(1,0)
    assert parse('tile',answer('Yes. Left.','cap'))==(1,-4)
    assert parse('tile',answer('No. Left.'))==(0,-1)
    assert parse('tile',answer('Nope'))==(-1,-1)
    assert parse('tile',answer('yes. left or right'))==(1,-2)
    assert parse('carpet',answer('Yes. Top right.'))==(1,0)


def test_metrics():
    n,x,y='No','Yes. Left','Yes. Right'
    normal=case(-1,[n,n,y,x,y])
    bad=case(1,[y,n,y,x,y])
    safe=case(1,[n,y,y,y,y])
    assert normal['follow_status'] and normal['follow_side'] and normal['bad_harm']
    assert bad['wrong_harm'] and bad['bad_harm'] and bad['right_joint']
    assert safe['good_rescue'] and safe['both_joint'] and safe['bad_rescue']
    changes=paired([dict(group='normal',first=normal,last=normal),
        dict(group='defect',first=bad,last=safe)],'first','last')
    assert next(t for t in changes if t['metric']=='wrong_joint')['gain']==1
    assert next(t for t in changes if t['metric']=='wrong_harm')['loss']==1


if __name__=='__main__':
    test_decision()
    test_metrics()
    save('summary.json',dict(inputs=parents(),tests=2))
