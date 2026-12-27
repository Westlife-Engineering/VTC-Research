from absentchoice.panel import LETTERS, NONE, jobs
from absentchoice.score import pair_stats, prompt
from common import save
from scorecard import parents


def fake(answer, offset):
    return dict(raw=answer, scores=[offset+2*(a==answer) for a in LETTERS],
                tokens=[LETTERS.find(answer)],stop='eos')


def metrics(views,policy):
    return pair_stats([prompt(v,[fake(policy(v,j),10*j) for j in (0,1)],range(5)) for v in views])


def verify_panel():
    seen = set()
    for p,rs in jobs(parents()[0]):
        assert [r['sha256'] for r in rs]==p['digests']
        seen.update(p['digests'])
        for i,v in enumerate(p['views']):
            assert v['n']==4 and v['order']==i%2
            assert v['targets']==p['views'][i%2]['targets']
            assert v['prompt'].count(NONE)==2*int(i>=2)
            if i>=2:
                assert v['exc']+'. '+NONE+'\n' in v['prompt']
        assert p['views'][2]['exc']==p['views'][3]['exc']
        assert p['views'][4]['exc']==p['views'][7]['exc']
        assert p['views'][5]['exc']==p['views'][6]['exc']
    assert len(seen)==258



def test_outcomes():
    from identical.freeze import prompts
    from absentchoice.panel import make
    views = make(dict(uid="fixture",task="loc",digests=["x","y"],
                      views=prompts("Question: Where? \n",["left","right","top","bottom"],"left","bottom")))["views"]
    true = metrics(views,lambda v,j:v['targets'][j])
    assert true['both']==4 and true['both_orders']==2 and true['eight']==true['intact_and_eight']==1
    assert true['correct_reject']==true['specific']==4 and true['false_reject']==true['reverse']==0
    assert true['direction']==2 and true['answer_shift']==true['none_shift']==1
    wrong = metrics(views,lambda v,j:v['targets'][1-j])
    assert wrong['reverse']==wrong['false_reject']==wrong['to_rival']==4 and wrong['direction']==-2
    const = metrics(views,lambda v,j:v['exc'] or 'A')
    assert const['both']==const['direction']==const['eight']==0 and const['always']==1
    assert const['correct_reject']==const['false_reject']==const['foil_reject']==4
    concrete = metrics(views,lambda v,j:next(a for a in v['targets'] if a!=v['exc']))
    assert concrete['never']==1 and concrete['to_rival']==concrete['specific']==4
    invalid = metrics(views,lambda v,j:'E')
    assert invalid['invalid']==16 and invalid['both']==invalid['to_foil']==0


if __name__=='__main__':
    test_outcomes()
    verify_panel()
    save('summary.json',dict(inputs=parents(),tests=2))
