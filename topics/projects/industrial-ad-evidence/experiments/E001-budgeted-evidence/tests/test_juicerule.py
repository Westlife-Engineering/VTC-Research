from collections import Counter
from juicerule.design import CASES,RULES,questions,required,repair
from juicerule.measure import KEYS,parse,lookup,evaluate,pairs,score,flags,change

def test_design():
    assert len(set(questions().values()))==26
    assert len(CASES)==9 and len(RULES)==6
    for case in CASES:
        assert Counter(t for t,i,j in pairs(case[0]))==dict(reverse=6,switch=12,unrelated=6)
        for k in KEYS:
            assert required(case[0],k)==k['WRY'.index(case[0])]
            assert lookup(case,k)==('K' if case[1]==k['WRY'.index(case[0])] else k['WRY'.index(case[0])])
        assert Counter(lookup(case,k) for k in KEYS)=={i:4 for i in 'KBCO' if i!=case[1]}

def test_parse():
    assert parse('liquid',dict(raw=' W\n',stop='eos'))=='W'
    for key,raw in [('icon','K'),('actionBCO0','B.'),('targetBOC1','K'),('liquid','O')]:
        assert parse(key,dict(raw=raw,stop='eos'))=='?'
    assert parse('icon',dict(raw='O',stop='cap'))=='?'
    assert repair('?','?')==lookup('Y?','OBC0')=='?'

def test_counterfactual():
    text={s:{'action'+k:lookup(s,k) for k in KEYS} for s in CASES}
    data={}
    for s in CASES:
        z=dict(text[s],liquid=s[0],icon=s[1])
        z.update({'target'+k:required(s[0],k) for k in KEYS})
        data[s]=[dict(ticket='photo',**evaluate(z,'WB',text))]
        for key in ('lookup','transcript','compare','direct'):
            val,pr=score(data[s],s,key)
            assert val['all12']==int(s=='WB') and val['invalid']==0
            if s=='WB':
                assert [p['changed'] for p in pr]==[12,0,0]
                assert all(p['n']==p['both_right'] for p in pr)
        assert flags(data[s],'liquid','photo')==[s[0]=='W']
        assert flags(data[s],'both','photo')==[s=='WB']
    assert change(data,'WB','WC','direct','lookup','order')['lost']==8
    assert change(data,'WC','WB','lookup','direct','photo')['gained']==1
