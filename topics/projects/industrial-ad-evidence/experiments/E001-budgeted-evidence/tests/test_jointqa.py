from jointqa.message import work,permutation,prompts,responses

def test_prompt():
    bodies=['Q1\nA\nB\n','Q2\nC\nD\n','Q1\nA\nB\n','Q4\n']
    assert prompts(bodies,'single')==bodies
    for mode in ('forward','reverse'):
        out,=prompts(bodies,mode)
        for j,i in enumerate(permutation(4,mode),1):
            assert f'{j}. {bodies[i]}' in out
        assert out.count('Q1')==2

def test_alignment():
    def back(t):
        return responses([t],[2,3,4,4,4],'reverse')
    assert back('A D C C B')['pred']==['B','C','C','D','A']
    assert all(back('A D C C B')['strict'])
    for line in ('ADCCB','A, D, C, C, B','1. A\n2. D\n3. C\n4. C\n5. B'):
        assert back(line)['pred']==back('A D C C B')['pred']
        assert not any(back(line)['strict'])
    for line in ('A D C C B A','D C C B','A D C C B. Because','1. A 2. D 4. C 3. C 5. B'):
        assert not back(line)['aligned'] and not any(back(line)['pred'])
    assert back('A D C D B')['pred']==['B',None,'C','D','A']
    assert responses(['A then B','D',''],[2,3,3],'single')['pred']==['B',None,None]

def test_slots():
    u=[dict(tokens=[1,2,3],stop='eos'),dict(tokens=[1],stop='eos')]
    v=work([5,4],3,u)
    assert (v['pre'],v['padded'],v['rows'])==(15,16,20)
    assert v['lm_calls']==3 and v['decode_slots']==4 and v['peak']==10
    assert v['edges']==55+28 and v['new']==4 and v['visual']==6

def test_rescue():
    from jointqa.score import rescue,change
    a,b='real.single.full','real.reverse.full'
    rows=[(dict(arms={k:dict(hit=v,pred=v) for k,v in zip(
        [a,b,'gray.single.full','gray.reverse.full'],[[0,0,1],[1,1,0],[0,0,0],[1,0,0]])}),[0,1,2])]
    s=rescue(rows,'full','reverse')
    assert s['gain']==2 and s['loss']==1 and s['gain_gray_gain']==1
    assert s['image_only_single']==s['image_only_joint']==1
    v=change(rows,a,b)
    assert v['mixed']==v['plus']==1 and v['whole_gain']==v['whole_loss']==0

def test_forcing():
    from jointqa.depend import histories,ranges
    assert histories(['A','B','C'],[2,2,3],2)==dict(old=['A','B'],rotate=['B','A'])
    assert histories(['A','B','C'],[2,2,3],0)==dict(old=[],rotate=[])
    items=[f"Question: item{i}\nA. apple\nB. banana\n" for i in range(3)]
    for order in ('forward','reverse'):
        text,=prompts(items,order)
        words=[text[l:r] for l,r in ranges(text,items,order,1)]
        assert ' item1' not in words and ' item0' in words and ' item2' in words
        assert words.count(' apple')==words.count(' banana')==2

def test_overlap():
    from jointqa.explain import cue_words
    t=dict(options=['Round spot','long SCRATCH','long split'])
    assert cue_words(t,['Scratch?'])==['B']
    assert cue_words(t,['long'])==['B','C']
    assert cue_words(t,['few'])==['A','B','C']
