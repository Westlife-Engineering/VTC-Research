"""CPU checks of MS01 interventions and paired denominators, no real annotations."""
import torch
from detailqa.separate import assignment,decompose
from detailqa.score import expected,verify_perm,transition,overlap

def test_layout():
    v=torch.arange(196,dtype=torch.float16)[:,None]
    z=torch.arange(196,dtype=torch.float32)
    arms,stats=decompose(v,z)
    g,t,s=expected()
    assert arms['mean'][1].tolist()==g and arms['mean2'][1].tolist()==t and arms['same_coords'][1].tolist()==s
    assert s!=sorted(s) and len(set(s))==49
    assert torch.equal(arms['same_coords'][0],arms['repeated'][0])
    assert torch.equal(arms['centered'][0],arms['repeated'][0])
    expected_rows={}
    for k,p in enumerate(g):
        y,x=divmod(k,7)
        members=([p,p+14,p+1,p+15] if (y+x)%2 else [p,p+1,p+14,p+15])
        a,b,c,d=members
        vals=((a+b)/2,(c+d)/2)
        expected_rows[a]=vals
        expected_rows[c]=vals[::-1]
    for i,p in enumerate(t):
        assert tuple(arms[k][0][i].item() for k in ('mean2','reversed'))==expected_rows[p]
    assert stats['center_error']==stats['max_center_drift']==0

def test_wrong_block():
    d=torch.arange(49).flip(0).double()[:,None]
    ix=assignment(d)
    verify_perm(ix.tolist())
    assert torch.equal(d[ix].sort(0).values,d.sort(0).values)
    assert ix[:3].tolist()==[1,2,0]
    ix=assignment(torch.ones_like(d))
    assert ix[:4].tolist()==[1,0,3,2] and ix[-3:].tolist()==[48,46,47]
    for bad in [list(range(49)),[0]*49,list(range(1,49))+[0]]:
        try:verify_perm(bad)
        except AssertionError:continue
        raise AssertionError('invalid permutation was accepted')

def test_actual_fp16():
    v=torch.randn(196,17,generator=torch.Generator().manual_seed(42)).half()
    arms,stats=decompose(v,torch.zeros(196))
    g,t,s=expected()
    idx=torch.tensor([[i for i,u in enumerate(s) if u==p] for p in g])
    native=arms['mean2'][0][idx].double()
    assert torch.equal(native.flip(1),arms['reversed'][0][idx].double())
    center=native.mean(1,keepdim=True)
    assert torch.equal(center.half().expand_as(native),arms['centered'][0][idx])
    assert 0<stats['center_error']<.01
    half=(native[:,0]-native[:,1])/2
    alt=half[stats['permutation']]
    want=(center+torch.stack([alt,-alt],1)).half()
    assert torch.equal(want,arms['misplaced'][0][idx])
    assert float((want.double().mean(1)-center[:,0]).abs().max())==stats['max_center_drift']

def test_units():
    rows=[]
    for i,a,b,c in [(0,1,0,0),(0,0,1,1),(1,0,1,0),(2,1,0,1),(3,0,0,1)]:
        by={k:dict(hit=v,resp=v,margin=2*v-1) for k,v in [('mean',a),('mean2',b),('reversed',c)]}
        rows.append(dict(id=i,by=by))
    d=transition(rows,'mean','mean2')
    assert (d['images'],d['gain'],d['loss'],d['both'],d['plus'],d['minus'])==(4,2,2,1,1,1)
    assert d['switch']==4 and d['delta']==0
    x=overlap(rows,'reversed')
    assert x['h011']==x['h010']==x['h101']==x['h100']==x['h001']==1

def test_same_type_and_matrix():
    from detailqa.score import matrix,summarize
    from itertools import product
    # Same image and task, 16 distinct questions, including all bit patterns.
    rows=[]
    for i,values in enumerate(product((0,1),repeat=4)):
        by={k:dict(hit=v,margin=2*v-1,tie=0,strict=v,valid=1,tokens=2,limit=0) for k,v in
            zip(('mean','mean2','reversed','misplaced'),values,strict=True)}
        rows.append(dict(id='image',qid=str(i),task='analysis',text=10,by=by))
    for mask in matrix(rows):
        assert mask['n']==4 and mask['both']==mask['neither']==mask['reversed_only']==mask['misplaced_only']==1
    u=summarize(rows,'mean2')
    assert u['images']==1 and u['n']==16 and u['complete']==0 and u['correct']==8
    assert u['macro']==0.5 and u['text']==160 and u['visual']==16*98

def test_malformed_tokens():
    from detailqa.score import verify_arm
    letters=[32,33,34,35,36]
    row=dict(tokens=[32,151645],stop='eos',mass=.9,scores=[4.,1.,3.,0.,-1.])
    verify_arm({'answers':[row]},[{}],letters)
    for damaged in (dict(tokens=[32]),dict(tokens=[34,151645]),dict(stop='cap'),dict(mass=float('nan'))):
        try:verify_arm({'answers':[dict(row,**damaged)]},[{}],letters)
        except AssertionError:continue
        raise AssertionError('damaged answer passed')
