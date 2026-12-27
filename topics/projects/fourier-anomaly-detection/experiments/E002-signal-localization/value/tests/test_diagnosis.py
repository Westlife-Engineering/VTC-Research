import math
import numpy as np
import pandas as pd
import pytest
from value import development as d, bounds as b, reliability as r
from value.recheck import rank_corr


def test_feature_limits():
    constant=np.full((5,6,3),227,dtype=np.uint8)
    assert d.image_cues(constant)==dict(contrast=0,direction=0,chromatic=0)
    ramp=np.broadcast_to(np.arange(6,dtype=np.uint8)[None,:,None],(5,6,3))
    m=d.image_cues(ramp)
    assert m['contrast']==pytest.approx(np.std(np.arange(6))/255)
    assert m['direction']==1 and m['chromatic']==0
    assert d.image_cues(np.rot90(ramp))==m
    red=ramp.copy()
    red[:,:,1:]=0
    assert d.image_cues(red)['chromatic']==pytest.approx(2/3)
    red[:,:,1]=5-ramp[:,:,0]
    assert d.image_cues(red)['chromatic']==1


def test_affine_and_pixel_budget():
    a=(0,0,2,0,2)
    assert d.overlap(a,a)==1
    assert d.overlap(a,(2,0,0,0,2))==1
    assert d.overlap(a,(1,0,3,0,2))==pytest.approx(3/5)
    assert d.overlap(a,(0,2,2,2,2))==0
    with pytest.raises(AssertionError):
        d.overlap((0,0,1,0,2),a)
    win=[[10,10,*a,.3,.2,1,1]]
    assert d.output_cues(.1,[.1]*32,win,10,20)==dict(cal_rank=.5,hot_mass=1.,boxes=a)
    assert d.output_cues(.1,[.2]*32,win,20,20)['hot_mass']==.5
    with pytest.raises(AssertionError):
        d.output_cues(.1,[.2]*32,win,10,10)


def test_ordinal():
    assert r.ordinal([0,2,2,7,12],[-1,-1,1,1,0])==.875
    assert r.ordinal([0,2,2,7],[-1,-1,1,1])==.875
    assert r.ordinal([1,2,3],[-1,0,-1]) is None
    assert r.ordinal([1,2,3],[-1,0,1])==1
    with pytest.raises(ValueError):
        r.ordinal([1,2,float('nan')],[1,0,1])
    assert r.summary([])['average'] is None
    assert r.summary([.5])['omit_low'] is None
    assert r.summary([.3,.5,.7])['omit_low']==pytest.approx(.4)
    assert r.spearman([4,7,8],[7,2,1])==pytest.approx(-1)
    assert r.spearman([1,1,1],[2,4,8]) is None
    assert r.spearman([1,1,2],[1,2,3])==pytest.approx(math.sqrt(.75))


def test_budget_ladder_and_miss():
    # Product x has two images, y has one. u has two different covered domains.
    idx=pd.MultiIndex.from_tuples([('u',1),('u',2),('v',1),('w',1)],names=['uid','component'])
    h=pd.DataFrame(dict(a=[1,0,1,0],b=[0,1,0,1]),index=idx).astype(bool)
    categories=pd.Series({'u':'x','v':'x','w':'y'})
    row=b.budgets(h,~h,categories,['a','b'])
    assert row['fixed']==.625 and row['by_product']==row['by_image']==.875 and row['union']==1
    assert row['every_method_missed']==row['all_uncovered']==row['all_hit']==0
    no_contact=~h.copy()
    h.loc[('w',1),'b']=False
    row=b.budgets(h,no_contact,categories,['a','b'])
    assert row['all_uncovered']==1 and row['all_zero_contact']==0
    assert row['no_hit_fraction']==.5 and row['missed_fraction']==0


def test_independent_rank_check():
    rows=[dict(a=x,b=y,t=z,u=0) for x,y,z in [(1,0,3),(3,3,2),(2,2,1)]]
    assert rank_corr(rows,'a','b','t')==pytest.approx(math.sqrt(.75))
    assert rank_corr(rows,'a','','t')==pytest.approx(-.5)
    assert rank_corr(rows,'a','b','u') is None
    assert rank_corr(rows[1:],'a','b','t') is None


def synthetic():
    labels=pd.DataFrame(dict(category=['A']*3+['B']*3,group=range(6),tiny=True,very_small=False,
                     high_texture=False,pixels=1),index=pd.Index(list('abcdef'),name='uid'))
    methods=list(d.CORE)+['alt'+str(i) for i in range(11)]
    records=[]
    for j,uid in enumerate(labels.index):
        for k,name in enumerate(methods):
            records.append(dict(uid=uid,component=1,method=name,pixels=1,shape='compact',edge=0,
                                covered=int(j==k),miss=int(j!=k),top01=float(j==k or j==0)))
    reg=pd.DataFrame(records).set_index(['uid','component','method'])
    im=reg.reset_index('component').rename(columns={'covered':'coverage'})
    return labels,im,reg


def test_synthesis():
    labels,im,reg=synthetic()
    tables=b.build(labels,im,reg)
    assert len(tables['headroom'])==12
    assert tables['headroom'][-1]['by_image']==1
    assert tables['headroom'][-2]['union']==pytest.approx(5/6)
    assert tables['headroom'][-1]['fixed']==pytest.approx(1/6)
    assert len(tables['exclusive'])==21
    assert tables['exclusive'][1]['high_repaired']==pytest.approx(2/6)
    assert tables['structure'][0]['raw_gap']==1
    assert all(x['left']==x['right']==1 for x in tables['alternatives'])
    query=labels[['category']].copy()
    for k in d.PRE:
        query[k]=np.arange(len(query))
    signal=im[['coverage']].copy()
    for k in d.POST:
        signal[k]=signal.coverage
    cal=pd.DataFrame({k:[1.,2.] for k in d.RGB},index=['A','B'])
    aux=r.build(labels,im,query,signal,cal)
    assert len(aux['concordance'])==20*7*2
    assert len(aux['calibration_trends'])==15*3
    for row in aux['concordance']:
        if row['min_each']==3:
            assert row['products']==0 and row['average'] is None
        elif row['cue'] in d.POST and row['products']:
            assert row['average']==1
