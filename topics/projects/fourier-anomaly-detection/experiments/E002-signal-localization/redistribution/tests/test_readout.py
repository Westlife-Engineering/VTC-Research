import numpy as np
import pandas as pd

from redistribution import joint, readout
from signalops.windows import grid


def test_selection_preserves_greedy_on_tie():
    w,h = 201,79
    x,y,_,_ = grid(w,h,10)
    u='0'*64
    pair = joint.select(u,w,h,np.zeros_like(x),1)
    result = readout.selection(pair,u,'Q01','M',True)
    assert result['joint']==result['greedy'] and result['gain']==0
    assert (result['alternate']==result['greedy']) is False
    assert readout.covered(pair.greedy,x,y)==readout.covered(pair.joint,x,y)


def test_two_rules_on_full_paired_shape():
    meta = []
    regions = []
    for i in range(388):
        g = i%212
        cls = 'vial' if g==211 else 'abcdef'[g%6]
        db = 'a2' if cls in ('a','b','c','vial') else 'real'
        meta.append(dict(uid=str(i),group=str(g),db=db,category=cls,kind='tiny',stratum='tiny'))
        for k in range(2+(i<8)):
            regions.append(dict(uid=str(i),method='Q01',arm='N',component=k+1,pixels=8,
                greedy_pixels=2*k,alternate_pixels=2*k,joint_pixels=4 if i%3 else 2*k))
    meta.append(dict(uid='normal',group='normal',db='real',category='f',kind='normal',stratum='normal'))
    df = pd.DataFrame(meta).set_index('uid').sort_index()
    labels = df.assign(opened=1)
    records,err = readout.summarize_set((df,pd.DataFrame(regions),labels))
    assert len(records)==6 and err<3e-12
    for row in records:
        assert row['paired_images']==388 and row['paired_groups']==212
        if row['rule']=='alternate':
            assert row['delta']==row['change_groups']==0 and np.isnan(row['ci_low'])
        if row['rule']=='joint' and row['metric']=='coverage':
            assert row['delta']>0 and row['change_groups']>5
