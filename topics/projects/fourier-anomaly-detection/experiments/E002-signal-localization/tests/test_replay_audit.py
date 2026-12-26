import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

from signalops import audit, statistics, windows
from signalops.figures import NAMES
from signalops.provenance import BASE


def test_grid_match_at_edges():
    for w,h in ((1024,1024),(4224,1056),(403,991),(2448,2048),(27,29)):
        for fraction in (5,10,20):
            x,y,side,valid=audit.axes(w,h,fraction)
            expected=windows.grid(w,h,fraction)
            for a,b in zip((x,y,side,valid),expected):
                np.testing.assert_array_equal(a,b)
            assert x.max()+side==w and y.max()+side==h
            if w<50:
                for i in range(len(x)):
                    independent=((np.abs(x-x[i])>=side)|(np.abs(y-y[i])>=side)).any()
                    assert valid[i]==independent


@pytest.mark.parametrize('shape',[(1,3),(3,1),(17,21),(28,32)])
def test_sparse_pixel_graph(shape):
    rng=np.random.default_rng(42)
    mask=rng.random(shape)<.15
    mask[0,-1]=mask[-1,0]=True
    groups=audit.sparse_components(mask)
    expected,n=ndimage.label(mask,np.ones((3,3)))
    assert n==len(groups)
    actual=np.zeros(shape,dtype=int)
    for x,y in groups:
        index=expected[y[0],x[0]]
        assert index>0 and (expected[y,x]==index).all()
        actual[y,x]=index
    assert np.array_equal(expected,actual)


def test_bootstrap_validation_with_repeated_lights():
    # Similar sample counts can lead to different image- and group-weighted means.
    rows=[]
    idx=0
    rng=np.random.default_rng(500)
    for db,classes in [('a2',4),('real',3)]:
        for category in range(classes):
            for g in range(6+category):
                for light in range(1+(g%3==2 and db=='a2')*5):
                    idx+=1
                    kind='tiny' if g else 'normal'
                    rows.append(dict(uid=str(idx),db=db,category=f'{db}{category}',group=f'{db}{category}/{g}',
                                     kind=kind,stratum=kind,coverage=rng.uniform(-1,1) if g else np.nan))
    test=pd.DataFrame(rows).set_index('uid')
    values=test.pop('coverage')
    target,_=statistics.paired_metric(test,values,values*0,test.kind.eq('tiny'),m=8)
    point,changes,n,quantile=audit.resample(test.assign(coverage=values),'coverage')
    assert point()==pytest.approx(target['delta'],abs=1e-13)
    assert changes==target['change_groups'] and n==target['bootstrap_valid']==2000
    for p,k in ((.025,'ci_low'),(.975,'ci_high'),(.025/8,'simultaneous_low'),(1-.025/8,'simultaneous_high')):
        assert quantile(p)==pytest.approx(target[k],abs=1e-13)
    assert tuple(NAMES)==BASE
