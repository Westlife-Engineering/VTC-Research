import pytest
from value.misses import partition


def example(n):
    row=dict(stage='toy',arm='M',method='x',db='one',category='item',
             model_tiny_missed=n,contact_on_model_misses=n-1)
    observed=dict(images=str(n),groups=str(n),signal_fully_missed_images='1',
                  signal_half_coverage='0.2',regions=str(2*n))
    weights=dict(groups=str(n),images=str(n),signal_half_coverage_group='0.2' if n>=5 else '',
                 support='descriptive' if n>=5 else 'counts-only')
    return row,observed,weights


def test_support():
    assert partition(*example(4))['ungated_half_coverage'] is None
    five=partition(*example(5))
    assert five['ungated_half_coverage']==.2 and five['contact_images']==4
    row,observed,weights=example(1)
    weights['signal_half_coverage_group']='.2'
    with pytest.raises(AssertionError):
        partition(row,observed,weights)
    row['model_tiny_missed']=0
    assert partition(row,None,None)['support']=='empty'


def test_misaligned():
    row,observed,weights=example(10)
    weights['groups']='5'
    with pytest.raises(AssertionError):
        partition(row,observed,weights)
    weights['groups']='10'
    row['contact_on_model_misses']=1
    with pytest.raises(AssertionError):
        partition(row,observed,weights)
