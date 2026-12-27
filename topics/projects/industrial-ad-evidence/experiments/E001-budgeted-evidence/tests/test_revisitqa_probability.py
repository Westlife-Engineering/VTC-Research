"""Tiny exhaustions of same-question and same-image complete-hit expectation."""
from itertools import combinations,product
import numpy as np
from revisitqa.study import probability,null_complete


def test_quota():
    for n in range(1,8):
        for k in range(n+1):
            draws=[set(v) for v in combinations(range(n),k)]
            for must in range(n+1):
                for avoid in range(n+1-must):
                    ok=[set(range(must))<=z and not set(range(must,must+avoid))&z for z in draws]
                    assert np.mean(ok)==probability(n,k,must,avoid)


def test_joint():
    # Three questions on one image, all possible low/high hits, one or two topic pools.
    for bits in product((0,1),repeat=6):
        low,high=np.array(bits).reshape(2,3)
        both=lambda x:np.where(x,high,low).all()
        pos=np.arange(3)
        pool=np.zeros(3,dtype=int)
        assert null_complete(pool,{0:(2,1)},pos,low,high,True)==np.mean([both(True),both(False)])
        pool=np.array([0,0,1])
        draws=[[i,1-i,j] for i in (0,1) for j in (0,1)]
        assert null_complete(pool,{0:(2,1),1:(2,1)},pos,low,high,False)==np.mean([both(x) for x in draws])
