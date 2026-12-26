from fractions import Fraction
from hashlib import sha256
import numpy as np
import pytest
from signalops.windows import ALL, cpu_select, grid, side, uniform, random_pairs, greedy


@pytest.mark.parametrize('w,h', [(31,63),(93,73),(113,31),(19,19)])
def test_exact_ties_and_grid(w,h):
    arr=np.random.default_rng(4).integers(0,5,(h,w)).astype('f')
    arr[-1,-1]=5
    for a,k,x,y,z,t,s,*extra in cpu_select(arr,'a',ALL):
        assert abs(x-z)>=s or abs(y-t)>=s
        xs,ys,_,_=grid(w,h,a)
        budget=Fraction(k*w*h,1000)
        n=int(np.ceil(float(budget)))
        cutoff=sorted(arr.flat,reverse=True)[n-1]
        weight=(budget-int((arr>cutoff).sum()))/int((arr==cutoff).sum())
        def score(i,j):
            sub=arr[j:j+s,i:i+s]
            return (int((sub>cutoff).sum())+weight*int((sub==cutoff).sum()))/s**2
        def key(i,j):
            return (-score(i,j),sha256(f'42/a/{i}/{j}/{s}/{s}'.encode()).digest())
        sorted_pairs=sorted(zip(xs,ys),key=lambda p:key(*p))
        for i,j in sorted_pairs:
            second=next(((u,v) for u,v in sorted_pairs if abs(i-u)>=s or abs(j-v)>=s),None)
            if second:
                break
        assert (x,y,z,t)==(i,j,*second)
        assert (extra[0],extra[1])==(float(score(x,y)),float(score(z,t)))


def test_geometry_and_controls():
    for w,h in [(4224,1056),(2448,2048),(1024,1024),(1400,1900),(19,19)]:
        for area in [5,10,20]:
            x,y,s,valid=grid(w,h,area)
            assert s==side(w,h,area) and x.max()==w-s and y.max()==h-s
            assert 200*s*s<=area*w*h
            for a,b,c,d,e in (*random_pairs(w,h,area),uniform(w,h,area)):
                assert min(a,b,c,d)>=0 and max(a,c)+e<=w and max(b,d)+e<=h
                assert abs(a-c)>=e or abs(b-d)>=e
                assert s==e
