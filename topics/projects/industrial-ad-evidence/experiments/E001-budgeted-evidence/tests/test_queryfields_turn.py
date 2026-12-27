"""OK02 geometry, vocabulary, semantic inversion, and order checks."""
import numpy as np
from PIL import Image
from amend.design import desired,index
from amend.panel import SETS
from queryfields.design import six
from queryfields.rotation import axis,bit,prompts,clockwise
from queryfields.turnscore import restore


def test_axis():
    for c in SETS:
        x,y = SETS[c][0],axis(c)
        assert y!=x
        for side in (0,1):
            a = np.zeros((5,7),np.uint8)
            a[1+2*side,1+4*side] = 1
            r,s = np.where(np.asarray(clockwise(Image.fromarray(a))))
            assert (int(s[0]>=2) if y=="x" else int(r[0]>=3))==side^bit(c)


def test_options():
    for c in SETS:
        old = six(c)
        new = prompts(c)
        assert list(old)==list(new)
        for k,t in new.items():
            assert (t==old[k])==k.startswith("kind")
            if not k.startswith("kind"):
                words = ("left half","right half") if axis(c)=="x" else ("upper half","lower half")
                assert all(u in t for u in words)
                assert (t.index(words[0])<t.index(words[1]))==k.endswith("0")
        for z in range(4):
            for k in ("kind","where","joint"):
                actual = desired(k+"0",z^bit(c))
                a = np.array([[actual,actual]])
                assert (restore(a,np.array([bit(c)]),k)==desired(k+"0",z)).all()
            for j in range(2):
                assert index("where"+str(j),z%2)==index("where"+str(j^bit(c)),(z^bit(c))%2)


def test_inverse():
    p = np.array([[0,1],[0,-1]])
    assert restore(p,np.array([0,1]),"where").tolist()==[[0,1],[-1,1]]
    assert restore(p,np.array([0,1]),"joint").tolist()==[[0,1],[1,-1]]
