"""Checks independent of private images."""
from copy import deepcopy
from collections import Counter
from pathlib import Path
from hashlib import sha256

import pytest
from PIL import Image

from transfer import cohort as c


def test_layered():
    counter={str(i):i for i in range(27)}
    a=c.partition(counter)
    assert a==c.partition(dict(reversed(tuple(counter.items()))))
    for k in range(9):
        assert sorted(a[str(k*3+i)] for i in range(3))==list('AAC' if k%3==2 else 'ABC')
    assert len(c.partition(dict.fromkeys(counter,0)))==27
    with pytest.raises(AssertionError):
        c.partition({'test':0})


def test_closure_and_identity():
    comp=c.Components()
    for p,q in [('z','a'),('b','t'),('f','z'),('f','t')]:
        comp.link(p,q)
    assert {comp.root(p) for p in 'zabtf'}=={'a'}
    first,edges={},set()
    def one(db,s,r,w,g):
        c.exact(dict(sha256=s,rgb_sha256=r,width=w,height=4),first,edges,db,g)
    one('real','x','pixels',2,'1')
    one('oldreal','y','pixels',4,'old')
    assert not edges
    one('old','z','pixels',2,'other')
    assert edges=={('real','1','old','other','rgb')}


def test_masks(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'DB',tmp_path)
    row=dict(mask='img.png',width=20,height=40,db='ksdd2')
    for n in [0,1,2,3]:
        im=Image.new('L',(20,40))
        for i in range(n):
            im.putpixel((0,i),1)
        im.save(tmp_path/'img.png')
        r=c.label(row)
        assert r['tiny']==(n==1) and r['positive']==(n!=0)
        assert r['pixels']==n
        with pytest.raises(AssertionError):
            c.label(dict(row,width=25))


def test_role_isolation():
    batches=[]
    for db,n in [('real',27),('ad',15),('visa',12),('ksdd2',1)]:
        for cat in range(n):
            for i in range(42+70+1):
                uid=f'{db}/{cat}/{i}'
                batches.append(dict(db=db,category=str(cat),group=uid,path=uid,sha256=uid,rgb_sha256=uid,
                                    split='train' if i<42 else 'test',positive=i==112,tiny=i==112))
    expected=c.select(batches)
    assert c.select(list(reversed(batches)))==expected
    tally=Counter((r['db'],r['category'],r['role']) for r in expected)
    for (db,cat,role),n in tally.items():
        assert n==(32 if role=='cal' else 65 if db=='real' else 71)
    for r in expected:
        assert (r['role']=='cal')==(r['split']=='train')
        assert r['db']=='real' or r['fold']=='C'
    dup=deepcopy(batches)
    for r in dup:
        r['rgb_sha256']='duplicate'
    with pytest.raises(AssertionError):
        c.select(dup)
