"""Synthetic full-width label split, mask counts, compressed grid and grouped pairing."""
from io import BytesIO
import zlib

import numpy as np
import pandas as pd
import pytest

from aggregation import analysis, axes, grids, peaks
from aggregation.score import verify_count
from signalops import windows
from signalops.provenance import digest,sha


def test_manifest_excludes_private_request():
    req = dict(arm='M',protocol='old',op='Q11',methods=['Q11','Q19'],reference=[])
    task = digest(['quality',req])
    public = dict(arm='M',op='Q11',methods=req['methods'],task=task,kind='quality',ref='0')
    receipt = dict(kind='quality',task=task,request=digest(req))
    grids.verify_request(public,receipt,req,'old')
    for changed in (dict(arm='N'),dict(op='Q01'),dict(ref='16'),dict(task='other')):
        with pytest.raises(AssertionError):
            grids.verify_request(dict(public,**changed),receipt,req,'old')
    with pytest.raises(AssertionError):
        grids.verify_request(public,receipt,req,'new')


@pytest.mark.parametrize('constant',[True,False])
def test_fourteen_blind_rules_exact_joint_ties_and_side(constant):
    h,w = 49,53
    native = np.random.default_rng(53).integers(0,1 if constant else 15,(h,w)).astype('f4')
    cutoff = np.sort(native.ravel())[-((h*w+99)//100)]
    a,b = native>cutoff,native==cutoff
    arrays = [[int(a.sum()),int(b.sum()),int(constant),0]]
    for area,_ in windows.AREAS:
        arrays.append(np.column_stack([windows.rectangle_counts(mask,w,h,area) for mask in (a,b)]).ravel())
    blob = zlib.compress(np.concatenate(arrays).astype('<i4').tobytes())
    entry = dict(windows=windows.cpu_select(native,'private',windows.AREAS),empty=constant,integrals=[0,len(blob)])
    primary,small = grids.decode('private',w,h,entry,BytesIO(blob))
    idx,tied,diag = grids.solve('private',w,h,primary,small)
    x,y,s,_ = windows.grid(w,h,10)
    assert idx.shape==(14,2) and len(diag)==5
    p,q = np.triu_indices(len(x),1)
    valid = (np.abs(x[p]-x[q])>=s)|(np.abs(y[p]-y[q])>=s)
    p,q = p[valid],q[valid]
    maps = dict(Raw=primary,**peaks.scores(w,h,small),**axes.scores(w,h,primary)[0])
    for j,name in enumerate(grids.MAPS):
        scores = maps[name]
        total = scores[p]+scores[q]
        greedy = windows.greedy('private',w,h,10,scores)
        i,k = idx[2*j]
        assert [x[i],y[i],x[k],y[k],s]==greedy[:5]
        assert tied[2*j]==(max(greedy[-2:])>1)
        assert scores[idx[2*j+1]].sum()==total.max()
        assert tied[2*j+1]==((total==total.max()).sum()>1)
    if constant:
        assert tied.all() and (idx==idx[0]).all()
    entry['windows'][1][2] += 1
    with pytest.raises(AssertionError):
        grids.decode('private',w,h,entry,BytesIO(blob))


def test_border_and_slender_are_native():
    x,y = np.arange(5,17),np.array([20]*12)
    counts,pixels,edge,slender = verify_count(59,48,x,y)
    assert not edge and slender and pixels==12 and counts.max()==11
    assert verify_count(59,48,x,y-20)[2]
    assert verify_count(59,48,x[:3],y[:3])[3] is False


def test_complete_groups_same_directions_and_exclusions(tmp_path):
    meta = []
    for kind,n,k in [('tiny',388,212),('normal',359,219),('other',179,40)]:
        for i in range(n):
            g = i%k
            c = 'vial' if g==211 else ['fabric','sheet_metal','rice','mint','usb_adaptor','bottle_cap'][g%6]
            meta.append(dict(uid=f'{kind}-{i}',group=f'{kind}-{g}',db='a2' if c in
                            ('vial','fabric','sheet_metal','rice') else 'real',category=c,kind=kind,stratum=kind))
    frame = pd.DataFrame(meta).set_index('uid')
    ids = frame.index.to_numpy(str)
    ix = np.repeat(np.arange(388),2+(np.arange(388)<8))
    rng = np.random.default_rng(32)
    n = len(grids.RULES)
    hits = rng.integers(0,5,size=(784,n,2))
    path = tmp_path/'test.npz'
    np.savez(path,ids=ids,idx=np.broadcast_to(np.arange(n*2).reshape(n,2),(926,n,2)),
             opened=np.arange(926)%3==0,pixels=np.full(784,8),positions=ix,hits=hits,
             high=np.arange(784)%4==2,strict=hits[:,1,:].sum(1)<4,edge=np.zeros(784,bool),
             slender=np.ones(784,bool),ties=np.zeros((926,n),bool),diag=rng.random((926,5)))
    metrics,classes,pairs,details,diag,err = analysis.one(('L','Q11',path,sha(path),frame.sort_index()))
    assert len(metrics)==len(pairs)==14 and len(classes)==14*7 and len(details)==56 and len(diag)==3
    assert err<=3e-12
    for row in pairs:
        assert row['gain']+row['loss']+row['both']+row['neither']==784
        assert row['unique_gain']==row['gain']==row['slender_gain'] and row['edge_gain']==0
        assert row['paired_groups']==212 and abs((row['a2']+row['real'])/2-row['delta'])<1.e-12
