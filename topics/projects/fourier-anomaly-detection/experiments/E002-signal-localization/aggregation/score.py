"""Join sealed selections to the D masks in a separate CPU process."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fad.data import load_mask
from redistribution import joint
from signalops import statistics as st
from signalops.audit import sparse_components
from signalops.provenance import ARMS,checked,read,sha
from signalops.windows import grid
from .grids import METHODS,RULES


def verify_count(w,h,x,y):
    """Two independent pixel counters for every candidate that intersects the native bounding box."""
    p = joint.component(w,h,x,y)
    u,v,s,_ = grid(w,h,10)
    left,top,right,bottom = map(int,(x.min(),y.min(),x.max(),y.max()))
    potential = (u+s>left)&(u<=right)&(v+s>top)&(v<=bottom)
    assert not p.counts[~potential].any()
    for j in np.flatnonzero(potential):
        exact = ((x>=u[j])&(x<u[j]+s)&(y>=v[j])&(y<v[j]+s)).sum()
        assert exact==p.counts[j]
    width,height = right-left+1,bottom-top+1
    edge = min(left,top,w-1-right,h-1-bottom)==0
    slender = max(width,height)>=4*min(width,height)
    return p.counts,p.pixels,edge,slender


def unseal(parent,stage):
    source = stage/'scored'
    analysis = stage/'readout-score'
    raw,extra = read(source/'score.json'),read(analysis/'receipt.json')
    assert raw['quality']==extra['quality']==sha(stage/'quality-accepted.json')
    assert extra['scored']==sha(source/'score.json')
    roster = st.load_roster(checked(source/'roster.csv',raw['files']['roster.csv']))
    assert len(roster)==926 and roster.group.nunique()==471 and roster.kind.eq('tiny').sum()==388
    old = pd.read_pickle(checked(analysis/'domains.pkl',extra['files']['domains.pkl']))
    images = pd.read_pickle(checked(source/'images.pkl',raw['files']['images.pkl']))
    images = images[images.area.eq(10)&images.hot.eq(1)&images.method.isin(METHODS)]
    meta = read(parent/'meta/prepared.json')
    private = read(checked(parent/'private/roster.json',meta['roster']))
    layout = {}
    for u in roster.index:
        row = private[u]
        assert row['role']=='dev' and row['category']==roster.at[u,'category']
        if not row['tiny']:
            assert roster.at[u,'kind']!='tiny'
            continue
        mask = load_mask(row)
        assert roster.at[u,'kind']=='tiny' and int(mask.sum())==row['mask_pixels']
        h,w = mask.shape
        layout[u] = [verify_count(w,h,x,y) for x,y in sparse_components(mask)]
        assert len(layout[u])==roster.at[u,'regions']
    assert sum(map(len,layout.values()))==784 and len(layout)==388
    return roster,layout,images,old


def frame(path,category,arm,m,roster,layout):
    with np.load(path,allow_pickle=False) as data:
        assert data['method'].item()==m and data['arm'].item()==arm
        w,h = map(int,data['size'])
        ids = data['ids'].tolist()
        assert len(ids)==len(set(ids)) and set(ids)==set(roster.index[roster.category==category])
        idx = data['indices'].astype(np.int64)
        assert idx.shape==(len(ids),len(RULES),2)
        u,v,s,_ = grid(w,h,10)
        a,b = idx[:,:,0],idx[:,:,1]
        assert np.all((np.abs(u[a]-u[b])>=s)|(np.abs(v[a]-v[b])>=s))
        regions = []
        for uid,pair in zip(ids,idx,strict=True):
            for i,(counts,pixels,edge,slender) in enumerate(layout.get(uid,()),1):
                hits = counts[pair]
                assert hits.shape==(len(RULES),2) and np.all(hits.sum(1)<=pixels)
                regions.append((uid,i,pixels,edge,slender,hits))
        return ids,idx,data['ties'],data['diag'],regions


def score(parent,stage,blind,out):
    cert = read(blind/'receipt.json')
    assert cert['stage']=='blind' and cert['raw']==4*926*len(METHODS)
    roster,layout,images,old = unseal(parent,stage)
    files = {}
    used = set()
    for arm in ARMS:
        for m in METHODS:
            samples = []
            for cat in sorted(roster.category.unique()):
                fn = f'{cat}-{arm}-{m}.npz'
                assert fn not in used
                samples.append(frame(checked(blind/fn,cert['files'][fn]),cat,arm,m,roster,layout))
                used.add(fn)
            ids,idx,ties,diag,regions = zip(*samples)
            ids = np.concatenate(ids)
            idx,ties,diag = map(np.concatenate,(idx,ties,diag))
            panels = images[images.arm.eq(arm)&images.method.eq(m)].set_index('uid',verify_integrity=True)
            assert len(ids)==len(panels)==926 and set(ids)==set(panels.index)==set(roster.index)
            opened = panels.loc[ids,'opened'].to_numpy(dtype=bool)
            uid,number,pixels,edge,slender,hits = map(np.asarray,zip(*(v for cat in regions for v in cat)))
            positions = pd.Index(ids).get_indexer(uid)
            assert hits.shape==(784,len(RULES),2) and positions.min()>=0
            roi = old[old.arm.eq(arm)&old.method.eq(m)].set_index(['uid','component'],verify_integrity=True)
            order = pd.MultiIndex.from_arrays([uid,number])
            assert len(roi)==len(order)==784 and order.is_unique and (order.isin(roi.index)).all()
            source = roi.reindex(order)
            for i,k in enumerate(('greedy_pixels','joint_pixels')):
                assert np.array_equal(hits[:,i].sum(1),source[k])
            assert np.array_equal(pixels,source.pixels)
            changed = 2*hits[:,0,:].sum(1)>=pixels
            check = pd.DataFrame(dict(uid=uid,coverage=changed,p=hits[:,0,:].sum(1))).groupby('uid')
            base = panels.loc[check.size().index]
            np.testing.assert_allclose(base.coverage,check.coverage.mean(),rtol=0,atol=1e-12)
            assert np.array_equal(base.miss,check.p.sum().eq(0))
            high = source.top01.ge(.5).to_numpy()
            strict = source.status.eq('strict').to_numpy()
            fn = f'{arm}-{m}.npz'
            np.savez_compressed(out/fn,ids=ids,idx=idx,ties=ties,diag=diag,positions=positions,
                                high=high,strict=strict,pixels=pixels,edge=edge,slender=slender,
                                hits=hits,opened=opened,component=number)
            files[fn] = sha(out/fn)
    assert used==set(cert['files'])
    return dict(files=files,images=926,tiny=388,groups=212,domains=784,
                scored_pairs=4*len(METHODS)*len(RULES)*784,blind=sha(blind/'receipt.json'))
