"""Post-seal join. Whole-image coverage endpoints from the exact same window pair."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from aggregation.score import verify_count
from fad.data import load_mask
from redistribution import joint
from redistribution.space import guard
from signalops.audit import sparse_components
from signalops.provenance import ARMS, checked, read, sha
from signalops.statistics import load_roster
from signalops.windows import grid
from .blind import sealed, COUNTS
from .geometry import matrices, hits
from . import peak

KEY = ['arm','method','uid']
ROI = KEY+['component']


def endpoints(pair,uid,components,mat,idx,counts,proof):
    """Return scores, never the coordinates of a GT optimum."""
    orbit,indices,details,fp = sealed(pair,uid)
    assert fp==proof and np.array_equal(counts,details) and np.array_equal(indices,idx)
    coverage,miss,cap = mat
    n = len(components)
    stats = orbit.score(coverage,miss)
    p,j,a = indices
    total = np.asarray([v.pixels for v in components],dtype=np.int64)
    raw = np.stack([hits(components,*k) for k in (p,j,a)])
    assert np.all(raw>=0) and np.all(raw<=total)
    matched = 2*raw>=total
    for k,result,values in zip((p,j,a),matched,raw,strict=True):
        assert coverage[k]==result.sum() and miss[k]==(values.sum()==0)
    assert stats['lo']<=min(coverage[p],coverage[a])<=max(coverage[p],coverage[a])<=stats['hi']
    assert stats['joint_lo']<=coverage[j]<=stats['joint_hi']<=cap<=n
    assert stats['lo']-1.e-12<=stats['expected']<=stats['hi']+1.e-12
    assert stats['miss_lo']<=stats['miss_expected']<=stats['miss_hi']
    assert stats['miss_lo']<=miss[p]<=stats['miss_hi']
    if counts[2]==1:
        assert stats['lo']==stats['hi'] and stats['miss_lo']==stats['miss_hi']
    joint_max = stats['joint_hi']
    for name in ('expected','lo','hi','joint_lo','joint_hi'):
        stats[name] /= n
    stats.update(coverage=float(coverage[p])/n,miss=float(miss[p]),joint=float(coverage[j])/n,cap=cap/n,
                 alternate=float(coverage[a])/n,domains=n,gained=int((matched[2]&~matched[0]).sum()),
                 lost=int((matched[0]&~matched[2]).sum()),changed_domains=int((matched[0]!=matched[2]).sum()),
                 geometry_gap=n-cap,objective_gap=cap-joint_max,
                 ordering_gap=joint_max-int(coverage[j]),joint_domains=int(coverage[j]))
    assert sum(stats[k] for k in ('geometry_gap','objective_gap','ordering_gap','joint_domains'))==n
    return stats,raw


def category(args):
    cat,source,methods,blind,files = args
    guard()
    records,regions = [],[]
    cache = {}
    uids = None
    for a in ARMS:
        for m in methods:
            name = f'{cat}-{a}-{m}.npz'
            with np.load(checked(blind/name,files[name]),allow_pickle=False) as pack:
                data = dict(pack)
            assert data['method'].item()==m and data['arm'].item()==a
            ids = data['ids'].tolist()
            if uids is None:
                uids = ids
                w,h = map(int,data['size'])
                assert len(ids)==len(source) and set(ids)==set(source)
            assert uids==ids and (w,h)==tuple(data['size'])
            assert data['indices'].shape==(len(ids),3,2) and data['counts'].shape==(len(ids),4)
            cache[a,m] = data
    x,y,s,_ = grid(w,h,10)
    for k,uid in enumerate(uids):
        row = source[uid]
        assert row['role']=='dev' and row['category']==cat and (row['width'],row['height'])==(w,h)
        if row['tiny']:
            mask = load_mask(row)
            assert mask.shape==(h,w) and int(mask.sum())==row['mask_pixels']
            parts = []
            for xx,yy in sparse_components(mask):
                values,n,_,_ = verify_count(w,h,xx,yy)
                parts.append(joint.Component(w,h,n,values))
            components = tuple(parts)
            assert sum(c.pixels for c in components)==row['mask_pixels']
            mat = matrices(w,h,components)
        for (a,m),data in cache.items():
            idx,counts = data['indices'][k],data['counts'][k]
            (i,j),_,alt = idx
            equal,swapped = np.array_equal(idx[0],alt),np.array_equal(idx[0,::-1],alt)
            rec = dict(arm=a,method=m,uid=uid,same=equal,swapped=swapped,different=not (equal or swapped),
                       x1=x[i],y1=y[i],x2=x[j],y2=y[j],side=s,**dict(zip(COUNTS,counts,strict=True)))
            if row['tiny']:
                pair = joint.select(uid,w,h,data['values'][k],int(data['denoms'][k]))
                results,raw = endpoints(pair,uid,components,mat,idx,counts,data['proofs'][k])
                rec.update(results)
                for num,part in enumerate(components,1):
                    regions.append((a,m,uid,num,part.pixels,*raw[:,num-1]))
            records.append(rec)
    return pd.DataFrame(records),pd.DataFrame(regions,columns=ROI+['pixels','original','joint','alternate'])


def historical(sources,roster,results,detail):
    """Check all original positions and score endpoints, plus all D perturbations."""
    for i,(_,stage,own) in enumerate(sources):
        folder = stage/'scored'
        rec = read(folder/'score.json')
        def source(name):
            return checked(folder/name,rec['files'][name])
        assert roster.equals(load_roster(source('roster.csv')))
        def primary(path):
            f = pd.read_pickle(source(path))
            return f.loc[f.area.eq(10)&f.hot.eq(1)&f.method.isin(own)]
        fields = ['x1','y1','x2','y2','side']
        images = primary('images.pkl')[KEY+fields+['opened','coverage','miss']]
        aligned = results[results.method.isin(own)].merge(images,on=KEY,suffixes=('','_old'),validate='one_to_one')
        assert len(aligned)==len(images)==len(own)*4*926
        for field in fields:
            assert aligned[field].eq(aligned[field+'_old']).all()
        tiny = aligned[aligned.domains.notna()]
        for field in ('coverage','miss'):
            np.testing.assert_allclose(tiny[field],tiny[field+'_old'],atol=1.e-12,rtol=0)
        detail0 = detail[detail.method.isin(own)]
        labels = primary('regions.pkl')[ROI+['pixels','covered']]
        check = detail0.merge(labels,on=ROI+['pixels'],validate='one_to_one')
        assert len(check)==len(detail0)==784*4*len(own) and check.original.eq(check.covered).all()
        if not i:
            prev = stage/'readout-score'
            prior = read(prev/'receipt.json')
            old = pd.read_pickle(checked(prev/'domains.pkl',prior['files']['domains.pkl']))
            cols = ['greedy_pixels','joint_pixels','alternate_pixels']
            overlap = check.merge(old[ROI+cols],on=ROI,validate='one_to_one')
            assert len(overlap)==len(old)==len(check)
            for new,k in zip(('original','joint','alternate'),cols,strict=True):
                assert overlap[new].eq(overlap[k]).all()
        yield images[KEY+['opened']]


def score(sources,blind,out,workers):
    cert = read(blind/'receipt.json')
    parent,stage,_ = sources[0]
    scored = stage/'scored'
    rec = read(scored/'score.json')
    roster = load_roster(checked(scored/'roster.csv',rec['files']['roster.csv']))
    assert len(roster)==926 and roster.group.nunique()==471 and roster.kind.eq('tiny').sum()==388
    prepared = read(parent/'meta/prepared.json')
    private = read(checked(parent/'private/roster.json',prepared['roster']))
    methods = [m for _,_,own in sources for m in own]+list(peak.METHODS)
    panels = len(methods)*len(ARMS)
    work = [(c,{u:private[u] for u in f.index},methods,blind,cert['files']) for c,f in roster.groupby('category')]
    with ProcessPoolExecutor(workers) as pool:
        data,detail = [pd.concat(x,ignore_index=True) for x in zip(*pool.map(category,work))]
    assert len(data)==cert['maps']+cert['peak_maps']==926*panels and not data.duplicated(KEY).any()
    assert len(detail)==784*panels and not detail.duplicated(ROI).any()
    tiny = data[data.domains.notna()]
    assert len(tiny)==388*panels and set(tiny.uid)==set(roster.index[roster.kind.eq('tiny')])
    assert tiny.groupby('uid').cap.nunique().eq(1).all()
    assert np.array_equal(tiny.domains,roster.loc[tiny.uid,'regions'])
    gates = pd.concat(list(historical(sources,roster,data,detail)),ignore_index=True)
    gates = pd.concat([gates,peak.scored_gates(data,detail,gates)],ignore_index=True)
    data = data.merge(gates,on=KEY,validate='one_to_one')
    assert len(data)==926*panels and set(data.opened.unique())<={0,1}
    for name,frame in [('images',data),('roster',roster)]:
        frame.to_pickle(out/(name+'.pkl'))
    return dict(files={p.name:sha(p) for p in out.glob('*.pkl')},blind=sha(blind/'receipt.json'),
                tiny=388,groups=212,domains=784,images=926*200,replayed=784*200,prior_replayed=784*128,
                peak_images=926*16,peak_replayed=784*16)
