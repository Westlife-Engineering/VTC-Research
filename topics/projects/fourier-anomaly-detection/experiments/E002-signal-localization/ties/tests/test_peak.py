"""The post-R addendum uses both existing tie conventions and both chosen supports."""
from io import BytesIO
import zlib

import numpy as np
import pandas as pd
import pytest

from aggregation import grids
from signalops import windows
from signalops.provenance import write,sha
from ties import blind,peak


def test_secondary_peak_replays_two_different_solvers_without_gt(monkeypatch,tmp_path):
    monkeypatch.setattr(peak,'STAGE',tmp_path)
    w,h = 49,55
    ids = ['tied','varied']
    rng = np.random.default_rng(424)
    buf = BytesIO()
    q,idx,ties = [],[],[]
    for i,u in enumerate(ids):
        image = rng.integers(0,1+7*i,(h,w)).astype('f4')
        p = np.sort(image.ravel())[-((h*w+99)//100)]
        a,b = image>p,image==p
        records = [[a.sum(),b.sum(),1-i,0]]
        for area,_ in windows.AREAS:
            records.append(np.column_stack([windows.rectangle_counts(m,w,h,area) for m in (a,b)]).ravel())
        blob = zlib.compress(np.concatenate(records).astype('<i4').tobytes())
        entry = dict(integrals=[buf.tell(),len(blob)],windows=windows.cpu_select(image,u,windows.AREAS),empty=i==0)
        buf.write(blob)
        q.append(dict(uid=u,methods=dict(Q01=entry)))
        index,flags,_ = grids.solve(u,w,h,*grids.decode(u,w,h,entry,buf))
        idx.append(index)
        ties.append(flags)
    f = tmp_path/'blind/cat-N-Q01.npz'
    f.parent.mkdir()
    def save():
        np.savez(f,source='parent',arm='N',method='Q01',ids=ids,size=(w,h),indices=idx,ties=ties)
        write(f.parent/'receipt.json',dict(files={f.name:sha(f)}))
    j = dict(task='parent',arm='N',cat='cat')
    save()
    result = peak.blind_records(j,'Q01',dict(native=[w,h]),q,buf,blind.sealed)
    assert set(result)=={'Q01_Peak','Q01_Mean'} and len(result['Q01_Mean'])==2
    idx[0][2] = 0
    save()
    with pytest.raises(AssertionError):
        peak.blind_records(j,'Q01',dict(native=[w,h]),q,buf,blind.sealed)


def test_supplementary_gates_match_both_arms_and_labels(tmp_path,monkeypatch):
    monkeypatch.setattr(peak,'STAGE',tmp_path)
    d = tmp_path/'scored'
    d.mkdir()
    ids = np.array(['i'+str(x) for x in range(926)])
    pos = np.repeat(np.arange(388),2+(np.arange(388)<8))
    component = np.concatenate([np.arange(1,k+1) for k in np.bincount(pos)])
    files,labels,raw = {},[],[]
    for arm in 'LMHN':
        for m in peak.BASE:
            opened = np.arange(len(ids))%7==0
            raw.append(pd.DataFrame(dict(uid=ids,arm=arm,method=m,opened=opened)))
            out = d/f'{arm}-{m}.npz'
            hit = np.arange(784*14*2).reshape(784,14,2)%10
            np.savez(out,ids=ids,opened=opened,component=component,positions=pos,hits=hit,pixels=np.full(784,20))
            files[out.name] = sha(out)
            for r in peak.RULES:
                j = grids.RULES.index(r+'_G')
                labels.append(pd.DataFrame(dict(uid=ids[pos],arm=arm,method=m+'_'+r,component=component,pixels=20,
                        original=hit[:,j].sum(-1),joint=hit[:,j+1].sum(-1))))
    write(d/'receipt.json',dict(files=files))
    expected = pd.concat(raw,ignore_index=True)
    table = pd.DataFrame(dict(method=np.repeat(list(peak.METHODS),4*len(ids))))
    detail = pd.concat(labels,ignore_index=True)
    joined = peak.scored_gates(table,detail,expected)
    assert len(joined)==len(table) and joined.opened.sum()==2*expected.opened.sum()
    detail.loc[0,'joint']+=1
    with pytest.raises(AssertionError):
        peak.scored_gates(table,detail,expected)
