"""Post hoc development-only check of additive improvement relative to each source.

Question: does the margin of the phase branch over the Laplacian actually grow
when the same secondary input is added? No map transformation or readout change.
"""
from __future__ import annotations
from pathlib import Path
import tempfile
import sys
import numpy as np
import pandas as pd

from signalops import statistics as st
from signalops.provenance import ROOT,HERE,ARMS,sha,read,checked,digest,t0,elapsed,write,new_id
from signalops.publish import output
from .export import verified
from .resample import design,KEY


def contrasts(images):
    fields = ['uid',*st.ROSTER_COLUMNS]
    roster = images[fields].drop_duplicates().set_index('uid',verify_integrity=True).sort_index()
    assert len(roster)==926 and roster.kind.eq('tiny').sum()==388
    mask,index,w = design(roster,'tiny')
    assert len(index)==212
    result = []
    for arm in ARMS:
        for area in [10,5,20]:
            rows = images.loc[images.arm.eq(arm)&images.area.eq(area)&images.hot.eq(1)]
            for metric in ['coverage','miss']:
                wide = rows.pivot(index='uid',columns='method',values=metric).loc[roster.index]
                for branch in ('Chroma','Graph'):
                    for mode in ('Sum','Product'):
                        m,c = ['F'+source+branch+mode for source in ('Phase','Lap')]
                        a,b = wide[m]-wide[c],wide.Q11-wide.FLapEnergy
                        rec,weak = st.paired_metric(roster,a,b,mask)
                        assert len(weak)==1 and weak[0]['category']=='vial' and rec['bootstrap_valid']==2000
                        diff = (a-b).where(mask)
                        by = diff.groupby([roster[k] for k in KEY]).mean().reindex(index)
                        assert by.notna().all()
                        y = w@by.to_numpy()
                        np.testing.assert_allclose(y[0],rec['delta'],rtol=0,atol=2e-12)
                        assert rec['change_groups']==int(by.abs().gt(1e-12).sum())
                        if rec['status']=='eligible':
                            np.testing.assert_allclose(np.quantile(y[1:],[.025,.975]),
                                    [rec['ci_low'],rec['ci_high']],rtol=0,atol=2e-12)
                        libs = by.groupby(['db','category']).mean().groupby('db').mean()
                        result.append(dict(arm=arm,area=area,metric=metric,branch=branch,mode=mode,
                                fused_phase=m,fused_laplacian=c,without_vial=weak[0]['without_class_delta'],
                                a2=libs.a2,real=libs.real,**rec))
    return pd.DataFrame(result)


def run():
    start = t0()
    path = ROOT/'stages/frequency'
    assert ROOT.name=='20261226T020417Z-gpu41-c4ece5b41ab94652a6b32da78921b055'
    assert not (ROOT/'stages/P3').exists()
    lock = read(path/'lock.json')
    assert lock['hash']==digest(lock['protocol'])=='c7920ab123bea683fc6c9b75d6f62bb78a871f57e9d87aeb69df5d004d69d489'
    meta = verified(path/'tables/metrics.json',lock['hash'])
    assert meta['input']==sha(path/'scored/score.json')
    verified(path/'scored/score.json',lock['hash'])
    data = contrasts(pd.read_pickle(path/'scored/images.pkl'))
    assert len(data)==96
    location = ROOT/'audits/fusion-check'/new_id()
    location.mkdir(parents=True)
    raw = location/'interactions.csv'
    data.to_csv(raw,index=False)
    target = HERE/'results/fusion-check'
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='.fusion-') as temp:
        dest = Path(temp)/'fusion-check'
        output(data,dest/'interactions.csv')
        sources = ['additional/fusioncheck.py','additional/resample.py','signalops/statistics.py']
        record = dict(run=ROOT.name,protocol=lock['hash'],input=meta['input'],raw=sha(raw),
           metrics=sha(path/'tables/metrics.json'),code={k:sha(HERE/k) for k in sources},
           published={'interactions.csv':sha(dest/'interactions.csv')},rows=len(data),split='P2b-dev post hoc')
        write(dest/'evidence.json',record)
        if target.exists():
            for p in dest.iterdir():
                checked(target/p.name,sha(p))
        else:
            dest.rename(target)
    write(location/'receipt.json',dict(**record,status='passed',execution=elapsed(start),cmd=sys.argv,
                  export=sha(target/'evidence.json')))
    print('fusion check',location,flush=True)
    q = data.loc[(data.area==10)&(data.metric=='coverage')]
    print(q[['arm','branch','mode','candidate_mean','opponent_mean','delta','ci_low','ci_high','without_vial']].round(5).to_string(index=False))


if __name__=='__main__':
    run()
