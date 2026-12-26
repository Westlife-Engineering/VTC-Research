"""Pre-study readout on original P2b alone. The windows here are always Q11."""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from signalops.provenance import read,checked,write,sha,t0,elapsed,ARMS
from .rank import rank_tables
from .runner import OBS,BASE


def main():
    start = t0()
    raw = checked(BASE/'stages/P2b/scored/images.pkl','4189083e6c1954567f0772a0fb671aff481ade3c11bfc6cbba26460a6a194188')
    table = pd.read_pickle(raw)
    d = table[table.area.eq(10)&table.hot.eq(1)&table.ref.eq('main')&table.method.isin(['Q11','Q11_original'])].copy()
    index = ['arm','uid']
    target = d[d.method.eq('Q11')].set_index(index,verify_integrity=True).sort_index()
    old = d[d.method.eq('Q11_original')].set_index(index,verify_integrity=True).sort_index()
    assert len(target)==4*926 and target.index.equals(old.index)
    assert target[['db','category','group','kind']].equals(old[['db','category','group','kind']])
    images = pd.concat([target,target.assign(method='Q11_original',score=old.score)]).reset_index()
    assert not (OBS/'receipt.json').exists()
    OBS.mkdir(exist_ok=True,parents=True)
    report = rank_tables(images,OBS)['rank_macro']
    selected = report[report.db.eq('equal-db')&report.scope.eq('without_vial')]
    for method,want in [('Q11',[.4745,.4434,.4338,.4032]),('Q11_original',[.5118,.4691,.4991,.5325])]:
        values = selected[selected.method.eq(method)].set_index('arm').loc[list(ARMS),'coverage_rank']
        np.testing.assert_allclose(values.to_numpy(),want,rtol=0,atol=.000051)
        print(method,values.round(5).to_dict())
    write(OBS/'receipt.json',dict(parent=BASE.name,images=sha(raw),fixed='Q11',source=sha(__file__),
        calculation=sha(checked_rank()),cmd=sys.argv,execution=elapsed(start),files={f.name:sha(f) for f in OBS.glob('*.csv')}))


def checked_rank():
    from pathlib import Path
    return Path(__file__).with_name('rank.py')


if __name__=='__main__':
    main()
