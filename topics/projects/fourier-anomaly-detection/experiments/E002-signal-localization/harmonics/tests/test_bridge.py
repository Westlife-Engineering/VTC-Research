"""The extra prior comparisons must replay the same group and eligibility equations."""
import numpy as np
import pandas as pd
import pytest

from harmonics import bridge,trigger
from signalops.provenance import write


def test_prior_panel_keeps_whole_groups():
    rows = []
    for kind,n,k in [('tiny',388,212),('normal',359,219),('other',179,40)]:
        for i in range(n):
            g = i%k
            name = 'vial' if g==211 else ['fabric','rice','sheet_metal','mint','usb_adaptor','bottle_cap'][g%6]
            db = 'a2' if name in ('vial','fabric','rice','sheet_metal') else 'real'
            rows.append(dict(uid=f'{kind}-{i}',group=f'{kind}-{g}',kind=kind,stratum=kind,category=name,db=db))
    roster = pd.DataFrame(rows).set_index('uid').sort_index()
    rng = np.random.default_rng(22)
    x,y = (pd.Series(q,index=roster.index) for q in rng.random((2,len(roster))))
    sub = roster.kind.eq('tiny')
    result = bridge.paired(roster,x,y,sub)
    assert result['paired_groups']==212 and result['paired_images']==388
    assert result['delta']==pytest.approx((result['a2']+result['real'])/2,abs=1e-12)
    assert result['bootstrap_valid']==2000
    # Vial is the unique one-group category. Changing only its score leaves its omission invariant.
    special = x.where(roster.category.ne('vial'),x*.2)
    changed = bridge.paired(roster,special,y,sub)
    assert result['without_vial']==changed['without_vial']
    assert result['delta']!=changed['delta']


def test_triggers_require_ablation_and_prior(monkeypatch,tmp_path):
    write(tmp_path/'evidence.json',dict(status='passed'))
    monkeypatch.setattr(trigger,'published',lambda key:(tmp_path,dict(run='test')))
    entries = []
    pairs = []
    for a in 'LMHN':
        for i,m in enumerate((*bridge.CONDITIONAL,*bridge.NORMAL)):
            entries.append(dict(arm=a,method=m,coverage=i/20,miss=.5,p50_ms=1))
        for p in ['DPhase','DLap']:
            for c in ['RMS','DC','Shuffle']:
                pairs.append(dict(arm=a,method=p+'Low',control=p+c,fixed_support=False,delta=-.02))
        pairs.append(dict(arm=a,method='K16xCross',control='K16Near',fixed_support=False,delta=-.01))
    pd.DataFrame(entries).to_csv(tmp_path/'main.csv',index=False)
    pd.DataFrame(entries).to_csv(tmp_path/'timing.csv',index=False)
    pd.DataFrame(pairs).to_csv(tmp_path/'contrasts.csv',index=False)
    assert 'K16Near' in trigger.material()
    pairs[-1]['fixed_support'] = True
    pd.DataFrame(pairs).to_csv(tmp_path/'contrasts.csv',index=False)
    with pytest.raises(ValueError):
        trigger.material()
