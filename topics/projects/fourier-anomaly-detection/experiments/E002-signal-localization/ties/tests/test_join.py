"""Exercise the seal and the grouped comparison chain with synthetic ties only."""
import numpy as np
import pandas as pd
import pytest

from redistribution import joint
from signalops.windows import grid
from ties import analysis,blind,geometry,score


@pytest.mark.parametrize('levels',[1,2,5,20000])
def test_bound_decomposition_and_seal(levels):
    w,h = 19,14
    rng = np.random.default_rng(12)
    v = rng.integers(0,levels,size=len(grid(w,h,10)[0]),dtype=np.int64)
    result = joint.select('t',w,h,v,levels)
    orbit,idx,ties,token = blind.sealed(result,'t')
    parts = tuple(joint.component(w,h,np.array(x),np.array(y))
                  for x,y in [([0],[0]),([10,11],[13,13]),([2,3],[6,6]),([18],[2])])
    masks = geometry.matrices(w,h,parts)
    stats,hits = score.endpoints(result,'t',parts,masks,idx,ties,token)
    assert stats['geometry_gap']==2 and stats['objective_gap']>=0 and stats['ordering_gap']>=0
    assert stats['lo']<=stats['expected']<=stats['hi']
    assert stats['cap']>=stats['joint_hi']>=stats['joint']>=stats['joint_lo']
    assert hits.shape==(3,4) and 0<=stats['miss_expected']<=1
    assert orbit.contains(*idx[0]) and orbit.contains(*idx[2])
    if levels==1:
        assert stats['objective_gap']==0 and stats['cap']==stats['hi']==.5
    with pytest.raises(AssertionError):
        score.endpoints(result,'t',parts,masks,idx,ties,'wrong')


def synthetic_panel(methods):
    cats = ['rice','fabric','sheet_metal','mint','bottle_cap','usb_adaptor']
    n = 388
    i = np.arange(n)
    group = i%212
    df = pd.DataFrame(dict(group=group.astype(str),kind='tiny',stratum='tiny',
        uid=['img'+str(x) for x in i],category=['vial' if g==211 else cats[g%6] for g in group]))
    df['db'] = np.where(df.category.isin(cats[:3]+['vial']),'a2','real')
    roster = df.set_index('uid').sort_index()
    cells = [(a,m) for a in 'LMHN' for m in methods]
    rng = np.random.default_rng(430)
    observed = rng.integers(0,2,n*len(cells)).astype(float)
    data = pd.DataFrame(dict(uid=np.tile(df.uid,len(cells)),arm=np.repeat([a for a,m in cells],n),
        method=np.repeat([m for a,m in cells],n),domains=np.tile(2+(i<8),len(cells)),
        coverage=observed,expected=observed*.9+.05,alternate=observed,joint=observed,lo=0,hi=1,cap=1,
        joint_lo=0,joint_hi=1,miss=1-observed,miss_expected=.95-.9*observed,miss_lo=0,miss_hi=1,
        opened=np.tile(i%7==0,len(cells)),ordered=3,unordered=2,joint_pairs=2,
        same=True,swapped=False,different=False,geometry_gap=0,objective_gap=0,gained=0,lost=0,changed_domains=0))
    data['joint_domains'] = data.domains*data.joint
    data['ordering_gap'] = data.domains-data.joint_domains
    return roster,cells,*analysis.summaries(data,roster)


def test_tiny_panel_and_paired_comparisons_keep_group_weights(monkeypatch):
    methods = ['X'+str(k) for k in range(50)]
    roster,cells,tiny,summary,levels = synthetic_panel(methods)
    assert len(summary)==200 and summary.domains.eq(784).all()
    assert summary.tiny_tied.eq(388).all() and summary.geometry_gap.eq(0).all()
    comparisons = [(a,m,methods[-1],'specified') for a in 'LMHN' for m in methods[:6]]
    panel,error = analysis.compare(tiny,roster,comparisons)
    assert error<3.e-12 and len(panel)==72 and panel.paired_groups.eq(212).all()
    base = {k:dict(gated_actual=.02,false_open=.04) for k in cells}
    tests = {(a,m,c):dict(delta=summary.at[(a,m),'coverage']-summary.at[(a,c),'coverage'],
             gated_actual=0,false_open=0,fixed_support='False',gated_support='False') for a,m,c,_ in comparisons}
    old = {(a,m):dict(n_controls=1,control=c,fixed_passed='False',gated_passed='False') for a,m,c,_ in comparisons}
    monkeypatch.setattr(analysis,'original_check',lambda s:(base,tests,old))
    effects,decisions = analysis.decisions(summary,levels,panel,comparisons)
    assert len(effects)==len(decisions)==24 and not decisions.fixed_before.any()
    assert (effects.outer_low==-1).all() and (effects.outer_high==1).all()
    np.testing.assert_allclose(effects.delta,effects.observed*.9,atol=1.e-12,rtol=0)


def test_peak_appendix_has_a_fixed_pair_roster_and_independent_checks(monkeypatch,tmp_path):
    from additional.export import human
    from signalops.provenance import sha,write
    from ties import peak,recheck
    methods = [*peak.BASE,*peak.METHODS]+['X'+str(k) for k in range(48)]
    roster,_,tiny,summary,levels = synthetic_panel(methods)
    parent = tmp_path/'parent'
    parent.mkdir()
    monkeypatch.setattr(peak,'PUBLIC',parent)
    monkeypatch.setattr(recheck,'RESULTS',tmp_path)
    monkeypatch.setattr(recheck,'REPO',tmp_path.parent)
    pins = {k:'synthetic' for k in peak.REUSED}
    for d in (parent,tmp_path):
        write(d/'sources.json',pins)
    keep = summary.loc[summary.index.get_level_values('method').isin([*peak.BASE,*peak.METHODS])]
    parent_rows = []
    for (a,m),row in keep.iterrows():
        channel,_,rule = m.partition('_')
        parent_rows.append(dict(arm=a,method=channel,rule=(rule or 'Raw')+'_G',tiny_ties=int(row.tiny_tied),
            coverage=row.coverage,miss=row.miss,gated_coverage=row.gated_coverage))
    human(pd.DataFrame(parent_rows),parent/'main.csv')
    controls = []
    for a,m,c,_ in peak.PAIRS:
        detector = m.split('_')[0]
        controls.append(dict(arm=a,method=detector,rule='Peak_G',control='Raw_G' if c==detector else 'Mean_G',
            delta=summary.at[(a,m),'coverage']-summary.at[(a,c),'coverage'],unique_gain=0,unique_loss=0,
            fixed_support=False,gated_support=False))
    human(pd.DataFrame(controls),parent/'contrasts.csv')
    src = dict(published={f.name:sha(f) for f in parent.iterdir()})
    panel,error = peak.evaluate(tiny,summary,levels,roster)
    assert error<3.e-12
    for name,frame in panel.items():
        human(frame,tmp_path/(name+'.csv'))
    human(summary.drop(list(peak.METHODS),level='method').reset_index(),tmp_path/'main.csv')
    def audit(pairs):
        recheck.appendix(tmp_path,dict(peak=pairs),parent,src)
    audit(peak.PAIRS)
    with pytest.raises(AssertionError):
        audit([*peak.PAIRS[:-1],peak.PAIRS[0]])
    for col in ('ci_low','outer_high','change_groups'):
        changed = panel['peak_effects'].copy()
        changed.at[0,col] += 1
        human(changed,tmp_path/'peak_effects.csv')
        with pytest.raises(AssertionError):
            audit(peak.PAIRS)
