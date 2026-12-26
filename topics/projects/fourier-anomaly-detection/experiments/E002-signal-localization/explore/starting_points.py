"""Post-hoc hypotheses from the existing P2b development tables, before new operators."""
from __future__ import annotations
import numpy as np
import pandas as pd

from signalops.provenance import ROOT, ARMS, read, checked, digest, sha, write
from expansion.prepare import BASE

DIGESTS = {
    'images.pkl':'4189083e6c1954567f0772a0fb671aff481ade3c11bfc6cbba26460a6a194188',
    'regions.pkl':'a9fc80edfe2d72cc18f9e1b5553f212d768e8005fd019519802efbcbd840ca41',
    'roster.csv':'408182cbd78c67895f235128154cac3985e5a464de53f8e46a2b640144e31cfe',
    'registration.csv':'0e1349fe34042fdb2cec3e2e71c5208e4c707fe24accde4493e9fb237e30da6e',
    'q15.csv':'d0d230ceb1815954188bec1a854f0958e8660912d502d3c6bf3b585ec8f41be9',
}
KEYS = ['db','category','group']
PAIRS = [
    ('Q11','Q11_original'),('Q11','Q12'),('Q11','Q02'),('Q11','Q06'),('Q11','Q18'),
    ('Q11','Q19'),('Q11','Q20'),('Q11','Q22'),('Q02','Q19'),('Q06','Q19'),
    ('Q19','Q20'),('Q19','Q22'),('Q20','Q22'),('Q08','Q08_b1'),
    ('R04','Q06'),('R04','R04_zero'),('R04','R04_total'),('R04','R06'),
    ('Q15','Q15_b1'),('Q15','Q15_b2'),('Q15','Q15_b3')]


def mean(x):
    return x.groupby(level=['db','category']).mean().groupby(level='db').mean().mean()


def overlap(a,b):
    assert a.index.equals(b.index) and a.side.equals(b.side)
    v = np.zeros(len(a))
    for i in '12':
        for j in '12':
            dx = (a['x'+i]-b['x'+j]).abs()
            dy = (a['y'+i]-b['y'+j]).abs()
            v += ((a.side-dx).clip(lower=0)*(a.side-dy).clip(lower=0)).to_numpy()
    result = v/(2*a.side**2)
    assert result.between(0,1).all()
    return result


def main():
    folder = BASE/'stages/P2b/scored'
    out = ROOT/'stages/observations'
    out.mkdir(parents=True,exist_ok=True)
    for name,fp in DIGESTS.items():
        checked(folder/name,fp)
    roster = pd.read_csv(folder/'roster.csv').set_index('uid',verify_integrity=True)
    tiny = roster[roster.kind.eq('tiny')]
    assert len(roster)==926 and len(tiny)==388 and tiny.group.nunique()==212 and tiny.regions.sum()==784
    def fixed(table):
        return table.loc[table.area.eq(10)&table.hot.eq(1)].copy()
    images = fixed(pd.read_pickle(folder/'images.pkl'))
    regions = fixed(pd.read_pickle(folder/'regions.pkl'))
    registration = pd.read_csv(folder/'registration.csv')
    q15 = pd.read_csv(folder/'q15.csv')
    assert set(images.uid)==set(roster.index)
    result,tails,refs,bounds = [],[],[],[]
    for arm in ARMS:
        x = images[images.arm.eq(arm)]
        active = x[x.ref.eq('main')]
        subs = {m:t.set_index('uid').sort_index() for m,t in active.groupby('method')}
        select = regions.loc[regions.arm.eq(arm)&regions.ref.eq('main')&regions.uid.isin(tiny.index)]
        mat = select.pivot(index=['uid','component'],columns='method',values='ge50')
        def per_image(v):
            return v.groupby(level='uid').mean().to_frame('value').join(tiny[KEYS]).groupby(KEYS).value.mean()
        for lhs,rhs in PAIRS:
            a,b = subs[lhs],subs[rhs]
            win = overlap(a,b)
            hit = mat[lhs].eq(1)
            ref = mat[rhs].eq(1)
            assert mat[[lhs,rhs]].notna().all().all() and len(hit)==784
            scores = a.coverage.sub(b.coverage).loc[tiny.index].to_frame('d').join(tiny[KEYS])
            groups = scores.groupby(KEYS).d.mean()
            loo = groups[groups.index.get_level_values('category')!='vial']
            entry = dict(arm=arm,method=lhs,control=rhs,images=len(a),tiny_images=len(tiny),tiny_groups=len(groups),
                         roi=len(hit),overlap=mean(win.to_frame('w').join(roster[KEYS]).groupby(KEYS).w.mean()),
                         same_windows=int(win.eq(1).sum()),delta=mean(groups),without_vial=mean(loo),
                         increased=int((groups>1e-12).sum()),decreased=int((groups< -1e-12).sum()))
            for key,flag in [('only_left',hit&~ref),('only_right',ref&~hit),('both',hit&ref),('neither',~hit&~ref)]:
                entry[key] = int(flag.sum())
                entry[key+'_weighted'] = mean(per_image(flag))
            assert abs(entry['delta']-entry['only_left_weighted']+entry['only_right_weighted'])<1e-10
            result.append(entry)
            for (db,c),v in groups.groupby(level=['db','category']):
                tails.append(dict(arm=arm,method=lhs,control=rhs,db=db,category=c,groups=len(v),
                                  delta=v.mean(),increased=int((v>1e-12).sum()),decreased=int((v< -1e-12).sum())))
        sub = q15[q15.width.eq(32)&q15.arm.eq(arm)&q15.ref.eq('main')]
        assert len(sub)==len(roster)
        matrix = mat[[f'Q15_b{k}' for k in (1,2,3)]]
        # Any single-band method preserves the same two windows for the selected band.
        roi_upper = per_image(matrix.max(axis=1))
        frame_upper = matrix.groupby(level='uid').mean().max(axis=1).to_frame('v').join(tiny[KEYS]).groupby(KEYS).v.mean()
        assert mean(frame_upper)<=mean(roi_upper)+1e-12
        bounds.append(dict(arm=arm,n=len(sub),b1=int(sub.rarest_band.eq(1).sum()),
                        b2=int(sub.rarest_band.eq(2).sum()),b3=int(sub.rarest_band.eq(3).sum()),
                        fixed_window_oracle_per_roi=mean(roi_upper),fixed_window_oracle_per_image=mean(frame_upper),
                        neither_but_phot=mean(per_image((matrix.max(axis=1)==0)&mat.Q11.eq(1)))))
        selected = x[x.method.eq('R04')&x.ref.isin(['main','ref2','ref3'])&x.uid.isin(tiny.index)]
        z = selected.pivot(index='uid',columns='ref',values='coverage').join(tiny[KEYS])
        cmp = z.groupby(KEYS)[['main','ref2','ref3']].mean()
        changed = (cmp.max(axis=1)-cmp.min(axis=1))>1e-12
        r = registration.loc[registration.arm.eq(arm)&registration.ref.isin(['main','ref2','ref3'])&
                             registration.uid.isin(tiny.index)].copy()
        assert len(r)==3*len(tiny)
        r['moved'] = r.dx.ne(0)|r.dy.ne(0)
        moved = r.join(tiny[KEYS],on='uid').groupby(KEYS).moved.any().reindex(changed.index)
        assert moved.notna().all()
        refs.append(dict(arm=arm,tiny_groups=len(changed),changed=int(changed.sum()),
                         all_zero=int((~moved).sum()),changed_even_if_zero=int((changed&~moved).sum())))
    macro_path = checked(folder.parent/'tables/macro_metrics.csv',
        '31a3cff9f7f0918eb46a74508274a5101e3707694fa2069ceed6cde3b848e08c')
    macro = pd.read_csv(macro_path,float_precision='round_trip')
    control = macro[macro.db.eq('equal-db')&macro.hot.eq(1)&macro.area.eq(10)&macro.ref.eq('main')]
    lookup = control.set_index(['arm','method'],verify_integrity=True).coverage
    for row in result:
        for name,single in [('method','only_left_weighted'),('control','only_right_weighted')]:
            delta = row[single]+row['both_weighted']-lookup[row['arm'],row[name]]
            assert abs(delta)<1e-12,(row[name],delta)
    for name,rows in [('overlap',result),('classes',tails),('bounds',bounds),('reference',refs)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    write(out/'parents.json',dict(run=BASE.name,source=sha(__file__),inputs=DIGESTS,
          outputs={p.name:sha(p) for p in out.glob('*.csv')},stage='P2b',descriptive_only=True,
          macro_check=sha(macro_path),verified_identities=len(result)*2))
    print(pd.DataFrame(bounds).to_string(index=False))
    print(pd.DataFrame(refs).to_string(index=False))


if __name__=='__main__':
    main()
