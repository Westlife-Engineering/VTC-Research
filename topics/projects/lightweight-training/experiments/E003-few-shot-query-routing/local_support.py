"""Cross local versus unrestricted support search with the number of normal examples."""
import engine as e
import matrix as m

KNOWN={
    't3':{'A':'ct_wide_on_a','AB':'t3_wide_p0'},
    't4':{'A':'t4_wide_ab_on_wide_a','AB':'t4_wide_ab'},
}
SHOTS=('A','B','AB','ABCD')


def name(stage,mode,which):
    if mode=='wide' and which in KNOWN[stage]:
        return 'k16.'+KNOWN[stage][which]
    return f'k16.search_{stage}_{mode}_{which.lower()}'


def grid(stage):
    return {(mode,which):name(stage,mode,which) for mode in ('wide','global') for which in SHOTS}


def additions(specs):
    arms=[]
    for stage in KNOWN:
        source=specs[name(stage,'wide','AB')]
        a=specs[name(stage,'wide','A')]
        e.check(source['model']==a['model'] and a['which']=='A' and source['which']=='AB'
                and all(s['mode']=='wide' and s['k']==16 and s.get('position','p0')=='p0'
                        and not s.get('controls') and set(s['model'])=={'seed','weights'} for s in (a,source)),
                'changed weights or training layout')
        for (mode,which),label in grid(stage).items():
            if mode!='wide' or which not in KNOWN[stage]:
                arms.append(m.arm(16,label.split('.')[1],source['model'],mode,which,position='p0'))
    e.check(len({a['name'] for a in arms})==12,'incomplete deployment design')
    return arms


def contrasts(panel):
    pairs=[]
    groups={}
    for stage in KNOWN:
        cells=grid(stage)
        ref=panel.specs[cells['wide','AB']]
        for (mode,which),label in cells.items():
            s=panel.specs[label]
            e.check(s['model']==ref['model'] and s['k']==16 and (s['mode'],s['which'])==(mode,which)
                    and s.get('position','p0')=='p0' and not s.get('controls'),'unmatched deployment')
        for which in SHOTS:
            pairs.append((cells['wide',which],cells['global',which]))
        for a,b in (('A','B'),('A','AB'),('B','AB'),('A','ABCD'),('AB','ABCD')):
            x,y,z,w=(cells[m,r] for m in ('wide','global') for r in (a,b))
            pairs.extend(((x,y),(z,w)))
            if a!= 'A' or b not in ('B','ABCD'):
                groups[f'{stage}_{a}_{b}']=[x,y,z,w]
        for which in ('A','AB'):
            pairs.append((cells['wide',which],cells['global','ABCD']))
    e.check(len(set(pairs))==len(pairs)==32 and len(groups)==6,'search controls')
    return dict(pairs=pairs,controls=[],coverage=pairs,groups=groups)
