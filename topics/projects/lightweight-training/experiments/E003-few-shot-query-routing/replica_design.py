"""Generate matched seed and sensitivity variants from exact first-pass recipe entries."""
import re

import matrix as m
from engine import check


def main_replications(fits,seed):
    """Same prefix, supports and prompt order. Each adapter comes from its own fixed Full parent."""
    check(seed in (43,44),'repeat seed')
    keys=[]
    for k in m.BUDGETS:
        for head,inputs in [('p2',('coords','constant','shuffled')),
                            ('p3',('coords_dynamic','coords','shuffled_dynamic')),
                            ('p4',('coords_dynamic','coords','global'))]:
            if k==16 and head!='p2':
                continue
            keys.append([f't2-k{k}-{head}_{kind}-s42' for kind in inputs])
        for mode in ('wide','r2'):
            keys.append([f't3-k{k}-{mode}_{h}-s42' for h in ('p0','p2','p2_constant','p2_shuffled')])
    return matched(fits,keys,seed,'Predefined continuation and transferred coordinates')


def matched(fits,keys,seed,label):
    check(seed in (43,44),'reinitialize only from an independent Full checkpoint')
    new=fits[f't1-s{seed}']
    anchor=fits['t1-s42']
    used=set()
    lanes=[]
    for names in keys:
        lane=[]
        for name in names:
            check(name not in used,'duplicate fit')
            used.add(name)
            source=fits[name]
            original=source['spec']
            check(name.endswith('-s42') and original['seed']==42 and original['name']==name and
                  original['type'] in ('t2','t3') and original['parent']==anchor['path'] and
                  original['parent_sha256']==anchor['final']['sha256'] and source['final']['step']==96,
                  'wrong parent for matched continuation')
            fresh=dict(original,name=name[:-2]+str(seed),seed=seed,parent=new['path'],
                       parent_sha256=new['final']['sha256'])
            check(fresh['name'] not in fits,'already trained')
            lane.append(fresh)
        check(lane and not (any(s.get('head')=='p4' for s in lane) and
              any(s.get('head')!='p4' for s in lane)),'separate rotary training')
        lanes.append(lane)
    return m.training_spec(label+f', adapter seed {seed}',
        'Repeat from an independent T1 while preserving exposure, supports, schedule and head controls.',lanes)


def select(specs,include):
    """Take the same frozen arm specifications without substituting a checkpoint."""
    arms=[]
    for name in sorted(specs):
        if re.fullmatch(include,name):
            arms.append(specs[name])
    check(arms and len(arms)==len({a['name'] for a in arms}),'inconsistent scope')
    return arms


def sensitivity(arms,condition,n,*,split='dev1',freeze=None):
    controls={'support':dict(seed=2027),'options':dict(reorder=True),'batch':dict(batch=1)}
    return m.quality_spec('Recheck '+condition,
        'Hold checkpoint and queried workpieces fixed while changing exactly one evaluation condition.',
        arms,n,split=split,freeze=freeze,**controls[condition])


def split_workers(spec,tag):
    n=len(spec['jobs'])
    for j,job in enumerate(spec['jobs'],1):
        m.save_spec(f'{tag}l{j}',dict(spec,jobs=[job],label=spec['label']+f' {j}/{n}'))
