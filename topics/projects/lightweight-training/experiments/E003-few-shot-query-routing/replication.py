"""Audit repeat measurements on the same workpieces. Never treat repeats as new samples."""
import argparse
from pathlib import Path

import design
import quality as q
import robustness as rb
from engine import check, read, write, digest


ENDPOINTS=('visible_joint','normal_fpr','invisible_fpr','visible_recall','visible_type','visible_loc',
           'visible_type_without_none','visible_loc_without_none','threshold_visible_recall',
           'threshold_normal_fpr','threshold_invisible_fpr')


def view(roots):
    """Resolve arm names before loading any predictions, detecting mistakes between groups."""
    specs={}
    for root in map(Path,roots):
        cfg=read(root/'config.json')
        check(read(root/'dispatch.json')['passed'],'unfinished source')
        for job in cfg['spec']['jobs']:
            check(job['module']=='study' and job['action']=='evaluate','not a quality job')
            for item in job['arms']:
                name=item['name']
                check(name not in specs,f'repeated arm {name}')
                specs[name]=item
    return specs


def disjoint(specs, names):
    count=max(max([1]+[ord(r)-64 for r in specs[name]['which']]) for name in names)
    check(count in (1,2,4),'support prefix')
    return f'disjoint_{count}'


def repeat_rows(report,specs):
    for pair in report['pairs']:
        a,b=pair['base'],pair['other']
        scopes=['all']
        if report['by']=='support':
            scopes.append(disjoint(specs,(a,b)))
        for scope in scopes:
            joint=pair['metrics']['visible_joint'][scope]
            row=dict(base=a,other=b,scope=scope,visible=joint['original']['n'],
                     normal=pair['metrics']['normal_fpr'][scope]['original']['n'],
                     invisible=pair['metrics']['invisible_fpr'][scope]['original']['n'],
                     gained_both=joint['gained_both'],lost_both=joint['lost_both'])
            for endpoint in ENDPOINTS:
                metric=pair['metrics'][endpoint][scope]
                for field in ('original','repeat','interaction'):
                    row[field+'_'+endpoint]=metric[field]['net'] if metric[field]['n'] else None
                    if endpoint=='visible_joint':
                        for bound in ('lo','hi'):
                            row[field+'_'+bound]=metric[field]['ci95'][bound]
            yield row


def seed_rows(report):
    for pair,values in report['pairs'].items():
        a,b=pair.split(' -> ')
        for endpoint in ENDPOINTS:
            row=dict(base=a,other=b,metric=endpoint)
            for label,data in values[endpoint].items():
                for seed,count in zip(report['training_seeds'],data['counts'],strict=True):
                    row[f'{label}_{seed}']=count
                row[f'{label}_mean']=data['mean']
                row[f'{label}_min'],row[f'{label}_max']=data['range']
            yield row


def run(out,groups,by,*,pairs=None,names=None,draws=2000,interactions=None):
    check(by in ('support','options','batch','seeds'),'unknown repeat')
    check(len(groups)==(3 if by=='seeds' else 2),'missing condition')
    common=set.intersection(*(set(view(roots)) for roots in groups))
    want=set(names) if names is not None else common
    check(want and want<=common,'inconsistent repeat arm sets')
    if pairs is None:
        pairs=design.main_design(want)['pairs']
    check(pairs and all(a in want and b in want for a,b in pairs),'no matched contrasts')
    if interactions:
        allowed=set(map(tuple,pairs))
        for a,b,c,d in interactions.values():
            check(len({a,b,c,d})==4 and {(a,b),(c,d),(a,c),(b,d)}<=allowed,'unsigned interaction side')
    panels=[q.collect(roots,want) for roots in groups]
    checks=[]
    if 'k16.transfer_t3_r2_centered' in want:
        import transfer_cue
        checks=[transfer_cue.direction_checks(p) for p in panels]
    data=(rb.seeds(panels,pairs,draws=draws) if by=='seeds' else
          rb.repeat(*panels,pairs,by=by,draws=draws))
    out=Path(out)
    out.mkdir(exist_ok=False,parents=True)
    code=(__file__,rb.__file__,q.__file__,q.stats.__file__,design.__file__)
    if checks:
        code+=(transfer_cue.__file__,transfer_cue.position_audit.__file__)
        q.csv_table(out/'position.csv',(dict(r,condition=i) for i,rows in enumerate(checks) for r in rows))
    if interactions:
        import repeated_interactions as ri
        ri.write_table(panels,interactions,by,out,draws=draws)
        code+=(ri.__file__,)
    q.gzwrite(out/'repeated.json.gz',data)
    if by=='seeds':
        q.csv_table(out/'seeds.csv',seed_rows(data))
        q.csv_table(out/'seed-overlap.csv',data['overlap'])
    else:
        q.csv_table(out/'effects.csv',repeat_rows(data,panels[0].specs))
        q.csv_table(out/'agreement.csv',(
            dict(arm=name,n=result['n'],changed_selection=result['changed_selection'],**result['consistent'])
            for name,result in data['arms'].items()))
    for i,p in enumerate(panels):
        table=q.compact(p,p.result(draws=0))
        q.csv_table(out/f'condition-{i}.csv',(table[name] for name in sorted(table)))
    write(out/'receipt.json',dict(split=data['split'],by=by,n=192,sources=data['sources'],
        arms=sorted(want),pairs=pairs,draws=draws,seed=42,
        roots=[list(map(str,roots)) for roots in groups],
        interactions=interactions or {},analysis={p.name:digest(p) for p in map(Path,code)},
        outputs={p.name:digest(p) for p in sorted(out.glob('*')) if p.is_file()}))
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('by',choices=['support','options','batch','seeds'])
    parser.add_argument('--condition',nargs='+',action='append',required=True,type=Path)
    parser.add_argument('--design',type=Path,help='exact arm names and pairs, optional')
    args=parser.parse_args()
    result=run(args.out,args.condition,args.by,**(read(args.design) if args.design else {}))
    print(result['split'],args.by,len(result['pairs']),'paired comparisons')
