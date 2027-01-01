"""Freeze a named dev1 roster, its paired control settings and empirical thresholds before dev2."""
import argparse
import re
from pathlib import Path

import analysis_record
import engine as e
import matrix as m
import quality
from gpu_guard import check, gate
from dispatch import confirmation_code


def comparisons(item):
    """Every planned endpoint must be compared, with all four directed sides of each interaction."""
    names=set(item['arms'])
    plan=item.get('design',{})
    check(set(plan)=={'pairs','groups','controls','coverage'} and plan['pairs'],'missing comparison plan')
    def directed(rows):
        check(all(len(edge)==2 and len(set(edge))==2 and set(edge)<=names for edge in rows),
              'missing or invalid endpoint')
        edges=set(map(tuple,rows))
        check(len(edges)==len(rows),'duplicate directed pair')
        return edges
    edges=directed(plan['pairs'])
    check({arm for pair in edges for arm in pair}==names,'orphan configuration')
    for subset in ('controls','coverage'):
        check(directed(plan[subset])<=edges,'missing diagnostic pair')
    check(directed(item.get('factor_pairs',[]))<=edges,'unmatched factor decomposition')
    check(isinstance(plan['groups'],dict),'named interactions')
    for label,group in plan['groups'].items():
        check(label and len(group)==len(set(group))==4 and set(group)<=names,'missing interaction endpoint')
        a,b,c,d=group
        check({(a,b),(c,d),(a,c),(b,d)}<=edges,'missing interaction side or reversed direction')
    return plan


def roster(doc):
    """Names may repeat across conditions but never within one condition."""
    items=doc['conditions']
    check(items and doc['decision'].strip() and len({x['tag'] for x in items})==len(items),'missing or duplicate condition')
    for item in items:
        check(re.fullmatch('[a-z][a-z0-9_-]*',item['tag']) and item['decision'].strip(),'invalid condition')
        check(item['arms'] and len(set(item['arms']))==len(item['arms']),'duplicate or missing method')
        check(len(set(item['attempts']))==len(item['attempts'])>0 and all(re.fullmatch(
            r'[0-9]{8}T[0-9]{6}Z-gpu41-[a-f0-9]{32}/attempt-[0-9]+', a) for a in item['attempts']),
            'non-local or duplicate parent')
        check(item['support_seed'] in (42,2027) and type(item['reorder']) is bool and item['batch'] in (1,3)
              and item['model_seed'] in (42,43,44),'condition fields')
        comparisons(item)
    if 'deployment_pairs' in doc:
        wanted = doc['deployment_pairs']
        edges = {(p['base'],p['other']) for p in wanted}
        plans = {i['tag']:set(map(tuple,i['design']['pairs'])) for i in items}
        check(len(edges)==len(wanted)>0 and all(p['family'].strip() for p in wanted)
              and all(a.split('.')[0]==b.split('.')[0] for a,b in edges)
              and all(edges<=plans.get(t,set()) for t in ('main','support','options','s43','s44')),
              'incomplete deployment review design')
    return items


def groups(arms, limit):
    """Balance independent single-device runs while preserving the exact arm set."""
    check(arms and type(limit) is int and 1<=limit<=32, 'shard size')
    count=(len(arms)+limit-1)//limit
    items=sorted(arms,key=lambda a:(-a['k'],a['name']))
    parts=[items[i::count] for i in range(count)]
    check(sum(map(len,parts))==len({a['name'] for a in arms}) and max(map(len,parts))<=limit,
          'missing or duplicate arm')
    return parts


def resolve(item):
    roots=[e.ROOT/'runs'/a for a in item['attempts']]
    for root in roots:
        jobs=e.read(root/'config.json')['spec']['jobs']
        check(all(x['module']=='study' and x['action']=='evaluate' and x['split']=='dev1' for x in jobs),
              'only dev1 quality runs may define a cohort')
    panel=quality.collect(roots,set(item['arms']))
    check((panel.split,panel.seed,panel.reorder,panel.batch)==('dev1',item['support_seed'],item['reorder'],item['batch']),
          'support, split, order or batch drift')
    check(all(a['model'].get('seed',42)==item['model_seed'] for a in panel.specs.values()), 'mixed training seeds')
    parents,_,_=analysis_record.check_sources(e.ROOT,panel.sources,'dev1',require_registered=True)
    check(set(parents)=={r.parent.name for r in roots},'unnecessary or missing dev1 source')
    for group in item['design']['groups'].values():
        check(len({panel.specs[name]['k'] for name in group})==1,'interaction across budgets')
    return panel


def lock(path, out):
    """Only inspect dev1. An incomplete collection of conditions cannot resolve any jobs."""
    plan=e.read(path)
    conditions=roster(plan)
    out=out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    e.write(out/'selection.json',plan)
    entries={}
    for item in conditions:
        gate()
        tag=item['tag']
        panel=resolve(item)
        frozen=out/(tag+'.json')
        quality.freeze(panel,item['arms'],frozen,plan['decision']+' '+item['decision'])
        data=e.read(frozen)
        check(data['arms']==[panel.specs[n] for n in item['arms']] and set(data['thresholds'])==set(item['arms']),
              'incomplete freeze')
        entries[tag]=dict(sha256=e.digest(frozen),arms=len(item['arms']))
        print(tag,len(item['arms']),'frozen',flush=True)
    e.write(out/'index.json',dict(conditions=entries,selection=e.digest(out/'selection.json'),
            code=confirmation_code()))


def inspect(out):
    index=e.read(out/'index.json')
    check(index.get('code')==confirmation_code(),'changed confirmation code')
    path=out/'selection.json'
    check(e.digest(path)==index['selection'],'changed selection')
    conditions=roster(e.read(path))
    check(set(index['conditions'])=={item['tag'] for item in conditions}, 'unfinished condition set')
    for item in conditions:
        tag=item['tag']
        frozen=out/(tag+'.json')
        check(index['conditions'][tag]==dict(sha256=e.digest(frozen),arms=len(item['arms'])),'lock drift')
        data=e.read(frozen)
        check([a['name'] for a in data['arms']]==item['arms'] and set(data['thresholds'])==set(item['arms'])
              and all(item[k]==data[k] for k in ('support_seed','reorder','batch')), 'missing or changed condition')
    return conditions


def specs(out,prefix,limit):
    out=out.resolve()
    check(re.fullmatch('[a-z][a-z0-9_-]*',prefix),'name for spec files')
    stamp=e.digest(out/'index.json')
    items=inspect(out)
    outputs={}
    for item in items:
        gate()
        tag=item['tag']
        frozen=out/(tag+'.json')
        parts=groups(e.read(frozen)['arms'],limit)
        parents=[s.split('/')[0] for s in item['attempts']]
        outputs[tag]=[]
        for i,part in enumerate(parts,1):
            name=f'{prefix}-{tag}-{i:02d}'
            doc=m.quality_spec(f'Locked dev2 {tag} {i}/{len(parts)}',item['decision'],part,1,split='dev2',
                               seed=item['support_seed'],reorder=item['reorder'],batch=item['batch'],freeze=frozen)
            doc.update(confirmation=dict(index=str(out/'index.json'),sha256=stamp,tag=tag))
            if i==1:
                analysis_record.locked_thresholds(e.ROOT,doc['jobs'][0],parents)
            written=m.save_spec(name,doc)
            outputs[tag].append(dict(spec=name,sha256=e.digest(written),arms=[a['name'] for a in part]))
    check(e.digest(out/'index.json')==stamp,'changed index')
    e.write(out/'specs.json',dict(index=stamp,groups=outputs))


def report(lock_root,tag,attempts,destination):
    """Score only a complete locked condition, using its signed contrasts without regenerating them."""
    selection,=[item for item in inspect(lock_root) if item['tag']==tag]
    stamp=e.digest(lock_root/'index.json')
    for att in attempts:
        spec=e.read(Path(att)/'config.json')['spec']
        check(spec['confirmation']==dict(index=str((lock_root/'index.json').resolve()),sha256=stamp,tag=tag),
              'wrong confirmation experiment')
    panel=quality.collect(attempts)
    check((panel.split,panel.seed,panel.reorder,panel.batch)==
          ('dev2',selection['support_seed'],selection['reorder'],selection['batch']),'condition mismatch')
    fixed=e.read(lock_root/(tag+'.json'))
    check(panel.specs=={a['name']:a for a in fixed['arms']} and panel.thresholds==fixed['thresholds'],
          'incomplete or mismatched condition')
    return quality.report(panel,destination,**comparisons(selection))


def mirror(root, tag, destination):
    """Rescore exactly the registered dev1 observations selected for the frozen comparison."""
    items={r['tag']:r for r in inspect(root)}
    check(tag in items, 'unrecognized mirror condition')
    item=items[tag]
    fixed=e.read(root/(tag+'.json'))
    gate()
    panel=resolve(item)
    check(panel.specs=={a['name']:a for a in fixed['arms']} and panel.sources==fixed['sources'],
          'mirror source or model drift')
    check(panel.result(draws=0)['thresholds']==fixed['thresholds'],'mirror threshold drift')
    gate()
    table=quality.report(panel,destination,**comparisons(item))
    check(e.read(destination/'thresholds.json')==fixed['thresholds'],'scored threshold drift')
    return table


def repeat_design(items,by):
    """Use the entire subordinate comparison graph, including only shared prespecified contrasts."""
    check(by in ('support','options','batch','seeds') and len(items)==(3 if by=='seeds' else 2),
          'repeat axis or group count')
    key=lambda r: (r['support_seed'],r['reorder'],r['batch'],r['model_seed'])
    anchor=(42,False,3,42)
    targets=dict(support=[(2027,False,3,42)],options=[(42,True,3,42)],batch=[(42,False,1,42)],
                 seeds=[(42,False,3,43),(42,False,3,44)])
    check([key(r) for r in items]==[anchor]+targets[by],'unexpected conditions or order')
    plans=[comparisons(r) for r in items]
    edges=[set(map(tuple,p['pairs'])) for p in plans]
    check(edges[1]<=edges[0] and edges[-1]==edges[1],'unmatched repeat comparison')
    groups=plans[1]['groups']
    check(plans[-1]['groups']==groups and all(plans[0]['groups'].get(k)==v for k,v in groups.items()),
          'unmatched repeat interaction')
    return dict(names=sorted(items[1]['arms']),pairs=plans[1]['pairs'],interactions=groups)


def repeat(root,by,conditions,destination,*,split='dev2'):
    """Reopen one split's reports to compare exactly one sensitivity axis."""
    check(split in ('dev1','dev2'),'invalid repetition split')
    import replication
    lock={i['tag']:i for i in inspect(root)}
    items=[lock[tag] for tag,_ in conditions]
    design=repeat_design(items,by)
    groups=[]
    stamp=e.digest(root/'index.json')
    for item,(_,receipt) in zip(items,conditions,strict=True):
        gate()
        tag=item['tag']
        fixed=e.read(root/(tag+'.json'))
        doc,comparisons0=analysis_record.receipt_inputs(Path(receipt),split)
        check(comparisons0==item['design'] and doc['arms']=={a['name']:a for a in fixed['arms']}
              and all(doc[k]==fixed[key] for k,key in (('seed','support_seed'),('reorder','reorder'),('batch','batch'))),
              'repeat differs from signed design')
        for filename,sha in doc['outputs'].items():
            check(e.digest(Path(receipt).parent/filename)==sha,'changed source report')
        check(e.read(Path(receipt).parent/'thresholds.json')==fixed['thresholds'],'changed source thresholds')
        attempts=list(dict.fromkeys(Path(src['path']).parent for src in doc['sources']))
        if split=='dev1':
            check(doc['sources']==fixed['sources'], 'wrong mirror evidence')
            analysis_record.check_sources(e.ROOT,doc['sources'],split,require_registered=True)
        else:
            for att in attempts:
                spec=e.read(att/'config.json')['spec']
                check(spec['confirmation']==dict(index=str(root.resolve()/'index.json'),sha256=stamp,tag=tag)
                      and (Path(__file__).parent/'results'/'runs'/(att.parent.name+'.json')).is_file(),
                      'unregistered or wrong confirmation group')
        groups.append(attempts)
    gate()
    return replication.run(destination,groups,by,**design)


def cache_spec(out, name, workers=1):
    """Read only files for the previously assembled dev2 panel. No QA or selector fitting."""
    inspect(out)
    check(1<=workers<=8,'workers')
    files=sorted(set(f for seed in (42,2027) for f in e.file_names('dev2',seed,True)))
    jobs=[dict(module='full',action='cache',splits=['dev2'],rank=i,workers=workers) for i in range(workers)]
    return m.save_spec(name,dict(label='Locked dev2 vision features',jobs=jobs,files=files,reserve_gib=12,
             confirmation=dict(index=str(out.resolve()/'index.json'),sha256=e.digest(out/'index.json')),
             hypothesis='Cache all fixed query and bank features. No answer generation or updates.'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--lock',type=Path)
    mode.add_argument('--quality-prefix')
    mode.add_argument('--cache-name')
    mode.add_argument('--score-tag')
    mode.add_argument('--mirror-tag')
    mode.add_argument('--mirror-repeat',choices=('support','options','batch','seeds'))
    mode.add_argument('--repeat',choices=('support','options','batch','seeds'))
    p.add_argument('--attempt',action='append',type=Path)
    p.add_argument('--condition',action='append',nargs=2,metavar=('TAG','RECEIPT'))
    p.add_argument('--destination',type=Path)
    p.add_argument('--limit',type=int,default=20)
    a=p.parse_args()
    gate()
    if a.lock:
        lock(a.lock,a.out)
    elif a.quality_prefix:
        specs(a.out,a.quality_prefix,a.limit)
    elif a.mirror_tag:
        check(a.destination and not a.attempt and not a.condition,'--mirror-tag needs only --destination')
        table=mirror(a.out,a.mirror_tag,a.destination)
        print('dev1',a.mirror_tag,len(table),'arms')
    elif a.score_tag:
        check(a.attempt and a.destination and not a.condition,'--score-tag needs --destination and --attempt')
        table=report(a.out,a.score_tag,a.attempt,a.destination)
        print(a.score_tag,len(table),'arms')
    elif a.repeat or a.mirror_repeat:
        check(a.condition and a.destination and not a.attempt,'repetition needs --destination and --condition')
        by=a.repeat or a.mirror_repeat
        split='dev1' if a.mirror_repeat else 'dev2'
        doc=repeat(a.out,by,a.condition,a.destination,split=split)
        print(split,by,len(doc['pairs']),'contrasts')
    else:
        cache_spec(a.out,a.cache_name)
