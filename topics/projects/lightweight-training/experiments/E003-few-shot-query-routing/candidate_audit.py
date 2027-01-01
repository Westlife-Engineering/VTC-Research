"""Audit primary dev1 screening across comparable training and supervision groups."""
import argparse
from pathlib import Path

import analysis_record
import engine as e
from gpu_guard import check, gate
import quality as q


def labels(spec):
    model=spec['model']
    if model.get('native'):
        return 'T0','none','native baseline'
    path=Path(model['weights']['path']).parent
    trained,=[s for s in e.read(path.parent/'resolved.json')['job']['runs'] if s['name']==path.name]
    stage=trained['type'].upper()
    if 'details' in model:
        check(stage=='T4','not a specialist trajectory')
        stage='T4C'
    check(stage in ('T1','T2','T3','T4','T4C') and model['seed']==42,'primary training only')
    masked='router_head' in spec or trained.get('type_loss','').startswith('pool_')
    if 'adapter_from' in model:
        stage=model['recipient'].split('_')[0].upper()+' + T2 head'
    if 'cue_supervision' in trained:
        rule=trained['cue_supervision']
        check(stage=='T2' and rule in ('loc','other'),'unexpected gradient arm')
        stage+=' '+('location CE' if rule=='loc' else 'visibility + type CE')
    name=spec['name']
    reason=''
    if name.endswith(('_off','_replay','_project')) or 'r5_rank' in name:
        reason='deployment control'
    elif any(x in name for x in ('shuffle','permuted','_opposite','_random')):
        reason='broken correspondence'
    elif spec.get('controls') and spec['controls']!={'output_mode':'centered'}:
        reason='post-fit probe'
    elif spec.get('position') in ('global_shift','text_shift','shift26'):
        reason='numerical or stress control'
    elif 'loc_menu' in trained:
        reason='training order control'
    return stage,('mask' if masked else 'none'),reason


def dominates(a,b):
    def objectives(row):
        return (row['visible_joint'],-row['normal_fpr'],-row['invisible_fpr'])
    x,y=map(objectives,(a,b))
    return x!=y and all(r>=s for r,s in zip(x,y,strict=True))


def classify(rows):
    """The same checkpoint budget may have several legitimate trade-offs. Keep ties."""
    for row in rows:
        if row['exclusion']:
            row.update(frontier=None,dominated_by=None)
            continue
        peers=[r for r in rows if not r['exclusion'] and all(
            row[k]==r[k] for k in ('k','stage','extra_labels'))]
        better=sorted(r['arm'] for r in peers if dominates(r,row))
        row.update(frontier=int(not better),dominated_by=' '.join(better))
    return rows


def audit(out,roots):
    gate()
    for root in roots:
        for job in e.read(root/'config.json')['spec']['jobs']:
            check(job['action']=='evaluate' and job['split']=='dev1' and
                  job['support_seed']==42 and not job['reorder'] and job.get('batch',3)==3,
                  'primary dev1 only')
    panel=q.collect(roots)
    analysis_record.check_sources(e.ROOT,panel.sources,'dev1',require_registered=True)
    gate()
    count=q.compact(panel,panel.result(draws=0))
    rows=[]
    for name in sorted(count):
        stage,extra,exclusion=labels(panel.specs[name])
        r=dict(count[name])
        r.pop('panel_nondominated')
        rows.append(dict(**r,stage=stage,extra_labels=extra,exclusion=exclusion))
    check(len({r['arm'] for r in rows})==len(rows)>0,'empty or duplicate')
    out.mkdir(parents=True,exist_ok=False)
    q.csv_table(out/'arms.csv',classify(rows))
    e.write(out/'receipt.json',dict(split='dev1',seed=42,reorder=False,batch=3,sources=panel.sources,
          definitions=dict(peers=['k','stage','extra_labels'],maximize=['visible_joint'],
                           minimize=['normal_fpr','invisible_fpr'],ties='retain all',exclusions='diagnostic only'),
          code={f.name:e.digest(f) for f in map(Path,(__file__,q.__file__,q.stats.__file__))},
          outputs={'arms.csv':e.digest(out/'arms.csv')}))
    print(len(rows),'arms',sum(bool(r['frontier']) for r in rows),'non-dominated')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('roots',nargs='+',type=Path)
    args=parser.parse_args()
    audit(args.out,args.roots)
