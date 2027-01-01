"""Offline dev1 field assignment for a specialist trajectory or components of one P5 head."""
import argparse
from pathlib import Path

from analysis_record import check_sources
import engine as e
from gpu_guard import gate
import quality as q


def names(k,route):
    return tuple(f'k{k}.{stage}_{route}_ab' for stage in ('t4','t4c','early_vis','late_vis'))


def splice(records, first, second, name):
    """Preserve every answer and logit. Change only the route label used by the paired scorer."""
    a,b=records[first],records[second]
    e.check(a.keys()==b.keys() and a,'different questions')
    result={}
    for qid in a:
        e.check(all(a[qid][key]==b[qid][key] for key in
                    ('question_id','field','prompt_sha256','option_order','target','view_id','support_view_ids','kq'))
                and a[qid]['field'] in e.SINGLES,'different prompt or layout')
        item=(a if a[qid]['field']=='vis' else b)[qid]
        result[qid]=dict(item,route=name)
    return result


def coupled(early,late):
    """Bind labels to the two predetermined endpoints of the same training run."""
    settings=('k','mode','which','position')
    e.check(all(early.get(k)==late.get(k) for k in settings)
            and early['k']==16 and early['mode']=='wide' and early['which']=='AB'
            and early.get('position','p0')=='p0'
            and not any(s.get('controls') or s.get('router_head') for s in (early,late)),
            'not the prespecified Wide K16 deployment')
    x,y=[s['model'] for s in (early,late)]
    e.check(set(x)==set(y)=={'seed','weights'} and x['seed']==y['seed']
            and x['weights']['step']==384 and y['weights']['step']==96,'endpoint types')
    a,b=[Path(t['weights']['path']).parent for t in (x,y)]
    src,=[s for s in e.read(b.parent/'resolved.json')['job']['runs'] if s['name']==b.name]
    e.check(src['type']=='t4c' and src['parent']==str(a) and src['parent_sha256']==x['weights']['sha256']
            and (src['mode'],src['which'],src['k'],src['seed'])==('wide','AB',16,y['seed']),
            'changed continuation lineage')
    return dict(early,name=names(16,'wide')[2],model=dict(x,details=y))


def validate_live(item):
    model=item['model']
    visit=dict(item,model={k:v for k,v in model.items() if k!='details'})
    detail=dict(item,model=model['details'])
    e.check(coupled(visit,detail)==item,'invalid two-endpoint configuration')
    return detail


def check_parent(panel,k,route):
    early,late,*_=names(k,route)
    specs=[panel.specs[n] for n in (early,late)]
    for s in specs:
        e.check(s['k']==k and s['mode']==route and s['which']=='AB' and s.get('position','p0')=='p0'
                and not s['model'].get('head') and not s.get('controls'),'wrong deployment')
    x,y=[s['model']['weights'] for s in specs]
    a,b=[Path(t['path']).parent for t in (x,y)]
    src,=[s for s in e.read(b.parent/'resolved.json')['job']['runs'] if s['name']==b.name]
    e.check(x['step']==384 and y['step']==96 and src['type']=='t4c' and src['parent']==str(a)
            and src['parent_sha256']==x['sha256'] and src['k']==k and src['mode']==route
            and src['which']=='AB' and specs[0]['model']['seed']==specs[1]['model']['seed']==src['seed'],
            'different training trajectory')
    e.check(all(e.digest(t['path'])==t['sha256'] for t in (x,y)),'checkpoint drift')
    for gid,ref in panel.layout[early].items():
        alt=panel.layout[late][gid]
        e.check(all(ref[key]==alt[key] for key in ('idx','raw','score_sha','llm_support_ids',
                'router_support_ids','view_id','a_sha256')),'different routing or evidence')
    return src['seed']


def verify_coupled(panel):
    """Validate the actual mixed forward against its two original endpoints."""
    early,late,tag,_ = names(16,'wide')
    e.check(coupled(panel.specs[early],panel.specs[late])==panel.specs[tag],'different mixed weights')
    reference=splice(panel.pred,early,late,tag)
    rows=panel.rows
    e.check(reference.keys()==panel.pred[tag].keys(),'different mixed questions')
    changes={f:dict(questions=0,candidate_changed=0,max_logit_delta=0.,changed=0) for f in e.SINGLES}
    for r in rows:
        g=r['group_id']
        x,y,z=[panel.layout[n][g] for n in (early,late,tag)]
        e.check(z['detail_adapted']==y['adapted'] and z['adapted']==x['adapted']
                and all(x[k]==y[k]==z[k] for k in ('raw','a_sha256','idx','score_sha','grid_coords')),
                'mixed embedding mismatch')
        for f in e.SINGLES:
            qid=r['questions'][f]['question_id']
            a,b=reference[qid],panel.pred[tag][qid]
            # Early specialist workers stored the visibility input digest on the layout.
            packed=a.get('input_sha256',x['input_sha256'] if f=='vis' else None)
            e.check(packed is not None and packed==b['input_sha256'] and
                    all(a[k]==b[k] for k in ('positions','prompt_sha256','option_order','spans')),
                    'different packed question')
            values=changes[f]
            values['questions']+=1
            values['candidate_changed']+=int(a['logits']!=b['logits'])
            values['max_logit_delta']=max(values['max_logit_delta'],
                max(abs(i-j) for i,j in zip(a['logits'],b['logits'],strict=True)))
            values['changed']+=int(a['first_id']!=b['first_id'])
    return changes


def peak_names(k,route):
    stem=f'k{k}.t2_{route}_p5_peak'
    return stem,stem+'_centered',stem+'_full_vis',stem+'_centered_vis',f'k{k}.{route}_ab'


def check_peak(panel,k,route):
    a,b,_,_,ref=peak_names(k,route)
    spec=panel.specs[a]
    model=spec['model']
    e.check(k==16 and route in ('wide','r2') and spec.get('mode')==route and spec.get('which')=='AB'
            and spec['k']==k and not spec.get('controls') and model.get('head')=='p5'
            and model.get('input_mode')=='peak' and model['weights']['step']==96
            and panel.specs[b]==dict(spec,name=b,controls={'output_mode':'centered'}),'P5 treatment')
    weights=model['weights']
    parent=panel.specs[ref]['model']['weights']
    fit=Path(weights['path']).parent
    run,=[r for r in e.read(fit.parent/'resolved.json')['job']['runs'] if r['name']==fit.name]
    e.check(run['type']=='t2' and run['seed']==model['seed']==panel.specs[ref]['model']['seed']
            and run['k']==16 and run['mode']=='wide' and run['which']=='AB'
            and run['parent_sha256']==parent['sha256']
            and all(e.digest(w['path'])==w['sha256'] for w in (weights,parent)),'different P5 source')
    for gid,x in panel.layout[a].items():
        for other in (b,ref):
            y=panel.layout[other][gid]
            e.check(all(x[key]==y[key] for key in ('idx','raw','score_sha','llm_support_ids',
                    'router_support_ids','view_id','a_sha256','adapted')),'different P5 evidence')
    return model['seed']


def run(out,attempts,*,peak=False):
    gate()
    cells=[(k,r) for k in ((16,) if peak else (16,64)) for r in ('wide','r2')]
    groups=[(peak_names if peak else names)(*cell) for cell in cells]
    required={name for g in groups for name in (*g[:2],*g[4:])}
    e.check(all(j['split']=='dev1' for root in attempts for j in
              e.read(root/'config.json')['spec']['jobs']),'dev1 only')
    panel=q.collect(attempts,required)
    e.check(panel.split=='dev1' and panel.batch==3,'unexpected condition')
    check_sources(e.ROOT,panel.sources,'dev1',require_registered=True)
    seeds={(check_peak if peak else check_parent)(panel,k,r) for k,r in cells}
    e.check(len(seeds)==1,'mixed model seeds')
    pairs=[]
    origins={}
    for a,b,c,d,*baseline in groups:
        if baseline:
            pairs.extend((baseline[0],tag) for tag in (a,b,c,d))
        for first,second,tag in ((a,b,c),(b,a,d)):
            panel.pred[tag]=splice(panel.pred,first,second,tag)
            # The scorer uses only the original selection and budget for strata.
            panel.layout[tag]=panel.layout[first]
            panel.specs[tag]=dict(panel.specs[first],name=tag)
            origins[tag]=dict(vis=first,type=second,loc=second)
        pairs.extend(((a,b),(a,c),(b,c),(a,d),(b,d)))
    gate()
    result=panel.result(pairs)
    arms=q.compact(panel,result)
    for arm,fields in origins.items():
        for k in ('visible_recall','normal_fpr','invisible_fpr','threshold_visible_recall','threshold','auroc'):
            e.check(arms[arm][k]==arms[fields['vis']][k],'inconsistent visibility')
        for k in ('type','loc'):
            e.check(arms[arm]['visible_'+k]==arms[fields[k]]['visible_'+k],'inconsistent answer')
    out.mkdir(parents=True,exist_ok=False)
    q.csv_table(out/'arms.csv',[arms[n] for n in sorted(arms)])
    q.csv_table(out/'pairs.csv',q.pair_table(result))
    q.gzwrite(out/'paired.json.gz',result)
    e.write(out/'receipt.json',dict(split=panel.split,support_seed=panel.seed,seed=seeds.pop(),
        reorder=panel.reorder,batch=panel.batch,sources=panel.sources,draws=2000,pairs=pairs,
        definitions={'offline_only':True,'origins':origins,'bootstrap_seed':42,'unit':'product'},
        code={p.name:e.digest(p) for p in map(Path,(__file__,q.__file__,q.stats.__file__))},
        outputs={p.name:e.digest(p) for p in out.iterdir()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('attempts',type=Path,nargs='+')
    parser.add_argument('--peak',action='store_true',help='Compare raw and centered T2 P5 by question')
    args=parser.parse_args()
    run(args.output,args.attempts,peak=args.peak)
