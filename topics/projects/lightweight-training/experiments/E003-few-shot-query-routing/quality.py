"""CPU-only replay of a complete E003 panel and creation of explicit dev2 locks."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path

import engine as e
import formal_stats as stats
from lt.score import bootstrap, interval
from engine import check, read, digest, write, SINGLES
import numpy as np


@dataclass
class Panel:
    split: str
    seed: int
    reorder: bool
    rows: list
    specs: dict = field(default_factory=dict)
    pred: dict = field(default_factory=dict)
    layout: dict = field(default_factory=dict)
    thresholds: dict = field(default_factory=dict)
    sources: list = field(default_factory=list)
    batch: int = 3

    def selections(self):
        return {name:{g:d['idx'] for g,d in items.items()} for name,items in self.layout.items()
                if self.specs[name]['mode'] != 'pool'}

    def result(self, pairs=(), *, draws=2000):
        return stats.score(self.rows, self.pred, pairs, selections=self.selections(), draws=draws,
                           thresholds=self.thresholds if self.split=='dev2' else None)


def _condition(job):
    return job['split'], job['support_seed'], job['reorder']


def verify_grid(item,spec):
    """Reconstruct the selected inspection coordinates independently of LM packing."""
    idx=np.asarray(item['idx'])
    actual=np.asarray(item['grid_coords'])
    check(actual.shape==(3,len(idx)) and np.isfinite(actual).all() and np.ptp(actual[0])==0,'temporal grid')
    mode=spec.get('position','p0')
    expected=np.stack([idx//16,idx%16])
    if mode in ('scale','scale_shuffle'):
        expected=np.floor(.75*(expected-7.5)+8)
    if spec['model'].get('head')=='p4':
        offsets=np.asarray(item['offsets']).T
        check(offsets.shape==expected.shape and np.max(np.abs(offsets))<=2,'offset bound')
        expected=expected+offsets
    actual=actual[1:]-actual[0,0]
    if mode=='scale_shuffle':
        check(sorted(map(tuple,actual.T))==sorted(map(tuple,expected.T)) and
              (actual!=expected).any(axis=0).all(),'coordinate multiset or fixed point')
    else:
        check(np.allclose(expected,actual,rtol=0,atol=1e-5),'inspection spatial grid')


def _load_job(panel, job, path, names, shared):
    split,seed,reorder = _condition(job)
    check(job['module']=='study' and (panel.split,panel.seed,panel.reorder)==(split,seed,reorder),
          'mixing split, support or question order')
    check(read(path/'dispatch.json')['accepted'],f'unaccepted worker {path}')
    done = read(path/'done.json')
    check(panel.batch in (1,3) and panel.batch==job.get('batch',3)==done.get('batch',3) and
          f'B{panel.batch}:' in job['decoder'], 'different quality batch size')
    expected = {a['name']:a for a in job['arms']}
    check(len(expected)==len(job['arms'])==done['n_arms'] and
          done['questions']==len(expected)*len(panel.rows)*3 and done['layouts']*3==done['questions'],
          'worker completeness')
    chosen = set(expected) if names is None else names.intersection(expected)
    if not chosen:
        return
    check(chosen.isdisjoint(panel.specs),f'duplicate arms {chosen.intersection(panel.specs)}')
    manifest = path/'rotated-main.jsonl' if reorder else e.MAN/e.file_names(split,seed,
              any('D' in a['which'] for a in expected.values()))[1]
    check(Path(done['manifest'])==manifest, 'wrong worker manifest')
    rows,questions,_ = e.score_io.load_manifest(manifest,SINGLES,[],shot=1)
    check(rows==[{k:v for k,v in r.items() if k!='refs'} for r in panel.rows], 'panel mismatch')
    by_id = {r['group_id']:r for r in panel.rows}
    actual = read(path/'arms.json')
    check([a['name'] for a in actual]==list(expected), 'worker arm order')
    if split=='dev2':
        check(digest(job['freeze'])==job['freeze_hash'],'changed dev1 lock')
        frozen = read(job['freeze'])
        check(frozen['support_seed']==seed and frozen['reorder']==reorder
              and frozen.get('batch',3)==panel.batch,'wrong frozen condition')
    for a in actual:
        name = a['name']
        if name not in chosen:
            continue
        spec = expected[name]
        check(all(a[key]==spec[key] for key in ('name','k','mode','which')) and
              a['position']==spec.get('position','p0') and a['weight']==spec.get('weight',.25) and
              a['controls']==spec.get('controls',{}) and a['head']==spec['model'].get('head'),
              f'wrong resolved condition: {name}')
        if not spec['model'].get('native'):
            model=spec['model']
            check(('composite' in model)==('adapter_from' in model),'incomplete transferred branch')
            check(a['model']==model.get('composite',model['weights']['weights']), f'wrong model: {name}')
        if 'details' in spec['model']:
            from endpoint_fields import validate_live
            detail=validate_live(spec)
            check(a.get('detail_weights')==detail['model']['weights']['weights'],'detail model mismatch')
        else:
            check('detail_weights' not in a,'unexpected detail model')
        if 'router_head' in spec:
            check(a['route_head']==spec['router_head']['weights'],f'wrong router head: {name}')
        if split=='dev2':
            check(spec in frozen['arms'], 'unfrozen arm')
            panel.thresholds[name]=frozen['thresholds'][name]
        panel.specs[name],panel.layout[name] = spec,{}
    predictions = e.score_io.load_predictions([path/'pred.jsonl'],questions,[])
    check(list(predictions)==[('E003',name) for name in expected],'missing prediction arm')
    for (_,name),pred in predictions.items():
        check(list(pred)==list(questions), 'question order or ID drift')
        if name in chosen:
            panel.pred[name]=pred
    with gzip.open(path/'layouts.jsonl.gz','rt') as f:
        for line in f:
            item=json.loads(line)
            name,gid=item['arm'],item['group_id']
            check(name in expected and gid in by_id,'unknown layout')
            if name not in chosen:
                continue
            spec = expected[name]
            row = by_id[gid]
            ids = [row['refs'][ord(c)-65][1] for c in spec['which']]
            llm = row['support_view_ids']
            idx = item['idx']
            check(gid not in panel.layout[name] and item['layout_id']==f'{len(panel.layout[name])}-{name}' and
                  item['view_id']==row['view_id'] and item['router_support_ids']==ids and
                  item['llm_support_ids']==llm and item['shot']==len(set(ids+llm)) and
                  len(idx)==spec['k'] and sorted(set(idx))==idx and 0<=idx[0]<=idx[-1]<256,
                  f'wrong reference or selection {name}/{gid}')
            for field_name in SINGLES:
                p=panel.pred[name][row['questions'][field_name]['question_id']]
                if 'input_sha256' in p:
                    check(len(p['input_sha256'])==64 and (field_name!='vis' or
                          p['input_sha256']==item['input_sha256']), 'unmatched prompt input')
                check(p['layout_id']==item['layout_id'] and p['kq']==spec['k'] and
                      [end-start for start,end in p['spans']]==[16,spec['k']], 'two slots')
            key=(gid, spec['k'], spec['mode'], spec['which'], spec.get('weight',.25),
                 spec.get('router_head',{}).get('sha256'))
            if 'a_sha256' in item:
                check(shared.setdefault(('llm_A',gid),item['a_sha256'])==item['a_sha256'],
                      'different A tensor for the same workpiece')
                verify_grid(item,spec)
            snapshot=(idx,item['raw'],item['score_sha'])
            check(shared.setdefault(key,snapshot)==snapshot,'routing drift between models')
            check(('detail_adapted' in item)==('details' in spec['model']),'missing or unexpected detail adapter')
            if 'detail_adapted' in item:
                check(len(item['detail_adapted'])==64 and item['detail_adapted']!=item['adapted'],
                      'detail adapter not applied')
            if spec['model'].get('head')=='p5':
                import torch
                from position_extra import P5
                scores=torch.tensor(item['scores'],dtype=torch.float32)
                direction=P5(spec['model']['input_mode']).select(torch.tensor(idx),scores,e.seed_for(row))
                check(e.tensor_hash(scores)==item['score_sha'] and int(direction)==item['hint_direction']
                      and 0<=item['hint_rel']<=.100001, 'unverified direction cue')
            if spec['model'].get('head') not in ('p2','p3','p5') or spec.get('controls',{}).get('output_mode')=='zero':
                check(item['final']==item['adapted'],'unexpected feature write')
            if spec['model'].get('native'):
                check(item['raw']==item['adapted'],'unexpected native adapter')
            item.pop('scores',None)
            panel.layout[name][gid]=item
    for name in chosen:
        check(list(panel.layout[name])==list(by_id),'missing/unsorted layouts')
    files = ['pred.jsonl','layouts.jsonl.gz','resolved.json','done.json','arms.json','scores.json']
    panel.sources.append(dict(path=str(path),files={fn:digest(path/fn) for fn in files},
                              arms=sorted(chosen),config=digest(path.parent/'config.json')))


def collect(roots, names=None):
    panel,shared=None,{}
    if names is not None:
        names = set(names)
    for root in map(Path,roots):
        config=read(root/'config.json')
        check(read(root/'dispatch.json')['passed'],f'not accepted {root}')
        check(digest(root/'source.json')==config['source_sha'],'source inventory')
        for filename,sha in config['manifests'].items():
            check(digest(e.MAN/filename)==sha, 'manifest drift')
        for rank,job in enumerate(config['spec']['jobs']):
            path=root/f'worker-{rank}'
            resolved=read(path/'resolved.json')
            check(resolved['parent_config']==digest(root/'config.json') and resolved['job']==job,'job mismatch')
            if panel is None:
                split,seed,reorder=_condition(job)
                check(split in ('dev1','dev2') and seed in (42,2027), 'invalid split or seed')
                rows=e.panel(split,seed,True)
                if reorder:
                    from study import rotate_options
                    for r in rows:
                        rotate_options(r)
                check(Counter(r['visibility'] for r in rows)==dict(visible=96,normal=48,invisible=48),
                      'strata')
                panel=Panel(split,seed,reorder,rows,batch=job.get('batch',3))
            _load_job(panel,job,path,names,shared)
    check(panel and panel.pred and (names is None or names==set(panel.pred)), 'empty or incomplete input')
    return panel


def freeze(panel, names, path, decision):
    """Always re-score the corresponding dev1 rows; never accept manually typed thresholds."""
    from matrix import freeze_arms
    check(panel.split=='dev1' and decision.strip(), 'dev1 decision required')
    result=panel.result(draws=0)
    freeze_arms([panel.specs[a] for a in names],path,decision,sources=panel.sources,
                thresholds={a:result['thresholds'][a] for a in names},seed=panel.seed,reorder=panel.reorder,batch=panel.batch)


def interactions(panel, groups, thresholds, draws=2000):
    """For (A,B,C,D) return (D-C)-(B-A), paired within each workpiece."""
    rows=panel.rows
    products=np.asarray([r['category'] for r in rows])
    states=np.asarray([r['visibility'] for r in rows])
    ids=np.asarray([r['group_id'] for r in rows])
    arr={}
    for label,names in groups.items():
        check(len(set(names))==4 and len({panel.specs[n]['k'] for n in names})==1, 'factorial design')
        for name in names:
            if name not in arr:
                arr[name]=stats._observations(rows,panel.pred[name],panel.specs[name]['k'],
                                             states=='normal',ids,thresholds[name])[0].metrics
    output={}
    for label,names in groups.items():
        measures={}
        for metric,state in stats._METRICS.items():
            ix=(states==state) if state else np.ones(len(rows),dtype=bool)
            a,b,c,d=[arr[n][metric][ix].astype(int) for n in names]
            delta=(d-c)-(b-a)
            reps=bootstrap(delta[:,None],products[ix],draws,42)
            measures[metric]=dict(n=len(delta),first=int((b-a).sum()),second=int((d-c).sum()),
                                  interaction=int(delta.sum()),rate=float(delta.mean()),
                                  ci95=interval(None if reps is None else reps[:,0]))
        output[label]=dict(arms=list(names),metrics=measures)
    return output


def stability(panel, a, b):
    """A numerical control may change logits despite an unchanged selected input."""
    left,right=panel.pred[a],panel.pred[b]
    changes=[max(abs(x-y) for x,y in zip(p['logits'],right[q]['logits'],strict=True)) for q,p in left.items()]
    la,lb=panel.layout[a],panel.layout[b]
    return dict(n=len(left),first_flips=sum(p['first_id']!=right[q]['first_id'] for q,p in left.items()),
                position_hash_changes=sum(p['positions']!=right[q]['positions'] for q,p in left.items()),
                max_candidate_diff=max(changes),mean_max_candidate_diff=float(np.mean(changes)),
                layouts=len(la),**{key+'_changes':sum(d[key]!=lb[g][key] for g,d in la.items())
                                   for key in ('idx','raw','adapted','final','input_sha256','logits_sha256')})


def compact(panel, result):
    records={}
    for name,info in result['arms'].items():
        d=info['overall']
        spec=panel.specs[name]
        layouts=list(panel.layout[name].values())
        hints=[l['hint_rel'] for l in layouts if l.get('hint_rel') is not None]
        offsets=[abs(v) for l in layouts if 'offsets' in l for pair in l['offsets'] for v in pair]
        collision=[l['collisions']['duplicate_fraction'] for l in layouts if 'collisions' in l]
        record=dict(arm=name,k=info['k'],shot=layouts[0]['shot'],
                    **{k:v['numerator'] for k,v in d.items() if 'numerator' in v},
                    auroc=d['visible_vs_normal_auroc']['value'],threshold=result['thresholds'][name]['value'],
                    norm_ratio=float(np.mean(hints)) if hints else None,
                    mean_abs_offset=float(np.mean(offsets)) if offsets else None,
                    collision_fraction=float(np.mean(collision)) if collision else None)
        records[name]=record
    for name,r in records.items():
        def dominates(o):
            x=(o['visible_joint'],-o['normal_fpr'],-o['invisible_fpr'])
            y=(r['visible_joint'],-r['normal_fpr'],-r['invisible_fpr'])
            return r['k']==o['k'] and x!=y and all(a>=b for a,b in zip(x,y))
        r['panel_nondominated']=int(not any(dominates(o) for o in records.values()))
    return records


def csv_table(path,rows):
    rows=list(rows)
    if rows:
        with Path(path).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def gzwrite(path,obj):
    with Path(path).open('xb') as f, gzip.GzipFile(fileobj=f,mode='wb',mtime=0,compresslevel=2) as g:
        g.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())


def pair_table(result):
    for c in result['contrasts']:
        d=c['overall']
        v=d['visible_joint']
        yield dict(base=c['base'],other=c['other'],n=v['n'],before=v['initial_positive'],
                   retained=v['retained'],rescued=v['rescued'],lost=v['lost'],net=v['rescued']-v['lost'],
                   ci_lo=v['ci95']['lo'],ci_hi=v['ci95']['hi'],
                   **{k:d[k]['increased']-d[k]['decreased'] for k in
                       ('visible_recall','visible_type','visible_loc','visible_type_without_none',
                        'visible_loc_without_none','normal_fpr','invisible_fpr')},
                   changed=c['by_selection'].get('changed'))


def report(panel, out, *, pairs=(), groups=None, controls=(), coverage=()):
    out=Path(out)
    result=panel.result(pairs)
    interactions_out=interactions(panel,groups or {},result['thresholds'])
    audit=[dict(base=a,other=b,**stability(panel,a,b)) for a,b in controls]
    out.mkdir(parents=True,exist_ok=False)
    table=compact(panel,result)
    csv_table(out/'arms.csv',table.values())
    csv_table(out/'pairs.csv',pair_table(result))
    write(out/'thresholds.json',result['thresholds'])
    write(out/'controls.json',audit)
    write(out/'interactions.json',interactions_out)
    gzwrite(out/'paired.json.gz',result)
    if coverage:
        import diagnostics
        selection=panel.selections()
        active={n for pair in coverage for n in pair}
        summary=diagnostics.summarize(panel.rows,{n:selection[n] for n in sorted(active)},coverage,
                                      {n:panel.pred[n] for n in sorted(active)},e.MAN/(panel.split+'-masks.jsonl'))
        gzwrite(out/'coverage.json.gz',summary)
    write(out/'receipt.json',dict(split=panel.split,seed=panel.seed,reorder=panel.reorder,batch=panel.batch,sources=panel.sources,
          arms=panel.specs,n=len(panel.rows),contrasts=pairs,groups=groups,controls=controls,coverage=coverage,
          analysis={p.name:digest(p) for p in map(Path,(__file__,stats.__file__,'diagnostics.py'))},
          outputs={file.name:digest(file) for file in sorted(out.glob('*')) if file.is_file()}))
    return table


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('attempts',nargs='+',type=Path)
    parser.add_argument('--design',type=Path)
    args=parser.parse_args()
    design=read(args.design) if args.design else {}
    data=collect(args.attempts,design.pop('names',None))
    table=report(data,args.out,**design)
    print(data.split,len(table),'arms, verified',args.out)
