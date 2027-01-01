"""Select compact, independently traceable result tables from the complete development analysis."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from hashlib import sha256
import shutil


def read(path):
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:
        return json.load(f)


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()


def table(path,rows):
    rows=list(rows)
    if not rows:
        return
    with path.open('x',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def interaction(rows):
    for name,group in rows.items():
        for metric in ('visible_joint','visible_recall','visible_type','visible_loc','normal_fpr','invisible_fpr'):
            d=group['metrics'][metric]
            yield dict(name=name,metric=metric,**dict(zip(('a','b','c','d'),group['arms'],strict=True)),
                       n=d['n'],b_minus_a=d['first'],d_minus_c=d['second'],difference=d['interaction'],
                       ci_lo=d['ci95']['lo'],ci_hi=d['ci95']['hi'])


def coverage(data):
    for name,s in data['arms'].items():
        for size,m in s['coverage'].items():
            hit=m['covered_images']
            yield dict(arm=name,k=s['k'],size=size,n=hit['n'],covered=hit['numerator'],
                       main_hit=m['covered_main_quadrant_images']['numerator'],
                       mean_pixel=m['pixel_recall']['mean_per_image'],mean_cell=m['cell_recall']['mean_per_image'],
                       pixel_pooled=m['pixel_recall']['pooled']['rate'],
                       **{f'boundary_{v}':r['rate'] for v,r in s['boundary_slots'].items()})


def mechanisms(data):
    for p in data['pairs']:
        counts=Counter()
        for row in p['cases']:
            if row['visibility']!='visible':
                continue
            x,y=(all(q['correct'] for q in row[s+'_answers'].values()) for s in ('before','after'))
            for state in ('visible','tiny' if row['tiny'] else 'larger'):
                counts[state,row['coverage_transition'],x,y]+=1
        for state in ('visible','tiny','larger'):
            for transition in ('00','01','10','11'):
                n,r,l,k=[counts[state,transition,x,y] for x in (0,1) for y in (0,1)]
                yield dict(base=p['base'],other=p['other'],stratum=state,covered_before=transition[0],
                           covered_after=transition[1],n=n+r+l+k,both_wrong=n,rescued=r,lost=l,retained=k)


def semantic(report):
    for pair in report['contrasts']:
        for field,rows in pair['semantic_transitions']['by_visibility']['visible']['fields'].items():
            counts={(r['before'],r['after']):r['n'] for r in rows}
            get=lambda a,b:counts.get((a,b),0)
            yield dict(base=pair['base'],other=pair['other'],field=field,n=sum(counts.values()),
                negative_to_right=get('negative','specific_correct'),
                negative_to_wrong=get('negative','specific_wrong'),
                wrong_to_right=get('specific_wrong','specific_correct'),
                right_to_negative=get('specific_correct','negative'),
                right_to_wrong=get('specific_correct','specific_wrong'),
                wrong_to_negative=get('specific_wrong','negative'),
                changed_invalid=sum(v for (a,b),v in counts.items() if a!=b and 'invalid' in (a,b)))


def selected_strata(report,focus):
    for pair in report['contrasts']:
        if (pair['base'],pair['other']) not in focus:
            continue
        for key in ('by_camera','by_product','by_defect','by_mask_size','by_selection'):
            groups=pair[key] if key!='by_selection' else pair[key]['scopes']
            for val,d in groups.items():
                c=d['visible_joint']
                yield dict(base=pair['base'],other=pair['other'],group=key,value=val,n=c['n'],
                      rescued=c['rescued'],lost=c['lost'],retained=c['retained'],
                      base_count=c['initial_positive'],net=c['increased']-c['decreased'],
                      lo=c['ci95']['lo'],hi=c['ci95']['hi'],
                      normal=d['normal_fpr']['n'],delta_normal=d['normal_fpr']['increased']-d['normal_fpr']['decreased'],
                      invisible=d['invisible_fpr']['n'],delta_invisible=d['invisible_fpr']['increased']-d['invisible_fpr']['decreased'])


def export(source,dest,*,focus=()):
    source,dest=Path(source),Path(dest)
    meta=read(source/'receipt.json')
    for path,sha in meta['outputs'].items():
        if digest(source/path)!=sha:
            raise ValueError('changed analysis '+path)
    dest.mkdir(parents=True,exist_ok=False)
    for fn in ('arms.csv','pairs.csv'):
        if (source/fn).exists():
            shutil.copyfile(source/fn,dest/fn)
    table(dest/'interactions.csv',interaction(read(source/'interactions.json')))
    table(dest/'controls.csv',read(source/'controls.json'))
    if (source/'coverage.json.gz').exists():
        data=read(source/'coverage.json.gz')
        table(dest/'coverage.csv',coverage(data))
        table(dest/'transitions.csv',mechanisms(data))
        del data
    report=read(source/'paired.json.gz')
    table(dest/'answers.csv',semantic(report))
    table(dest/'strata.csv',selected_strata(report,set(map(tuple,focus))))
    run_ids=sorted({Path(x['path']).parents[1].name for x in meta['sources']})
    if not all((Path(__file__).parent/'results/runs'/(run+'.json')).exists() for run in run_ids):
        print('Parent registration pending',run_ids)
    summary=dict(source=str(source),receipt=digest(source/'receipt.json'),run_ids=run_ids,
                 split=meta['split'],support_seed=meta['seed'],option_permutation=meta['reorder'],batch=meta.get('batch',3),
                 n=meta['n'],arms=len(meta['arms']),pairs=len(report['contrasts']),focus=focus,
                 bootstrap=report['bootstrap'],thresholds=report['threshold_source'],code=digest(Path(__file__)),
                 outputs={x.name:digest(x) for x in sorted(dest.iterdir()) if x.is_file()})
    (dest/'source.json').write_text(json.dumps(summary,sort_keys=True,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--focus',type=Path)
    args=parser.parse_args()
    export(args.source,args.destination,focus=read(args.focus) if args.focus else [])
