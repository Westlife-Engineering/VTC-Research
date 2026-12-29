"""Offline contrasts on the exact same questions. Each selection is a set of raster cells."""
import csv, json
from collections import Counter,defaultdict
from statistics import median,mean
from .cohort import Sample
from .summarize import write_csv, _coverage
from .scoring import binary_reading
from .runlog import write_json

def main():
    s=Sample()
    out=s.run/'summary'
    def rows(p):
        with (out/(p+'.csv')).open() as f:
            return list(csv.DictReader(f))
    def get(p):
        return [json.loads(line) for line in (s.run/'answers'/f'{p}.jsonl').open()]
    def med(values):
        return round(median(values),5)
    main=[r for r in get('main') if r['variant']=='base']
    base={(r['arm'],r['question_id']):r for r in main}
    table=defaultdict(dict)
    for r in main:
        if r['kind']=='binary':
            table[r['arm']][r['view_id']]=r
    answer=lambda r: binary_reading(r['answer'],'first-token')
    selected=lambda r: set(r['selection']['query_cells'])
    pairs=[(p['normal']['view_id'],p['visible']['view_id']) for p in s.pairs]
    assert len(pairs)==36
    summary=[]
    for a,t in table.items():
        if not next(iter(t.values()))['selection'].get('query_cells'):
            continue
        cells=[selected(t[v]) for pair in pairs for v in pair]
        common=[len(selected(t[n])&selected(t[v])) for n,v in pairs]
        first=[t[n]['selection']['order'][0]==t[v]['selection']['order'][0] for n,v in pairs]
        dose=[sum(_coverage(s.items[v])[c] for c in selected(t[v]))/sum(_coverage(s.items[v])) for n,v in pairs]
        border=lambda c: c//24 in (0,23) or c%24 in (0,23)
        pos=set(v for n,v in pairs if answer(t[v])=='Yes')
        neg=set(n for n,v in pairs if answer(t[n])=='Yes')
        g=table['q16-global']
        summary.append(dict(arm=a, pairs=len(common), paired_mean_common=round(mean(common),2),
                paired_common_top1=sum(first), distinct_top1=len({r['selection']['order'][0] for r in t.values()}),
                outer_ring_mean=round(mean(sum(map(border,c)) for c in cells),2),
                hit_any_missed=sum(f>0 and v not in pos for (_,v),f in zip(pairs,dose)),
                high_coverage=sum(f>=.8 for f in dose), high_coverage_missed=sum(f>=.8 and v not in pos for (_,v),f in zip(pairs,dose)),
                hit_with_zero=sum(f==0 and v in pos for (_,v),f in zip(pairs,dose)),
                global_misses_rescued=sum(v in pos and answer(g[v])=='No' for n,v in pairs),
                new_false_alarms=sum(n in neg and answer(g[n])=='No' for n,v in pairs)))
    write_csv(out/'pair_geometry.csv', sorted(summary,key=lambda x:x['arm']))
    stat=dict(binary_forms=dict(Counter(r['answer']['text'] for r in main if r['kind']=='binary')),
              ad_swap_raw_differences=sum(r['answer']['ids']!=base['ad-self',q]['answer']['ids'] for (arm,q),r in base.items() if arm=='ad-paired'),
              ad_swap_any_score_delta=sum(r['scores']!=base['ad-self',q]['scores'] for (arm,q),r in base.items() if arm=='ad-paired'))
    for model in ('qwen','ad'):
        d={}
        for setting in ('global_top','random'):
            vals=[float(r[k+'_outside_mean']) for r in rows('d2-swap_'+model) if r['setting']==setting for k in ('normal','visible')]
            d['d2_outside_'+setting]=median(vals)
        for setting in ('pred:top4:L15-21','joint:top4:L15-21','joint:random4:L15-21','joint:top72:L15-21','joint:all576:L15-21'):
            vals=[r for r in rows('d6-block_'+model) if r['setting']==setting]
            d[setting]=[med([abs(float(v['delta'])) for v in vals]),sum(v['changed']=='True' for v in vals)]
        vals=rows('d7-gradxact_'+model)
        d['grad_vs_attn']=[med([float(r['gradxact_vs_attention_72']) for r in vals]),med([float(r['gradxact_vs_attention_spearman']) for r in vals])]
        d['grad_match']=sum(r['target_matches_answer']=='True' for r in vals)
        d['pred_visible_binary']={r['slot']+'/'+r['band']:round(float(r['mean_mass'])/7,4) for r in rows('attention')
                                  if r['model']==model and r['kind']=='binary' and r['role']=='visible' and r['reader']=='pred' and r['slot'].startswith('qry')}
        stat[model]=d
    stat['d4_delta_changes']={}
    for tag in ['top4','random4','top72','random72','top576']:
        vals=[r for r in get('nested-ad') if r['arm']=='d4-replace' and r['setting'].endswith(':'+tag)]
        stat['d4_delta_changes'][tag]=[med([abs(r['delta']) for r in vals]),
            sum(answer(r)!=answer(base['ad-paired' if r['direction']=='p2s' else 'ad-self',r['question_id']]) for r in vals)]
    g=rows('d7-swap_qwen')
    stat['swap']=dict(U=med([float(r['match_error_U']) for r in g]),V=med([float(r['match_error_V']) for r in g]),
                      varied=sum(len({float(r['margin_'+name])>0 for name in ['A+V','A+B','U+B','U+V']})>1 for r in g))
    stat['subset_by_teacher']={}
    for label,subset in [('teacher_only',[v for n,v in pairs if answer(table['ad-paired'][v])=='Yes' and answer(table['qwen'][v])=='No']),
                         ('global_only',[v for n,v in pairs if answer(table['ad-paired'][v])=='No' and answer(table['q16-global'][v])=='Yes'])]:
        stat['subset_by_teacher'][label]=dict(n=len(subset),detected={a:sum(answer(t[v])=='Yes' for v in subset) for a,t in table.items()})
    for label,t in [('global','q16-global'),('ad','ad-paired')]:
        for size in ['tiny','larger']:
            subsets=[v for n,v in pairs if s.items[v]['area_bin']==size]
            stat[label+'_'+size]=[sum(answer(table[t][v])=='Yes' for v in subsets),len(subsets)]
    selection_arms=[a for a,t in table.items() if next(iter(t.values()))['selection'].get('query_cells')]
    for label,arms in [('all14',selection_arms),('ad7',[a for a in selection_arms if a.startswith('ad') or a.startswith('ad-')])]:
        assert len(arms)==(14 if label=='all14' else 7)
        def any_yes(v): return any(answer(table[a][v])=='Yes' for a in arms)
        stat[label]=dict(arms=len(arms),normal_ever=sum(any_yes(n) for n,v in pairs),visible_ever=sum(any_yes(v) for n,v in pairs),
                 teacher_hit_never=sum(not any_yes(v) and answer(table['ad-paired'][v])=='Yes' for n,v in pairs),
                 global_miss_rescuable=sum(any_yes(v) and answer(table['q16-global'][v])=='No' for n,v in pairs))
    stat['ad_invalid']=dict(Counter(r['answer']['text'] for r in main if r['arm']=='ad-paired' and r['kind']!='binary' and r['answer']['text'].strip() not in s.by_question[r['question_id']]['menu']))
    cases=[]
    for n,v in pairs:
        for view in (n,v):
            r=table['q16-global'][view]
            data=s.items[view]
            frac=None
            if view==v:
                c=_coverage(data)
                frac=round(sum(c[i] for i in selected(r))/sum(c),6)
            cases.append(dict(pair=r['pair_id'],product=r['product'],role=r['role'],camera=r['camera'],defect=data['defect_code'],area=data['area_bin'],
                     global_mask_recall=frac,**{a:answer(table[a][view]) for a in ['qwen','full-576','q16-global','ad-paired','ad16','ad-compare','ad-attn','q-attn']}))
    write_json(out/'diagnostics.json',stat)
    write_csv(out/'case_locator.csv',cases)
    print(json.dumps(stat))
if __name__=='__main__':
    main()

