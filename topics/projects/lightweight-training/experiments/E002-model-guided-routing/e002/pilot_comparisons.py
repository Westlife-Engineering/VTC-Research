"""Recompute paired gains/losses and label-aware diagnostics, without another model call."""
from collections import defaultdict
from statistics import mean, median
import json

from .cohort import Sample
from .features import ALL_ARMS
from .runlog import write_json
from .scoring import binary_reading, outcome, rank_of_truth
from .summarize import load, write_csv
from .overlays import cases


def main():
    s=Sample()
    dest=s.run/'summary'
    rule=json.loads((s.run/'acceptance'/'parse-rule.json').read_text())['primary']
    records, questions=load(s,rule)
    base=[r for r in records if r['variant']=='base']
    table=defaultdict(dict)
    for r in base:
        q=questions[r['question_id']]
        result=outcome(q,r['answer'],rule)
        r.update(result)
        table[r['arm']][r['question_id']]=r
    refs=['q16-global','div','full-576','qwen','ad-self']
    comparisons=[]
    for a in ALL_ARMS:
        rows=list(table[a].values())
        visible=[r for r in rows if r['role']=='visible']
        normal=[r for r in rows if r['role']=='normal']
        bins=[r for r in rows if r['kind']=='binary']
        V=[r for r in visible if r['kind']=='binary']
        N=[r for r in normal if r['kind']=='binary']
        T=[r for r in visible if r['kind']=='type']
        L=[r for r in visible if r['kind']=='location']
        okT={r['view_id'] for r in T if r['correct']}
        okL={r['view_id'] for r in L if r['correct']}
        def tops(group):
            return sum(rank_of_truth(r['scores'],questions[r['question_id']])['rank']==1 for r in group)
        def diff(group,ref):
            A=table[ref]
            return (sum(r['correct'] and not A[r['question_id']]['correct'] for r in group),
                    sum(not r['correct'] and A[r['question_id']]['correct'] for r in group))
        def total(group):
            return sum(r['correct'] for r in group)
        def pairs(group):
            return {r['pair_id']:r for r in group}
        pos,neg=pairs(V),pairs(N)
        record=dict(arm=a,fp=sum(r['false_alarm'] for r in N),hit=total(V),type_visible=total(T),loc_visible=total(L),
                    joint_visible=len(okT&okL),normal_choices=total([r for r in normal if r['kind']!='binary']),
                    type_force=tops(T),loc_force=tops(L),binary_correct=total(bins),all_correct=total(rows),
                    invalid_choices=sum(not r['valid'] for r in rows if r['kind']!='binary'),
                    paired_both=sum(pos[k]['correct'] and neg[k]['correct'] for k in pos),
                    paired_inverted=sum(pos[k]['miss'] and neg[k]['false_alarm'] for k in pos),
                    paired_positive_gap=sum(pos[k]['margin']>neg[k]['margin'] for k in pos),
                    median_paired_gap=round(median(pos[k]['margin']-neg[k]['margin'] for k in pos),4),
                    auc=round(mean(float(x['margin']>y['margin'])+.5*(x['margin']==y['margin']) for x in V for y in N),4))
        for read in ('strict','period','first-token'):
            parsed=[binary_reading(r['answer'],read) for r in bins]
            record[read+'_invalid']=parsed.count(None)
            record[read+'_different']=sum(p!=r['parsed'] for p,r in zip(parsed,bins))
        if a not in ('ad-paired','ad-self','qwen','full-576'):
            for kind,group in [('bin',V),('type',T),('loc',L)]:
                hits=[]
                for r in group:
                    coverage=s.items[r['view_id']]['coverage']
                    if isinstance(coverage[0],list): coverage=sum(coverage,[])
                    hits.append(sum(coverage[c] for c in r['selection']['query_cells'])/sum(coverage))
                record[kind+'_any']=sum(h>0 for h in hits)
                record[kind+'_mean_recall']=round(mean(hits),4)
        for ref in refs:
            record[ref+'_semantic_changes']=sum(r['parsed']!=table[ref][r['question_id']]['parsed'] for r in rows)
            for group,subset in [('all',rows),('normal',N),('visible',V),('typ',T),('loc',L)]:
                w,l=diff(subset,ref)
                record[ref+'_'+group+'_rescue']=w
                record[ref+'_'+group+'_loss']=l
        comparisons.append(record)
    write_csv(dest/'pilot_comparisons.csv',comparisons)
    for a,v in cases(base,rule).items():
        item=next(c for c in comparisons if c['arm']==a)
        for name,idx in [('lost','loss'),('rescued','rescue')]:
            assert len(v[name])==sum(item['q16-global_'+role+'_'+idx] for role in ('normal','visible'))
    change=[]
    for a,ref in [('ad-paired','ad-self'),('ad-paired','qwen'),('full-576','qwen'),('ad-compare','q16-global'),
                   ('ad-attn','q16-global'),('ad16','q16-global')]:
        for kind in ['binary','type','location']:
            for role in ['normal','visible']:
                paired=[(r,table[ref][q]) for q,r in table[a].items() if r['kind']==kind and r['role']==role]
                change.append(dict(arm=a,ref=ref,kind=kind,role=role,n=len(paired),
                                 answers_changed=sum(r['parsed']!=o['parsed'] for r,o in paired),
                                 rescued=sum(r['correct'] and not o['correct'] for r,o in paired),
                                 lost=sum(o['correct'] and not r['correct'] for r,o in paired),
                                 median_abs_margin_delta=round(median(abs(r['margin']-o['margin']) for r,o in paired),5)))
    write_csv(dest/'paired_checks.csv',change)
    print('verified comparisons:',len(comparisons),len(change))


if __name__=='__main__':
    main()

