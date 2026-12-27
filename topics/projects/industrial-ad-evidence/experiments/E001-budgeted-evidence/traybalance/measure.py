"""Score paired changes on 11 tray groups. Treat ties separately from strict wins."""
from statistics import mean, median
from collections import Counter
from traybalance.design import TASKS, KINDS


def response(record, tokens):
    answer = record['answer']
    swap = record['swap']
    a,b = answer['scores']
    token, = answer['tokens']
    guess = None if token not in tokens else (tokens.index(token)==swap)
    return guess,(a-b)*(1-2*swap)


def measure(group, scores):
    """scores indexed by (kind, task, visual order, option order) -> (choice, contrast)."""
    result = {}
    for task in TASKS:
        for k in (KINDS if task=='move' else ['target']):
            hit = []
            for b in (0,1):
                count = group[0]['counts'][b]
                goal = dict(move=k=='target',give=count==2,take=count==0)[task]
                for swap in (0,1):
                    guess = scores[k,task,b,swap][0]
                    hit.append(guess==goal)
            tag = k if task=='move' else task
            result[tag] = sum(hit)
            result[tag+'_all'] = all(hit)
    result['decision'] = all(result[k+'_all'] for k in KINDS)
    result['directions'] = result['give_all'] and result['take_all']
    result['complete'] = result['directions'] and result['decision']

    def move(k,s):
        return mean(scores[k,'move',b,s][1] for b in (0,1))

    gaps = {}
    for k in KINDS[1:]:
        gaps[k] = [move('target',s)-move(k,s) for s in (0,1)]
    for task,x in [('give',2),('take',0)]:
        b = group[0]['counts'].index(x)
        gaps[task] = [scores['target',task,b,s][1]-scores['target',task,1-b,s][1] for s in (0,1)]
    for k,z in gaps.items():
        result[k+'_win'] = mean(z)>0
    result['both_controls'] = result['within_win'] and result['matched_win']
    result['both_directions'] = result['give_win'] and result['take_win']
    result['all_gaps'] = result['both_controls'] and result['both_directions']
    return result,gaps


def independent(group, prior, width):
    values = []
    for r in group:
        u = prior[r['query']['ticket']][width]['margins']
        (a0,a2),(b0,b2) = [u[i] for i in r['cells']]
        z02,z20 = a0+b2,a2+b0
        values.append(max(z02,z20))
    # Direction only on the known anomaly.
    u = prior[group[0]['query']['ticket']][width]['margins']
    (a0,a2),(b0,b2) = [u[i] for i in group[0]['cells']]
    delta = (a0+b2-a2-b0)*(1-group[0]['counts'][0])
    target,within,matched = values
    return dict(target=target>0,within=within<0,matched=matched<0,decision=target>0>max(within,matched),
                both_controls=target>max(within,matched),direction=delta>0,
                tie=delta==0,complete=target>0>max(within,matched) and delta>0)


def total(items):
    return {k:sum(r[k] for r in items) for k in items[0]}


def summarize(arm, cases):
    stats = []
    for key in cases[0]:
        values = [g[key] for g in cases]
        means = [mean(z) for z in values]
        stats.append(dict(arm=arm,contrast=key,groups=len(cases),wins=sum(d>0 for d in means),
            ties=means.count(0),either_code_loss=sum(min(z)<0 for z in values),
            both_codes=sum(min(z)>0 for z in values),median=median(means),avg=round(mean(means),5)))
    return stats


def change(a,b,before,after):
    for k in before[0]:
        if isinstance(before[0][k],bool):
            pairs = Counter((r[k],s[k]) for r,s in zip(before,after,strict=True))
            yield dict(base=a,arm=b,metric=k,groups=len(before),gain=pairs[False,True],
                       loss=pairs[True,False],both=pairs[True,True],neither=pairs[False,False])
