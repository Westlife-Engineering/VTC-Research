"""RD01b. A strict positive-vs-negative gap gives an open interval of correct thresholds."""
from statistics import mean
from itertools import product
import runpy
from pathlib import Path
from common import parent_file, read_jsonl, save
from scorecard import parents, read, table
from traybalance.design import ARMS, TASKS, KINDS
from traybalance.measure import response
from traybalance.score import protocol


def bound(intervals):
    endpoints = sorted(set(x for pair in intervals for x in pair))
    midpoints = [(a+b)/2 for a,b in zip(endpoints,endpoints[1:])]
    maximum = max([0]+[sum(u<t<v for u,v in intervals) for t in midpoints])
    low = max(a for a,b in intervals)
    high = min(b for a,b in intervals)
    return dict(groups=len(intervals),individual=sum(a<b for a,b in intervals),
                zero=sum(a<0<b for a,b in intervals),maximum=maximum,low=low,high=high,gap=high-low)


def interval(values,task,i,counts,codes,average):
    def score(k,b):
        return mean(values[i,k,task,b,s][1] for s in codes)
    if task=='move':
        def orders(k):
            pair = [score(k,b) for b in [0,1]]
            return [mean(pair)] if average else pair
        return max(orders('within')+orders('matched')),min(orders('target'))
    b = counts.index(2 if task=='give' else 0)
    return score('target',1-b),score('target',b)


def main():
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_traybalance_bounds.py'))['test_bounds']()
    score,pred,design = parents()
    summary = read(score)
    assert summary['inputs'][:2]==[pred,design]
    h = read(pred)
    labels = read(design,'labels.json')
    records = read_jsonl(parent_file(pred,'actions.jsonl'))
    data = {a:{} for a in ARMS}
    for (a,t,s,i,b),r in zip(protocol(len(labels)),records,strict=True):
        assert (a,t,s,i,b)==tuple(r[k] for k in ('arm','task','swap','row','reverse'))
        x = labels[i]
        data[a][x['group'],x['kind'],t,b,s] = response(r,h['tokens'])
    counts = [x['counts'] for x in labels if x['kind']=='target']
    assert len(counts)==11
    rows,flips = [],[]
    for arm,d in data.items():
        for task,codes in product(TASKS,[(0,1),(0,),(1,)]):
            for avg in ([True,False] if task=='move' else [False]):
                intervals = [interval(d,task,i,cs,codes,avg) for i,cs in enumerate(counts)]
                row = bound(intervals)
                rows.append(dict(arm=arm,task=task,codes='both' if len(codes)==2 else str(codes[0]),
                                 order='mean' if avg else 'each',**row))
        for task in ('give','take'):
            answers = {}
            for a in ARMS:
                answers[a] = [data[a][i,'target',task,b,s][0]==(cs[b]==(2 if task=='give' else 0))
                              for i,cs in enumerate(counts) for b,s in product((0,1),repeat=2)]
                assert sum(answers[a])==next(r[task] for r in summary['answers'] if r['arm']==a)
            for base in ['full','cross']:
                if base==arm:
                    continue
                pairs = list(zip(answers[base],answers[arm],strict=True))
                flips.append(dict(base=base,arm=arm,task=task,n=len(pairs),gain=pairs.count((False,True)),
                                  loss=pairs.count((True,False)),both=pairs.count((True,True))))
    table('bounds.csv',rows)
    table('flips.csv',flips)
    save('summary.json',dict(inputs=parents(),bounds=rows,flips=flips,tests=1))


if __name__=='__main__':
    main()
