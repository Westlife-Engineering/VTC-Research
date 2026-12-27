"""PW01. Separate support for a retained answer from recognition of an omitted one."""
import numpy as np

from absentchoice.panel import jobs, LETTERS, PANEL
from common import parent_file, read_jsonl, save
from multitask.grade import bootstrap, item
from scorecard import parents, read, table

ARMS = ('full','mean','text')
MEANS = ('direction','none_shift','answer_shift','intact_direction','foil_direction')


def prompt(view, answers, tokens):
    # First put the image missing its answer on the left, preserving the common text.
    order = [1,0] if view['edit']=='y' else [0,1]
    a,b = [view['targets'][i] for i in order]
    missing = view['edit'] in ('x','y')
    assert (view['exc']==a)==missing
    n = view['n']
    rs = [answers[i] for i in order]
    left,right = [item(dict(options=range(n),answer=t),r,tokens) for t,r in zip((a,b),rs)]
    x,y = left['resp'],right['resp']
    ia,ib = LETTERS.index(a),LETTERS.index(b)
    diff = (np.array(rs[0]['scores'][:n])-rs[1]['scores'][:n])/2
    direction = diff[ia]-diff[ib]
    ref = np.delete(diff,[ia,ib]).mean()
    z = dict(direction=direction,both=int(x==a and y==b),hit=left['hit']+right['hit'],
             invalid=2-left['valid']-right['valid'],cap=left['limit']+right['limit'],
             reject=sum(t==view['exc'] and t is not None for t in (x,y)))
    if missing:
        z.update(none_shift=diff[ia]-ref,answer_shift=ref-diff[ib],
                 correct_reject=int(x==a),false_reject=int(y==a),specific=int(y==b),
                 to_rival=int(x==b),to_foil=int(x is not None and x not in (a,b)),
                 other_error=int(y is not None and y not in (a,b)),reverse=int(x==b and y==a),
                 reject_both=int(x==y==a),reject_neither=int(x!=a and y!=a),
                 exc=a,order=view['order'])
        assert abs(direction-z['none_shift']-z['answer_shift'])<1e-8
    return z


def pair_stats(rows):
    controls,edits = rows[:4],rows[4:]
    assert len(edits)==4
    def total(k):
        return sum(r[k] for r in edits)
    z = dict(eight=int(total('hit')==8),both_orders=sum(edits[i]['both']*edits[i+1]['both'] for i in (0,2)),
             all_positive=int(all(r['direction']>0 for r in edits)),
             positive_orders=sum(int(min(edits[i]['direction'],edits[i+1]['direction'])>0) for i in (0,2)),
             never=int(total('reject')==0),always=int(total('reject')==8),
             invalid=sum(r['invalid'] for r in rows),cap=sum(r['cap'] for r in rows))
    for k in ('both','reverse','correct_reject','false_reject','specific','to_rival','to_foil',
              'other_error','reject_both','reject_neither'):
        z[k] = total(k)
    for k in MEANS[:3]:
        z[k] = total(k)/4
    for i,name in enumerate(('intact','foil')):
        u,v = controls[2*i:2*i+2]
        z[name+'_four'] = u['both']*v['both']
        z[name+'_positive'] = int(min(u['direction'],v['direction'])>0)
        z[name+'_direction'] = (u['direction']+v['direction'])/2
        z[name+'_hit'] = u['hit']+v['hit']
        z[name+'_reject'] = u['reject']+v['reject']
    z['intact_and_eight'] = z['intact_four']*z['eight']
    z['foil_and_eight'] = z['foil_four']*z['eight']
    return z


def collect(run, geometry):
    h = read(run)
    panel = jobs(h['inputs'][0])
    assert read(geometry)['parent']==PANEL
    geo = {r['uid']:r for r in read_jsonl(parent_file(geometry,'locked.jsonl'))}
    assert set(geo)=={p['uid'] for p,_ in panel if p['task']=='loc'}
    assert sum(r['summary']['unique'] for r in geo.values())==14
    preds = read_jsonl(parent_file(run,'answers.jsonl'))
    assert len(panel)==h['n']==len(preds) and h['calls']==len(panel)*5
    assert h['side']==392 and h['cap']==8
    assert h['selected']==[28*i+2*j for i in range(7) for j in range(7)]
    data,details = [],[]
    repairs = 0
    for (p,rs),o in zip(panel,preds,strict=True):
        assert p['uid']==o['uid'] and [c['digest'] for c in o['cases']]==p['digests']
        assert len(o['key'])==len(o['bare'])==8
        repairs += sum(c['repair'] is not None for c in o['cases'])
        result = {}
        for arm in ARMS:
            answers = [o['text']]*2 if arm=='text' else [c[arm] for c in o['cases']]
            rows = [prompt(v,(x,y),h['tokens']) for v,x,y in zip(p['views'],*answers,strict=True)]
            result[arm] = pair_stats(rows)
            details.extend(dict(arm=arm,**r) for r in rows[4:])
        assert result['text']['both']==result['text']['direction']==0
        slices = [p['task'],'all']
        if p['uid'] in geo:
            row = geo[p['uid']]
            assert row['images']==[r['id'] for r in rs]
            assert row['summary']['targets']==''.join(p['views'][0]['targets'])
            slices.append('loc_unique' if row['summary']['unique'] else 'loc_rest')
        if result['full']['intact_four'] and result['mean']['intact_four']:
            slices.append('intact_both_budgets')
        data.append((slices,rs[0]['source'],result))
    return data,details,repairs


def main():
    run,geometry = parents()[:2]
    data,details,repairs = collect(run,geometry)
    scores,positions,change = [],[],[]
    for task in ['all',*sorted(set(name for t,s,z in data for name in t)-{'all'})]:
        for arm in ARMS:
            g = [z[arm] for t,s,z in data if task in t]
            scores.append(dict(task=task,arm=arm,n=len(g),**{
                k:(np.mean if k in MEANS else sum)([r[k] for r in g]) for k in g[0]}))
    for arm in ARMS:
        for key,values in (('exc','ABCD'),('order',(0,1))):
            for value in values:
                g = [r for r in details if r['arm']==arm and r[key]==value]
                positions.append(dict(arm=arm,axis=key,value=value,n=len(g),**{
                    k:(np.mean if k in MEANS else sum)([r[k] for r in g])
                    for k in ('correct_reject','false_reject','specific','both','reverse',*MEANS[:3])}))
    ix = bootstrap([t[0]+'/'+s for t,s,z in data])
    for k in ('eight','all_positive','never','both_orders','positive_orders','both',
              'intact_four','foil_four','correct_reject','false_reject','specific',*MEANS):
        x = np.array([z['full'][k] for t,s,z in data])
        y = np.array([z['mean'][k] for t,s,z in data])
        reduce = np.mean if k in MEANS else np.sum
        lo,hi = np.percentile(reduce((y-x)[ix],axis=1),[2.5,97.5])
        change.append(dict(measure=k,full=reduce(x),mean=reduce(y),pairs_up=sum(y>x),pairs_down=sum(y<x),
                           delta=reduce(y-x),low=lo,high=hi))
    table('choice.csv',scores)
    table('positions.csv',positions)
    table('changes.csv',change)
    save('summary.json',dict(inputs=parents(),n=len(data),seed=2481,bootstrap=4096,repairs=repairs,
                             inference=run,arms=ARMS))


if __name__=='__main__':
    main()
