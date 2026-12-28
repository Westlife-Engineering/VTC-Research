"""Paired camera-change results for orders and paired differences against a fixed parent."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from .data import load_rows
from .multiview import grouped_pairs, flat_views, pair_metrics
from .locks import digest
from .score import bootstrap, interval, budgets
from .score_io import load_predictions, check


def collect(rows, qs, orders, predictions, shot):
    by_order = [{q: predictions[q] for q in qids} for qids in orders]
    stats = pair_metrics(rows, *by_order)
    obs, conflicts = {}, 0
    v = []
    for qids in orders:
        records = []
        for qid in qids:
            r, f, q = qs[qid]
            p = predictions[qid]
            check(p['option_order']==list(q['option_ids'].values()), 'semantic drift')
            target, pred = q['answer'], p['pred']
            lookup = {q['option_ids'][l]:s for l,s in zip(q['letters'],p['logits'],strict=True)}
            if pred in q['letters'] and p['logits'][q['letters'].index(pred)] != max(p['logits']):
                conflicts += 1
            records.append((int(pred==target), int(q['option_ids'].get(pred)=='Yes'),
                            lookup['Yes']-lookup['No']))
        v.append(records)
    a = np.array(v).reshape(2,len(rows),2,3)
    ok, alarm, marg = [a[...,k] for k in range(3)]
    for relation in ('change','stable'):
        ii = [i for i,r in enumerate(rows) if r['relation']==relation]
        out = dict(both_images_first_order=ok[0,ii].prod(1), both_images_two_orders=ok[:,ii].prod((0,2)),
                   any_order_disagrees=(alarm[0,ii]!=alarm[1,ii]).any(1).astype(float))
        if relation=='change':
            sign = np.array([1 if rows[i]['left']['visibility']=='visible' else -1 for i in ii])
            separation = (marg[:,ii,0]-marg[:,ii,1])*sign
            out.update(mean_separation=separation.mean(0),ranked_both_orders=(separation>0).all(0).astype(float),
                       ranked_mean=(separation.mean(0)>0).astype(float))
        else:
            out['mean_abs_gap'] = np.abs(marg[:,ii,0]-marg[:,ii,1]).mean(0)
        for metric, val in out.items():
            obs[relation,metric] = ([rows[i]['group_id'] for i in ii],val)
        check(stats['first'][relation+'_all_correct']==int(out['both_images_two_orders'].sum()),'pair check')
    for name in ['visible','invisible','normal','tiny']:
        sel = [(i,j) for i,r in enumerate(rows) for j,key in enumerate(('left','right'))
               if (r[key]['visibility']==name or
                   name=='tiny' and r[key]['visibility']=='visible' and r[key]['mask_pixels']*400<1024**2)]
        if not sel:
            continue
        ix,jx = zip(*sel)
        groups = [rows[i]['group_id'] for i in ix]
        obs[name,'alarm'] = (groups,alarm[:,ix,jx].mean(0))
        obs[name,'accuracy_both_orders'] = (groups,ok[:,ix,jx].prod(0))
        obs[name,'mean_margin'] = (groups,marg[:,ix,jx].mean(0))
    return obs, dict(**stats, greedy_conflicts=conflicts, **budgets(predictions,qs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest',required=True,type=Path)
    ap.add_argument('--pred',nargs='+',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--base-route',required=True)
    ap.add_argument('--base-adapter',required=True)
    ap.add_argument('--shot',type=int,choices=(1,2),required=True)
    ap.add_argument('--bootstrap',type=int,default=2000)
    ap.add_argument('--seed',type=int,default=20261228)
    a=ap.parse_args()
    rows=grouped_pairs(load_rows(a.manifest))
    files=[dict(path=str(a.manifest),sha256=digest(a.manifest))]
    qs, orders={},[]
    for reverse in (False,True):
        qids=[]
        for r in flat_views(rows,reverse=reverse):
            q=r['questions']['vis']
            qid=q['question_id']
            check(qid not in qs,'order id collision')
            qids.append(qid)
            view=dict(r,support_view_ids=r['support_view_ids'][:a.shot],supports=r['supports'][:a.shot])
            qs[qid]=(view,'vis',q)
        orders.append(qids)
    arms=load_predictions(a.pred,qs,files)
    values, meta=zip(*(collect(rows,qs,orders,pred,a.shot) for pred in arms.values()))
    check(all(m['greedy_conflicts']==0 for m in meta),'greedy mismatch')
    base=(a.base_adapter,a.base_route)
    j=list(arms).index(base)
    tables={'arm':[],'paired':[]}
    for key in values[0]:
        groups=values[0][key][0]
        check(all(val[key][0]==groups for val in values),'misaligned pairs')
        data=np.column_stack([val[key][1] for val in values])
        rep=bootstrap(data,groups,a.bootstrap,a.seed)
        means=data.mean(0)
        for i,(ad,route) in enumerate(arms):
            info=dict(adapter=ad,route=route,subset=key[0],metric=key[1],n=len(groups),groups=len(set(groups)),
                      value=means[i])
            tables['arm'].append(dict(**info,**interval(rep[:,i])))
            if i!=j:
                diff=data[:,i]-data[:,j]
                tables['paired'].append(dict(**info,base_adapter=base[0],base_route=base[1],base=means[j],
                     delta=means[i]-means[j],up=int((diff>0).sum()),down=int((diff<0).sum()),
                     **interval(rep[:,i]-rep[:,j])))
    a.out.mkdir()
    hashes={}
    for name,table in tables.items():
        if not table:
            continue
        path=a.out/(name+'.csv')
        with path.open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(table)
        hashes[path.name]=digest(path)
    summary=dict(panel=dict(groups=len(rows),shot=a.shot,views=2*len(rows),orders=2),arms=meta,files=files,
                 bootstrap=a.bootstrap,seed=a.seed,outputs=hashes,argv=sys.argv)
    with (a.out/'summary.json').open('x') as f:
        json.dump(summary,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
