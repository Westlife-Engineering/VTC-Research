"""OC01. Same-count and same-color checks use all cross-products, not independent trials."""
from pathlib import Path
import runpy
from collections import Counter
from common import parent_file,read_jsonl,sha,save
from locofields.freeze import dump
from scorecard import parents,read,table
from slotqa.design import WORDS,STATES,ALL,METHODS,questions,panel
from slotqa.measure import gold,parse,ranking,evaluate

def combine(sub,method,group):
    keys=sub[0]['flags']
    cnt=Counter()
    for r in sub:cnt.update(r['flags'])
    return dict(method=method,group=group,n=len(sub),**{k:cnt[k] for k in keys})

def pairs(sub,m):
    for first,second in [('FT','TF'),('ET','FE')]:
        a=gold(first)
        b=gold(second)
        assert a['count']==b['count']
        ps=[(i,j) for i in sub for j in sub
            if i['slots']==first and j['slots']==second and i['color']==j['color']]
        assert len(ps)==48
        for k in ('upper','lower','above','action','reverse','fields'):
            if k!='fields' and a[k]==b[k]:continue
            def raw(x):
                if k=='fields':
                    return sum(ranking(x['answer'],kk,a[kk],b[kk]) for kk in ('upper','lower'))
                return ranking(x['answer'],k,a[k],b[k])
            win=sum(raw(i)>raw(j) for i,j in ps)
            ties=sum(raw(i)==raw(j) for i,j in ps)
            yield dict(method=m,states=first+'-'+second,question=k,n=len(ps),
                both_correct=sum(i['flags'][k]*j['flags'][k] for i,j in ps),
                wins=win,ties=ties,auc=(win+.5*ties)/len(ps))

def main():
    ids=parents()
    aid,vid,rid=ids[:3]
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_slotqa.py'))
    tests=[k for k in suite if k.startswith('test_')]
    for k in tests:suite[k]()
    h=read(rid)
    assert h['inputs'][0]==aid and h['inputs'][2]==vid and read(vid)['inputs'][0]==aid
    assert h['n']==60 and h['calls']==182 and h['prompts']==questions() and h['words']==list(WORDS)
    assert len(h['checks'])==18
    p=parent_file(vid,'labels.jsonl')
    assert sha(p.read_bytes())==read(vid)['labels']
    labels=read_jsonl(p)
    raw=read_jsonl(parent_file(rid,'read.jsonl'))
    blind=read(rid,'blind.json')['answers']
    ctrl=read(rid,'records.json')
    assert set(ctrl)==set(ALL)
    details=[];counts=[];pairing=[];flips=[];wrong=[];conf=[]
    for m in (*METHODS,'blind'):
        sub=[]
        for x,y,r in zip(panel(aid),labels,raw,strict=True):
            assert x['ticket']==r['ticket']==y['ticket'] and x['sha256']==r['sha256']
            ans=blind if m=='blind' else r['arms'][m]['answers']
            state,pred,flags=evaluate(ans,y['slots'],ctrl)
            sub.append(dict(method=m,**y,state=state,pred=pred,flags=flags,answer=ans))
        groups=[('all',sub)]+[(s,[x for x in sub if x['slots']==s]) for s in STATES]+[
            (c,[x for x in sub if x['color']==c]) for c in 'YWR']
        for g,part in groups:
            counts.append(combine(part,m,g))
            if g in STATES:
                for k in ('count','upper','lower','above','action','reverse'):
                    z=Counter(x['pred'][k] for x in part)
                    conf.append(dict(method=m,state=g,task=k,expected=gold(g)[k],n=len(part),
                             histogram=' '.join(f'{key}={n}' for key,n in sorted(z.items()))))
        pairing.extend(pairs(sub,m))
        bad=[evaluate(i['answer'],j['slots'],ctrl)[2] for i in sub for j in sub if i['ticket']!=j['ticket']]
        wrong.append(dict(method=m,**{k:sum(x[k] for x in bad)/59 for k in ('count','upper','lower','fields','above','action','reverse','both_actions')}))
        for a in sub:a.pop('answer')
        details.extend(sub)
    for f,t in [('full','mean'),('full','body'),('mean','body')]:
        for k in ('count','upper','lower','fields','presence','above','action','reverse','both_actions'):
            z=[(i['flags'][k],j['flags'][k]) for i in details for j in details
                   if i['method']==f and j['method']==t and i['ticket']==j['ticket']]
            assert len(z)==60
            flips.append(dict(before=f,after=t,task=k,lost=z.count((1,0)),gained=z.count((0,1)),
                         stayed_right=z.count((1,1)),stayed_wrong=z.count((0,0))))
    table('actions.csv',counts)
    table('paired.csv',pairing)
    table('flips.csv',flips)
    table('mismatch.csv',wrong)
    table('outputs.csv',conf)
    table('language.csv',[dict(state=s,gold=gold(s)['action'],
        direct=parse('action',ctrl[s]['action']),reverse=parse('reverse',ctrl[s]['reverse'])) for s in STATES])
    save('summary.json',dict(inputs=ids,records=dump('decisions',details),tests=tests,
          checks=len(h['checks']),top=sum(x['top_match'] for x in h['checks']),native=sum(x['native'] for x in h['checks']),
          max_diff=max(x['diff'] for x in h['checks']),repairs=sum(bool(r['repair']) for r in raw),
          noimage={k:parse(k,a) for k,a in blind.items()}))
if __name__=='__main__':main()
