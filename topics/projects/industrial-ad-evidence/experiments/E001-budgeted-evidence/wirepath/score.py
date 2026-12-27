"""OI01. Score all images, including malformed responses, then deidentify free text for review."""
from pathlib import Path
from collections import Counter
import runpy
from common import parent_file,read_jsonl,save,sha
from scorecard import read,parents,table
from locofields.freeze import dump
from wirepath.design import VIEWS,WORDS,QUESTIONS,FREE,panel
from wirepath.measure import scores,canon,desc_id,orientation
from wirepath.receipt import compare

def audit(rows,m,pp):
    out=[]
    for color in ('all','red','blue','yellow'):
        g=[x for x in rows if color=='all' or x['truth']['color']==color]
        vals=Counter()
        for x in g:vals.update(x['stats'])
        out.append(dict(method=m,period=pp,group=color,n=len(g),**dict(vals)))
    return out

def mirror(rows,method,period):
    a=[x for x in rows if x['method']=='native.'+method and x['period']==period]
    b=[x for x in rows if x['method']=='mirror.'+method and x['period']==period]
    assert [x['ticket'] for x in a]==[x['ticket'] for x in b] and len(a)==25
    z=Counter()
    for x,y in zip(a,b):
        u,v=x['pred'],y['pred']
        p=[u['left'],u['right']]
        q=[v['left'],v['right']]
        valid=all(k is not None for k in p+q)
        z.update(dict(complete=int(valid),followed=int(valid and p==q),same_printed=int(valid and p==q[::-1]),
                      followed_distinct=int(valid and p==q and p[0]!=p[1]),
                      pair_both=x['stats']['pair']*y['stats']['pair'],
                      record_pair_both=x['stats']['record_pair']*y['stats']['record_pair'],
                      pair_either=max(x['stats']['pair'],y['stats']['pair'])))
    return dict(method=method,period=period,n=len(a),**dict(z))

def same_color(rows,m,pp):
    # For each image, take the expected score of any other image with the same wire color.
    total=Counter()
    for x in rows:
        pool=[y for y in rows if y['truth']['color']==x['truth']['color'] and y['ticket']!=x['ticket']]
        for y in pool:
            t=scores(y['pred'],x['truth'])
            for k in ('left','right','pair','counts','record_pair'):total[k]+=t[k]/len(pool)
    return dict(method=m,period=pp,**dict(total))

def main():
    ids=parents()
    aid,vid,rid=ids[:3]
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_wirepath.py'))
    tests=[k for k in suite if k.startswith('test_')]
    for k in tests:suite[k]()
    h=read(rid)
    assert h['inputs'][0]==aid and h['inputs'][2]==vid and read(vid)['inputs']==[aid]
    assert h["inputs"][3]==ids[3]
    replay=compare(rid,ids[3])
    assert h['prompts']==QUESTIONS and h['free']==FREE and h['words']==list(WORDS)
    assert h['calls']==277 and h['n']==25 and len(h['checks'])==56
    p=parent_file(vid,'labels.jsonl')
    assert sha(p.read_bytes())==read(vid)['labels']
    truth=read_jsonl(p)
    blind=read(rid,'blind.json')
    raw=read_jsonl(parent_file(rid,'read.jsonl'))
    controls=panel(aid)
    pool={}
    def anonymize(a):
        k=desc_id(a)
        pool[k]=dict(code=k[:12],text=a['raw'].strip())
    anonymize(blind['free']['answer'])
    items=[];counts=[];wrong=[];cost=[]
    for m in [f'{k}.{name}' for k in VIEWS for name in VIEWS[k]]+['blind']:
        for pp in (0,1):
            sub=[];lens=[]
            for t,q,r in zip(truth,controls,raw,strict=True):
                assert t['ticket']==q['ticket']==r['ticket'] and q['sha256']==r['sha256']
                arm=r['arms'][m] if m!='blind' else blind
                if 'free' in arm:anonymize(arm['free']['answer'])
                if m!='blind':
                    assert len(arm['ix'])==(196 if m.endswith('full') else 49 if m.endswith('mean') else 48)
                    lens.append((len(arm['ix']),sum(arm['text']),sum(len(a['tokens']) for a in arm['answers'].values())))
                pred=canon(arm['answers'],m.startswith('mirror.'),pp)
                sub.append(dict(ticket=t['ticket'],truth={k:t[k] for k in ('L','R','left','right','color')},
                           stats=scores(pred,t),pred=pred,period=pp,method=m))
            if lens and not pp:
                v,={l[0] for l in lens}
                text,={l[1] for l in lens}
                cost.append(dict(method=m,visual_each=v,questions=6,text=text,visual_total=6*v,pre=6*v+text,
                          avg_generated=sum(l[2] for l in lens)/len(lens)))
            items.extend(sub)
            counts.extend(audit(sub,m,pp))
            wrong.append(same_color(sub,m,pp))
    assert len(set(x['code'] for x in pool.values()))==len(pool)
    directions=[]
    for m in ("full","ends"):
        for c in ("all","yellow","red","blue"):
            ds=[orientation(r["arms"]["native."+m]["answers"],r["arms"]["mirror."+m]["answers"],y["left"],y["right"])
                  for r,y in zip(raw,truth,strict=True) if c in ("all",y["color"])]
            directions.append(dict(method=m,color=c,n=len(ds),**{k:sum(d[k] for d in ds) for k in ds[0] if k!="delta"},
                 mean_delta=sum(d["delta"] for d in ds)/len(ds)))
    table("orientation.csv",directions)
    table('counts.csv',counts);table('cost.csv',cost);table('same_color.csv',wrong)
    table('mirror.csv',[mirror(items,m,pp) for m in ('full','ends') for pp in (0,1)])
    flat=[pool[k] for k in sorted(pool)]
    save('summary.json',dict(inputs=ids,records=dump("decisions",items),tests=tests,replay=replay,review=dump('review',flat),
        checks=len(h['checks']),top=sum(z['top_match'] for z in h['checks']),native=sum(z['native'] for z in h['checks']),
        diff=max(z['diff'] for z in h['checks']),repairs=sum(bool(x['repair']) for r in raw for x in r['meta'].values()),
        blind=canon(blind['answers'],False)))
if __name__=='__main__':main()
