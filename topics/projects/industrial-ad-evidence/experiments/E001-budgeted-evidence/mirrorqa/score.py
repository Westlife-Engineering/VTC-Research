"""MH01. Score only after selection and inference. No independent claims for repeated axes."""
import csv
import numpy as np
from common import parent_file,read_jsonl,save
from multitask.release import SOURCES
from multitask.vqa import parse
from scorecard import parents,read,table,metric,dump_metrics

def candidates(src):
    with parent_file(src,'candidates.csv').open() as f:
        return [r for r in csv.DictReader(f) if int(r['primary']) and r['axis'] in ('X','Y')]

def outputs(src):
    rows=read_jsonl(parent_file(src,'outputs.jsonl'))
    d={(r['index'],r['reference'],r['axis']):r for r in rows}
    assert len(d)==len(rows)==88
    return d

def letters(r):
    z=np.array([np.roll(v['scores'][:4],j) for j,v in enumerate(r['answers'])])
    native=[parse(v['raw'],4) for v in r['answers']]
    ans=np.array([(ord(x)-65+j)%4 if x else -1 for j,x in enumerate(native)])
    return z,ans

def combine(r,old,new):
    assert old['text']==new['text'] and old['coordinates']==new['coordinates']
    assert old['index']==new['index']==int(r['index'])
    a,b=int(r['answer']),int(r['alt'])
    assert a!=b and 0<=min(a,b) and max(a,b)<4
    u,x=letters(old);v,y=letters(new)
    g=u[:,a]-u[:,b];h=v[:,b]-v[:,a]
    first=u.mean(0);second=v.mean(0)
    return dict(g=g.mean(),h=h.mean(),shift=(g+h).mean()/2,rawshift=(g[0]+h[0])/2,
         first=int(x[0]==a),second=int(y[0]==b),rawboth=int(x[0]==a and y[0]==b),
         changed=int(x[0]!=y[0] and min(x[0],y[0])>=0),valid=int(min(x[0],y[0])>=0),
         rotate_both=int(((x==a)&(y==b)).sum()),all8=int((x==a).all() and (y==b).all()),
         first4=int(first.argmax()==a),second4=int(second.argmax()==b),
         both4=int(first.argmax()==a and second.argmax()==b),both2=int(g.mean()>0 and h.mean()>0),
         ties=int(first.max()==np.sort(first)[-2] or second.max()==np.sort(second)[-2]),
         tiepair=int(g.mean()==0 or h.mean()==0),
         positive=int((g+h).mean()>0),zero=int((g+h).mean()==0),consistent=int(((g+h)>0).all()))

def scopes(rows):
    for name in ('all','X','Y','full_menu','clean','single','grid','frame','layout',*SOURCES):
        g=[r for r in rows if name=='all' or name in (r['axis'],r['source'],r['kind']) or int(r.get(name,0))==1]
        if g: yield name,g

def grouped(rows,field,seed=777):
    IDs=sorted({r['index'] for r in rows})
    x=np.array([np.mean([r[field] for r in rows if r['index']==i]) for i in IDs])
    rng=np.random.default_rng(seed)
    boot=rng.choice(x,(4096,len(x))).mean(1)
    lo,hi=np.quantile(boot,[.025,.975])
    return dict(n=len(x),axes=len(rows),mean=x.mean(),wins=(x>0).sum(),ties=(x==0).sum(),low=lo,high=hi)

def main():
    par=parents()
    src=par[4]
    cand=candidates(par[3])
    data=outputs(src)
    detail=[];summary=[];by_image=[]
    for r in cand:
        i=int(r['index']); axis=r['axis']
        q,n=[combine(r,data[i,ref,'I'],data[i,ref,axis]) for ref in (False,True)]
        detail.append(dict(index=i,source=r['source'],axis=axis,kind=r['kind'],
             **{k:int(r[k]) for k in ('full_menu','clean','single','grid')},**q,
             **{'ref_'+k:x for k,x in n.items()},effect=q['shift']-n['shift'],
             raw_effect=q['rawshift']-n['rawshift']))
    assert len(detail)==25 and len(set(r['index'] for r in detail))==19
    for name,group in scopes(detail):
        ids=len({r['index'] for r in group})
        for arm,prefix in [('query',''),('reference','ref_')]:
            summary.append(dict(scope=name,arm=arm,n=ids,axes=len(group),
                **{k:sum(r[prefix+k] for r in group) for k in q if k not in ('g','h','shift','rawshift')}))
        for field in ('shift','ref_shift','effect','rawshift','ref_rawshift','raw_effect'):
            by_image.append(dict(scope=name,arm=field,**grouped(group,field)))
    table('pairs.csv',detail)
    table('outcomes.csv',summary)
    table('shifts.csv',by_image)
    save('summary.json',dict(inputs=par,n=19,axes=25,checks=read(src)['checks']))
    dump_metrics([metric('reflect','mmad-frame',r['arm'],'shift',r['mean'],'logit','shifts.csv')
                  for r in by_image if r['scope']=='all'])
if __name__=='__main__':main()
