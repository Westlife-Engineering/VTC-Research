"""Independent evaluation of each joint midpoint and specified gate, including alternate alarms."""
import argparse
import numpy as np
from precision import (w,g,REF,OUT,pick,merge,install,DS,V,M,K,require,csv_rows,checked_csv,SIGNALS)
from sklearn.metrics import roc_auc_score,average_precision_score


def check(verify):
    install()
    actual=csv_rows(OUT/'robust.csv')+csv_rows(OUT/'points.csv')
    specs=[(v['signal'],v['arm'],float(v['t']))for v in actual]
    n=len(actual)
    all_rows=[]
    for d in DS:
        c,u=pick(d,'cal',specs)
        q,x=pick(d,'test',specs)
        names=[*REF,*['alt'+str(i)for i in range(n)]]
        require(x.shape==(len(q),len(names)) and u.shape==(len(c),len(names)),'sample selection')
        rows=[dict(dataset=d,arm=k,signal='',t='')for k in REF]+[
              dict(dataset=d,arm=k,signal=s,t=t)for s,k,t in specs]
        classes=sorted(set(r['category']for r in c))
        calib=np.array([r['category']for r in c])
        cat=np.array([r['category']for r in q])
        micro=np.array([bool(r.get('micro',False))for r in q])
        gold=np.array([bool(r['gold'])for r in q])
        require(not any(v['gold']for v in c)and not set(r['group_id']for r in c)&set(r['group_id']for r in q),'disjoint')
        thresholds=np.empty_like(x)
        for k in classes:
            batch=u[calib==k]
            thresholds[cat==k]=np.sort(batch,axis=0)[(95*len(batch)+99)//100-1]
        y=merge(x)
        for label,score in (('original',x),('merged',y)):
            for i,r in enumerate(rows):
                ranker=average_precision_score if d==K else roc_auc_score
                field='ap' if d==K else 'auc'
                r[label+'_'+field]=float(np.mean([ranker(gold[cat==k],score[cat==k,i])for k in classes]))
        if d!=K:
            for label,z in (('original',x>thresholds),('strict',y>merge(thresholds)),
                            ('inclusive',y>=merge(thresholds))):
                for i,r in enumerate(rows):
                    r[label+'_micro']=int(z[micro,i].sum())
                    r[label+'_fp']=int(z[~gold,i].sum())
        src=[r for r in csv_rows(OUT/'controls.csv')if r['dataset']==d]
        require(tuple(r['arm'] for r in src)==REF,'control order')
        for i,row in enumerate(rows):
            old,prefix=(src[i],'') if i<len(src) else (actual[i-len(src)],d+'_')
            for key,v in row.items():
                if key in ('dataset','arm','signal','t'):
                    continue
                require(abs(float(old[prefix+key])-v)<1.e-14,'changed '+key+' '+str(row))
        all_rows.extend(rows)
    checked_csv(OUT/'independent.csv',all_rows,verify)
    print('checked all midpoints and witnesses',len(all_rows),verify,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    check(parser.parse_args().verify)
