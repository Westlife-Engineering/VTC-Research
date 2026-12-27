"""OL01. Match each reference pair and both target photographs; do not count copies as new images."""
from pathlib import Path
import runpy,sys
import numpy as np
from common import save
from locofields.freeze import dump
from matchref.design import ARMS,NULL
from matchref.measure import stats,array,raw_stats,margins,exchange,skew,decompose
from matchref.verify import verify,external
from scorecard import parents,read,table

def compare(a,b):
    out={}
    assert len(a)==len(b) and all((r['group'],r['ticket'])==(s['group'],s['ticket']) for r,s in zip(a,b))
    for field in ('type','place','both','changed'):
        def indicator(rows):
            v=array(rows,'raw')
            if field=='changed':return (v>=0).all(2)&(v[:,:,0]!=v[:,:,1])
            h=v==array(rows,'gold')[:,None,:]
            return h.all(2) if field=='both' else h[:,:,int(field=='place')]
        x,y=indicator(a),indicator(b)
        out.update({field+'_gain':int((x&~y).sum()),field+'_loss':int((~x&y).sum())})
    return out

def main():
    n=int(sys.argv[1])
    assert n in (1,2)
    ids=parents()
    panel,of=ids[:2]
    fields,info=external(ids[2:5])
    assert read(ids[2])['inputs'][0]==of
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_matchref.py'))
    names=[k for k in tests if k.startswith('test_')]
    assert len(names)==4
    for k in names:tests[k]()
    tabs={k:[] for k in ('answers','margins','swap','preference','field','check','work','product','change','axes','axes_product')}
    rows=[]
    for j,uid in enumerate(ids[5:5+n]):
        assert read(uid)['fold']==j
        r,q,w=verify(panel,of,uid,fields,info)
        rows.extend(r);tabs['check'].append(q);tabs['work'].extend(w)
    for fold in ([0] if n==1 else [0,1,'all']):
        selection=[r for r in rows if fold=='all' or r['fold']==fold]
        for arm in (*ARMS,*NULL):
            for item in decompose([r for r in selection if r["arm"]==arm]):
                tabs["axes"].append(dict(fold=fold,arm=arm,**item))
            if (fold=="all" or n==1) and arm in ("full","mean"):
                for category in sorted(set(r["category"] for r in selection)):
                    sub=[r for r in selection if r["arm"]==arm and r["category"]==category]
                    for item in decompose(sub):
                        if item["term"] in ("type","place"):
                            tabs["axes_product"].append(dict(category=category,arm=arm,**item))
        for kind in ('split','agree'):
            group={arm:[r for r in selection if r['arm']==arm and r['kind']==kind] for arm in (*ARMS,*NULL)}
            for arm,g in group.items():
                assert len(g)==(48 if fold=='all' else 24)
                k=dict(fold=fold,kind=kind,arm=arm)
                for period in (False,True):
                    tabs['answers'].append(dict(**k,period=int(period),**raw_stats(g,period)))
                tabs['margins'].append(dict(**k,**margins(g)))
                tabs['swap'].append(dict(**k,**exchange(g)))
                if arm in ('ref0','ref1'):tabs['preference'].append(dict(**k,**skew(g)))
                if arm in ('full','mean'):
                    p=array(g,'external')
                    gold=array(g,'gold')
                    stable=p[:,2,:]
                    hit=stable==gold
                    tabs['field'].append(dict(**k,**stats(p[:,:2],gold),
                        explicit_type=int((stable[:,0]>=0).sum()),explicit_place=int((stable[:,1]>=0).sum()),
                        explicit_both=int((stable>=0).all(1).sum()),strict_type=int(hit[:,0].sum()),
                        strict_place=int(hit[:,1].sum()),strict_both=int(hit.all(1).sum())))
                    if fold!='all':
                        for c in sorted({r['category'] for r in g}):
                            pick=[r for r in g if r['category']==c]
                            tabs['product'].append(dict(**k,category=c,**raw_stats(pick,False),
                                     delta=exchange(pick)['joint2_mean']))
                if arm in NULL:
                    assert exchange(g)['joint_tie']==len(g)
            for x,y in [('mean','full'),('target','mean'),('ref0','mean'),('ref1','mean'),('target','ref0'),('target','ref1')]:
                tabs['change'].append(dict(fold=fold,kind=kind,method=x,baseline=y,**compare(group[x],group[y])))
    for k,v in tabs.items():table(k+'.csv',v)
    save('summary.json',dict(inputs=ids,n=n,tests=names,records=dump('decisions',rows),checks=tabs['check']))
if __name__=='__main__':main()
