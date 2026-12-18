"""P35. Expose every route meeting either of the two additional majority conditions."""
from argparse import ArgumentParser
import os
import numpy as np
import sp_results as r
from sp_results import pos,ROWS,OUT,DS,original,require,pp,hashfile,digest,s

def run(verify):
    src,route=pos.read(('slot','owner','loc','cuts','rates'))
    proof,data=r.read(('counts','scores','sets'))
    conditions={'constant':data['sets'][:,tuple(r.GATES).index('constant')],
                'A5_test':data['counts'][:,pos.LABELS.index('A5_test'),:,0]}
    selected={k:np.flatnonzero(np.all(v>1000,axis=1))for k,v in conditions.items()}
    point={d:original.read(d,('observed',))[1]['observed']for d in DS}
    def rows():
        counts=np.bincount(route['slot'])
        for label,take in selected.items():
            for j in take:
                i=route['owner'][j]
                study,source,risk,cp,line,fp,both=route['loc'][i]
                target=0 if label=='constant'else pos.LABELS.index(label)
                row=dict(rule=label,route=j,labels=counts[j],score=data['scores'][j,0],
                    study=pos.STUDIES[study],position=source,risk=pos.signals.RISK[risk],
                    concentration=pos.CP[cp],direction='RGD%03d'%(pos.LINES[line]+1),
                    t=route['cuts'][i,0],u=route['cuts'][i,1],drop_both=both,
                    weak=conditions[label][j].min(),W_weak=route['rates'][i].min())
                for h,d in enumerate(DS):
                    row[d+'_rule']=conditions[label][j,h]
                    row[d+'_W']=route['rates'][i,h]
                    for k,v in zip(('micro','fp','auc','ap'),point[d][j,target,[0,1,7,8]],strict=True):
                        row[d+'_'+k]=v
                yield row
    tables={}
    pp.public(OUT,'extra_majorities',rows(),verify,tables)
    rec=dict(tables=tables,code=hashfile(__file__),source=hashfile(ROWS/'accepted.json'),
             parent=src['digest'],n=proof['paths'],eligible={k:len(v)for k,v in selected.items()})
    require(sum(rec['eligible'].values())==tables['extra_majorities']['rows'],'P35 case list')
    s.rs.fixed(ROWS/'extra.json',rec,verify)
    print('accepted',verify,digest(rec),rec['eligible'])

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    pos.install()
    run(args.verify)
