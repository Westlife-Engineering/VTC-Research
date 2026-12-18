"""P29c. Compare the minimum of the separate paired rates with the same-draw all-24 rule."""
from argparse import ArgumentParser
import numpy as np
from tf_stats import (DEST,HERE,DS,REF,REPS,hashfile,s,fp,load,require,groups,ranking)

ANCHOR='f8d8d23c36cb79c5f08e9000543c92575ad34cdd3d7cfa45865c970f540f81e4'


def panel(d,rows,tables):
    data=fp.table('paired/'+d,tables)
    lookup={r['arm']:i for i,r in enumerate(data)}
    take=np.array([lookup[r[d+'_arm']]for r in rows])
    hits=np.array([[int(r['beats_'+ref])for ref in REF]for r in data],np.int16)[take]
    all24=np.array([int(r[d+'_best24']) for r in rows])
    lowest=hits.min(1)
    require(np.all(all24<=lowest) and (hits<=REPS).all(),'rate bounds')
    return hits,lowest,all24


def run(verify):
    require(hashfile(DEST/'accepted.json')==ANCHOR,'P29c summary')
    tables=load(DEST/'accepted.json')['tables']
    rows=fp.table('combined',tables)
    by_case=[dict(case=r['case'],route=r['route'])for r in rows]
    rivals=[]
    separate=[]
    together=[]
    for d in DS:
        hits,lowest,all24=panel(d,rows,tables)
        separate.append(lowest)
        together.append(all24)
        for i,r in enumerate(by_case):
            r[d+'_separate']=int(lowest[i])
            r[d+'_all24']=int(all24[i])
            r[d+'_hardest']='|'.join(REF[j]for j in np.flatnonzero(hits[i]==lowest[i]))
        for i,k in enumerate(REF):
            u=hits[:,i]
            rivals.append(dict(dataset=d,rival=k,worst=int(u.min()),median=float(np.median(u)),
                best=int(u.max()),mean=float(u.mean()),weakest_including_ties=int((u==lowest).sum()),
                exceeds_half=int((u>REPS/2).sum()),n=len(u)))
    q=np.stack(separate,1)
    z=np.stack(together,1)
    for i,r in enumerate(by_case):
        for key,v in [('separate',q),('all24',z)]:
            r[key+'_min']=int(v[i].min())
            r[key+'_mean']=float(v[i].mean())
    by_group=[]
    for label,kind,ids in groups(rows):
        stat,ties=ranking(q,ids)
        by_group.append(dict(group=label,frontier=kind,n=len(ids),first=rows[ties[0]]['case'],
           min_all24_at_first=int(z[ties[0]].min()),routes=len({rows[i]['route']for i in ids}),
           routes_above_half=len({rows[i]['route']for i in ids if min(q[i])>REPS/2}),**stat))
    files={}
    for k,v in [('individual/settings',by_case),('individual/groups',by_group),('individual/opponents',rivals)]:
        fp.save(k,v,verify,files)
    s.rs.fixed(DEST/'individual.json',dict(source=ANCHOR,script=hashfile(HERE/'tf_individual.py'),tables=files),verify)
    print('accepted',verify,by_group[0],flush=True)


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--verify',action='store_true')
    run(a.parse_args().verify)
