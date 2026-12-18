"""Identify the image responsible for each entry or exit of the 24-opponent set."""
from collections import Counter
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import witness_run as w
from witness_run import (ev,DIR,OUT,ROOT,REPORT,DS,KEYS,SIGNALS,BASE,REF,
                    csv_rows,checked_csv,hashfile,require,load,install,g,s)
from rebuild import read

def classify(gold,is_micro):
    return 'micro' if is_micro else ('normal' if not gold else 'other')


def describe(event,limits,d):
    active=[]
    a,b=event
    for k,v in limits.items():
        f=1 if k in ('micro_tp','auroc','ap') else -1
        strict=k in ('micro_tp','ap')
        tol=ev.TOL if k=='auroc' else 0.
        ok=lambda r: (float(r[d+'_'+k])-v)*f>0 if strict else (float(r[d+'_'+k])-v)*f>=-tol
        require(ok(b),'inside state not eligible')
        if not ok(a):
            active.append(k)
    require(active,'unknown restriction')
    return '|'.join(active)


def audit(verify):
    evidence=w.source()
    states=csv_rows(REPORT/'edges.csv')
    labels={v['code']:v for v in csv_rows(REPORT/'outcomes.csv')}
    references={r['dataset']:r for r in csv_rows(ev.P22/'envelope.csv') if r['group']=='expanded'}
    occurrences={}
    for d in DS:
        for phase in ('cal','test'):
            query,z,x=read(d,phase)
            for sig in SIGNALS:
                for i,t in enumerate(z[sig]):
                    key=(sig,float(t))
                    require(key not in occurrences,'multiple tied image events')
                    r=query[i]
                    occurrences[key]=(d,phase,i,r,x)
    require(len(occurrences)==16399*len(SIGNALS),'event coverage')
    details=[]
    for e in states:
        sig,k=e['signal'],e['arm']
        d,p,i,r,x=occurrences[sig,float(e['bound'])]
        c=references[d]
        rule=dict(ap=float(c['ap'])) if d=='KSDD2' else dict(
              micro_tp=int(c['micro']),fp=int(c['fp']),auroc=float(c['auroc']))
        outside,inside=(labels[e[a]] for a in ('outside','inside'))
        for other in DS:
            if other!=d:
                require(all(outside[other+'_'+m]==inside[other+'_'+m] for m in s.rs.METRICS),'nonlocal change')
        a,b=g.PROBES[k]['low'],g.PROBES[k]['high']
        lower,higher=float(x[a][i]),float(x[b][i])
        require(lower!=higher,'no crossing')
        details.append(dict(row=e['row'],signal=sig,arm=k,side=e['side'],bound=e['bound'],
           dataset=d,category=r['category'],phase=p,order=i,key_sha=sha256(r['id'].encode()).hexdigest(),
           population=classify(r['gold'],r.get('micro',False)),low_endpoint=a,high_endpoint=b,
           low_score=lower,high_score=higher,lost=e['lost'],restrictions=describe((outside,inside),rule,d)))
    checked_csv(REPORT/'events.csv',details,verify)
    frequencies=[]
    for key in ('phase','population','category','restrictions','key_sha'):
        for d in DS:
            vals=[v for v in details if v['dataset']==d]
            for name,n in Counter(v[key] for v in vals).most_common():
                hits=[r for r in vals if r[key]==name]
                frequencies.append(dict(dataset=d,feature=key,value=name,edges=n,
                     signals=len({r['signal'] for r in hits}),arms=len({r['arm'] for r in hits}),
                     unique_inputs=len({r['key_sha'] for r in hits})))
    checked_csv(REPORT/'event_counts.csv',frequencies,verify)
    print(len(details),len({d['key_sha'] for d in details}),Counter((d['dataset'],d['phase']) for d in details),
        Counter(r['restrictions'] for r in details),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    opt=cli.parse_args()
    install()
    audit(opt.verify)
