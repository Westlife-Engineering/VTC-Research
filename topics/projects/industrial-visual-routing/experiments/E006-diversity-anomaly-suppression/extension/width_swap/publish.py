"""P20c. Project the exact crossed score diagnostics and all uncertainty into small tables."""
import argparse
import itertools
from statistics import mean
from pathlib import Path
import swap as s
import swap_assess as study
from verification.archived import install
from common6 import DS,require,load,hashfile,run_dir,R
from analysis6 import checked_csv,keyed
import route_statistics as rs

PAIRS=s.pairs()
N=len(s.WIDE)
METRICS=tuple(rs.METRICS)
COUNTS=dict(H='hard',W='wide',R='residual',B='offset')


def same(x,y):
    return abs(float(x)-float(y))<1.e-12


def summarize(d,stamp):
    read=lambda k:rs.read(s.tag(d),k,stamp)
    q=keyed(read('quality'),'arm')
    credit=keyed(read('credit'),'arm')
    require(set(q)==set(s.ARMS) and set(credit)==set(s.WIDE),'inventory')
    tables={}
    arms=[]
    ref=['micro_tp','fp','tp','auroc','ap','micro_tp_at_05','micro_lower','fp_lower',
         'micro_upper','fp_upper','AP192_strict','cross_epsilon']
    for a in s.ARMS[s.N0:]:
        r=q[a]
        base=a if a.startswith('SW') else a[2:]
        role=('W' if base in s.HARD else 'H') if base==a else a[0]
        row=dict(s.p.DESIGN[base],arm=a,kind=COUNTS[role],dataset=d)
        arms.append(dict(**row,**{k:float(r[k]) for k in ref}))
    tables['quality']=arms
    for a,row in credit.items():
        for k,arm in s.names(a).items():
            require(same(q[arm]['ap'],row['ap_'+k]),'AP endpoint')
        for k in ('low','within','across','ap'):
            require(same(row[k+'_effect'],float(row[k+'_W'])-float(row[k+'_H'])) and
                    same(row[k+'_effect'],float(row[k+'_residual'])+float(row[k+'_offset'])),'AP equations')
    tables['credit']=[dict(**s.p.DESIGN[a],**{k:r[k] for k in r if k!='arm'}) for a,r in credit.items()]
    verify=set()
    sources={k:[] for k in METRICS}
    for group in ('intervals',*s.TERMS):
        table=read(group)
        for r in table:
            k=r['metric']
            g=r['group']
            a=r['contrast'] if group!='intervals' else r['arm'].removeprefix('R_').removeprefix('B_')
            parts=s.names(a)
            if group=='intervals':
                l,h=g.split('_')
                require(r['arm']==parts[l] and r['reference']==parts[h],'pair mismatch')
                v=float(q[r['arm']][k])-float(q[r['reference']][k])
            else:
                require(g==group,'family')
                v=sum(float(q[m][k])*w for m,w in zip(parts.values(),s.TERMS[g],strict=True))
                if k=='ap':
                    require(same(v,credit[a]['ap_'+g]),'AP contrast')
            require(int(r['family'])==N and int(r['valid'])==2000 and same(r['delta'],v)
                    and same(r['joint_low'],v-float(r['radius'])) and
                    same(r['joint_high'],v+float(r['radius'])),'contrast witness')
            verify.add((a,k,g))
            row=dict(dataset=d,arm=a,contrast=g)
            sources[k].append(dict(**row,**{key:r[key] for key in
                                  ('delta','low','high','joint_low','joint_high','valid','family')}))
    groups=tuple(PAIRS)+tuple(s.TERMS)
    require(verify==set(itertools.product(s.WIDE,METRICS,groups)) and
            sum(map(len,sources.values()))==len(verify),'incomplete results')
    summary=[]
    for k,data in sources.items():
        tables['intervals_'+k]=data
        for g in groups:
            t=[r for r in data if r['contrast']==g]
            summary.append(dict(dataset=d,metric=k,contrast=g,n=len(t),
                positive=sum(float(r['delta'])>1.e-12 for r in t),
                negative=sum(float(r['delta'])< -1.e-12 for r in t),
                above=sum(float(r['joint_low'])>0 for r in t),
                below=sum(float(r['joint_high'])<0 for r in t)))
    tables['summary']=summary
    counts=[]
    for w in s.p.W[1:]:
        for low in ('all',1.):
            a=[r for r in tables['credit'] if r['high']==w and (low=='all' or r['low']==low)]
            require(len(a)==(168 if low=='all' else 12),'width coverage')
            for item in ('low','within','across','ap'):
                for mode in ('W','B','R'):
                    v=[float(r[item+'_'+mode])-float(r[item+'_H']) for r in a]
                    counts.append(dict(dataset=d,low=low,high=w,component=item,mode=mode,n=len(a),
                          positive=sum(z>1.e-12 for z in v),negative=sum(z< -1.e-12 for z in v),
                          mean=mean(v),minimum=min(v),maximum=max(v)))
    tables['widths']=counts
    path=run_dir(s.tag(d))/'report/accepted.json'
    rec=load(path)
    tables['source_tables']=[dict(dataset=d,table=k,path=(path.parent/(k+'.csv')).relative_to(R),
             receipt=path.relative_to(R),receipt_sha256=hashfile(path),**info) for k,info in rec['files'].items()]
    for r in tables['source_tables']:
        require(hashfile(R/r['path'])==r['sha256'],'unpublished source drift')
    return tables


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',choices=DS)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    stamp=study.check()
    totals={}
    for d in ((args.dataset,) if args.dataset else DS):
        tabs=summarize(d,stamp)
        for k,rows in tabs.items():
            rec=checked_csv(s.OUT/d/(k+'.csv'),rows,args.verify)
            require(rec['bytes']<5000000,'oversized table')
        for k in ('summary','widths','source_tables'):
            totals.setdefault(k,[]).extend(tabs[k])
        print(d,len(tabs),len(tabs['quality']),len(tabs['credit']),flush=True)
    if not args.dataset:
        for k,t in totals.items():
            print(k,checked_csv(s.OUT/(k+'.csv'),t,args.verify))


if __name__=='__main__':
    main()
