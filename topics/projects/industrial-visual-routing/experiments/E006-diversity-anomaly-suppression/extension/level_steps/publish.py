"""P20e. Verify all registered estimates and contrasts before publishing compact views."""
import argparse
from statistics import mean
from collections import defaultdict
from itertools import product
import step_assess as job
from step_assess import s,p,rs
from verification.archived import install
from common6 import R,DS,require,load,hashfile,run_dir
from analysis6 import checked_csv,keyed


def equal(x,y):
    return abs(float(x)-float(y)) < 1.e-12


def check_diffs(rows,q):
    summary=[]
    functions={key:{a:[(a,1.),(b,-1.)] for a,b in v} for key,v in s.pairs().items()}
    functions.update({k:dict(v) for k,v in s.interactions().items()})
    groups=defaultdict(list)
    for row in rows:
        k=row['metric']
        g=row['group']
        a=row.get('arm') or row['contrast']
        terms=functions[g][a]
        if 'arm' in row:
            require(terms[1][0]==row['reference'] and int(row['joint_valid'])==2000,'paired match')
        delta=sum(float(q[arm][k])*mult for arm,mult in terms)
        radius=float(row['radius'])
        require(equal(row['delta'],delta) and equal(row['joint_low'],delta-radius)
                and equal(row['joint_high'],delta+radius) and int(row['valid'])==2000
                and int(row['family'])==len(functions[g]),'contrast drift')
        groups[g,k].append((a,row))
    for g,k in product(functions,rs.METRICS):
        vals=groups[g,k]
        n=len(functions[g])
        require(len(vals)==n and set(dict(vals))==set(functions[g]),'incomplete group')
        summary.append(dict(dataset=vals[0][1]['dataset'],group=g,metric=k,n=n,
                    positive=sum(float(r['delta'])>1.e-12 for a,r in vals),
                    negative=sum(float(r['delta'])< -1.e-12 for a,r in vals),
                    above=sum(float(r['joint_low'])>0 for a,r in vals),
                    below=sum(float(r['joint_high'])<0 for a,r in vals)))
    require(len(rows)==sum(x['n'] for x in summary),'unassigned rows')
    return summary


def build(d,stamp):
    tag='steps-assess-'+d
    path=run_dir(tag)/'report/accepted.json'
    rec=load(path)
    src=[dict(dataset=d,table=k,path=(path.parent/(k+'.csv')).relative_to(R),
              receipt=path.relative_to(R),receipt_sha256=hashfile(path),**meta)
         for k,meta in rec['files'].items()]
    require(len(src)==11 and all(hashfile(R/r['path'])==r['sha256'] for r in src),'table receipt')
    t={k:rs.read(tag,k,stamp) for k in ('quality','priors','credit','screens','limits','intervals','pairs','triple')}
    q,pr,c,b=(keyed(t[k],'arm') for k in ('quality','priors','credit','screens'))
    require(set(q)==set(pr)==set(p.ARMS) and set(c)==set(p.ARMS[64:]) and set(b)==set(p.PATHS),'inventory')
    t['summary']=check_diffs(t['intervals']+t['pairs']+t['triple'],q)
    t['source_tables']=src
    t['central']=[]
    t['screen_rates']=[]
    for signal,mode,mask in product(p.SOURCE,p.L4,p.MASKS):
        arms=[p.SEEN[sig,k,cut,mask] for sig,k,cut in p.GROUPS if sig==signal and k==mode]
        context=dict(dataset=d,signal=signal,mode=mode,mask=mask)
        t['screen_rates'].append(dict(**context,n=len(arms),
                                screen=sum(int(b[a]['screen']) for a in arms),
                                strict=sum(int(b[a]['strict']) for a in arms)))
        for prefix in s.PRE:
            agg=defaultdict(list)
            for a in arms:
                cut=p.DESIGN[a]['threshold']
                ref=p.SEEN[signal,mode,cut,0]
                a=prefix+a
                ref=prefix+ref
                require(equal(float(c[a]['low'])+float(c[a]['high']),q[a]['ap']),'AP partition')
                for label,key in (('micro','micro_tp'),('normal','fp'),('positive','tp')):
                    require(equal(int(c[a][label+'_up'])-int(c[a][label+'_down']),
                            float(q[a][key])-float(q[ref][key])),'count transfer')
                if 1.<=cut<=3.:
                    for table,keys in ((q,rs.METRICS),(c,('low','high')),
                            (pr,tuple(f'pi_{int(v*1000)}' for v in s.PIS))):
                        for key in keys:
                            agg[key].append(float(table[a][key])-float(table[ref][key]))
                    for key in ('micro_up','micro_down','normal_up','normal_down'):
                        agg[key].append(int(c[a][key]))
            require(all(len(v)==15 for v in agg.values()) and agg,'central levels')
            t['central'].append(dict(**context,variant=prefix or 'raw',n=15,
                                 **{k:mean(v) for k,v in agg.items()}))
    return t


def main(verify):
    install()
    stamp=job.check()
    totals=defaultdict(list)
    flags={}
    for d in DS:
        tables=build(d,stamp)
        for k,rows in tables.items():
            info=checked_csv(s.OUT/d/(k+'.csv'),rows,verify)
            require(info['bytes']<5000000,'table too large')
            if k in ('source_tables','summary','central','screen_rates','limits'):
                totals[k].extend(rows)
        flags[d]=keyed(tables['screens'],'arm')
        print(d,len(tables['quality']),len(tables['intervals']),len(tables['pairs']),len(tables['triple']))
    for a in p.PATHS:
        hits={d:int(flags[d][a]['screen']) for d in DS}
        totals['joint'].append(dict(**p.DESIGN[a],**hits,all_three=int(all(hits.values()))))
    for k,rows in totals.items():
        print(k,checked_csv(s.OUT/(k+'.csv'),rows,verify))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    main(ap.parse_args().verify)
