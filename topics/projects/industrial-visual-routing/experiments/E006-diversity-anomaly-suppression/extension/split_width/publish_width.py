"""P20. Publish the complete 12-by-14-by-14 surface with selection and omission checks."""
import argparse
from types import SimpleNamespace
import numpy as np

from common6 import ALL,DS,require
from analysis6 import keyed
import width_assess as report
from width_assess import diag,p,study
import additional_tables as emit

HISTORY=(*emit.PAST,'transmission','equal_support','risk_proxy','consensus')
K=('micro_tp','fp','tp','auroc','ap','micro_tp_at_05')
STORE=('occupancy','contributions','bands','attribution','screens','limits')


def omission(ds,stamp):
    if ds=='KSDD2':
        return {a:(0,0) for a in p.PATHS}
    arms=diag.CONTROLS+p.PATHS
    data=keyed(emit.rs.read(report.NAME+ds,'by_product',stamp),'category','arm')
    cats=sorted({k for k,_ in data})
    m,f,u=[np.array([[float(data[c,a][k]) for a in arms] for c in cats])
           for k in ('micro_tp','fp','auroc')]
    n=len(diag.CONTROLS)
    count=np.zeros(len(p.PATHS),np.int64)
    for j in range(len(cats)):
        a,b,z=m.sum(0)-m[j],f.sum(0)-f[j],np.delete(u,j,axis=0).mean(0)
        count+=(a[n:]>a[:n].max())&(b[n:]<=b[:n].min())&(z[n:]>=z[:n].max()-1.e-14)
    return {a:(int(x),len(cats)) for a,x in zip(p.PATHS,count,strict=True)}


def combine(tabs,scores,stamp):
    assignments=keyed(tabs['assignments'],'arm')
    tests=keyed(tabs['screens'],'dataset','arm')
    parts=keyed(tabs['attribution'],'dataset','arm')
    radii=keyed(tabs['limits'],'dataset','family','metric')
    seen={}
    for d in DS:
        q=scores[d]
        omit=omission(d,stamp)
        for a in p.PATHS:
            spec=p.DESIGN[a]
            ctx=spec['context']
            ref=p.ORIGINS[ctx]
            reverse=p.SEEN[ctx,spec['high'],spec['low']]
            u=tests[d,a]
            row=dict(dataset=d,**spec,new=assignments[a]['new'],original=ref,reversed=reverse)
            for variant,prefix in (('',''),('ONLY_','offset_'),('REM_','removed_')):
                for k in K:
                    row[prefix+k]=float(q[variant+a][k])
            for k in ('AP192_strict',p.P3+'_strict','cross_epsilon'):
                row[k.replace(p.P3,'previous')]=int(q[a][k])
            for k in K:
                row['d_origin_'+k]=row[k]-float(q[ref][k])
                row['d_reverse_'+k]=row[k]-float(q[reverse][k])
            for k,v in parts[d,a].items():
                if k not in ('dataset','arm'):
                    row[k]=float(v)
            for k in ('screen','strict','eps_all_count','micro_margin','false_margin','auroc_margin','ap_margin'):
                row[k]=float(u[k])
            for k,margin in (('micro_tp','micro_margin'),('fp','false_margin'),
                               ('auroc','auroc_margin'),('ap','ap_margin')):
                row['joint_lower_'+k]=row[margin]-float(radii[d,'all_controls',k]['radius'])
            passed=0
            for r in diag.CONTROLS:
                if d=='KSDD2':
                    value=row['ap']>float(q[r]['ap'])
                else:
                    value=(row['micro_tp']>float(q[r]['micro_tp']) and row['fp']<=float(q[r]['fp'])
                           and row['auroc']>=float(q[r]['auroc'])-1.e-14)
                passed+=value
            row['controls_passed']=passed
            row['omit_pass'],row['omit_n']=omit[a]
            require(abs(row['actual_ap']-row['ap'])<1.e-12 and
                    abs(row['ap']-row['direct_ap']-sum(row[k+s] for k in ('within_','cross_')
                                                       for s in ('low','high')))<1.e-12
                    and (passed==len(diag.CONTROLS))==bool(row['screen']),'control mismatch')
            tabs['curves'].append(row)
            seen[d,a]=row
    for a in p.PATHS:
        rows=[seen[d,a] for d in DS]
        strict=all(r['screen'] for r in rows)
        both=all(r['screen'] for r in rows[:2])
        stable=all(r['eps_all_count']==9 for r in rows[:2])
        omitted=all(r['omit_pass']==r['omit_n'] for r in rows[:2])
        out=dict(**p.DESIGN[a],new=assignments[a]['new'],common=int(strict),both=int(both),
                 stable=int(strict and stable),omit=int(strict and omitted))
        for d,r in zip(DS,rows,strict=True):
            for k in (*K,'controls_passed','eps_all_count','omit_pass'):
                out[d+'_'+k]=r[k]
        tabs['common'].append(out)
    require(len(tabs['common'])==2352 and len(tabs['curves'])==7056
            and len(tabs['occupancy'])==28*12*28,'width inventory')


def publish(verify):
    study.install()
    stamp=study.check()
    ids=emit.identity(study,stamp,'P20',HISTORY)
    known=keyed(ids,'arm')
    require(not any(int(known[k]['new']) for k in p.CHECKS),'P9b witness marked new')
    focus=[*p.ORIGINS,*report.FOCUS,*diag.CONTROLS]
    for i in range(len(p.SETTINGS)):
        for lo,hi in [(16,4),(4,16),(1,4),(4,1),(0,0),('flat','flat')]:
            focus.append(p.SEEN[i,lo,hi])
    # P3 occurs inside the tensor. Preserve all 2,352 candidates for the post-hoc scans.
    interface=SimpleNamespace(**vars(p))
    interface.PATHS=(p.P3,*p.PATHS)
    view=SimpleNamespace(p=interface,NAME=report.NAME,families=report.families,contrasts=report.contrasts)
    tabs,q=emit.standard(view,stamp,ids,focus,STORE)
    # The general helper prepends a historical reference to its cross table.
    require(tabs['cross'][0]==tabs['cross'][1+p.PATHS.index(p.P3)],'reference duplication')
    del tabs['cross'][0]
    combine(tabs,q,stamp)
    require(study.check()==stamp,'P20 sources')
    emit.save(tabs,p.OUT,verify)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    publish(parser.parse_args().verify)
