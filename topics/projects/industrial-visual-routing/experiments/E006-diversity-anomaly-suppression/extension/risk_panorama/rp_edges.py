"""Identify the visual switches at both edges of each complete interval."""
from argparse import ArgumentParser
from collections import Counter
import numpy as np
import rp_summary as rs
from rp_data import (co, hf, DS, V, M, K, OUT, RISKS, CHUNKS, REF, p, pr, ev, study, fields,
            hashfile, load, checked_csv, csv_rows, require, install, TOL, keyset)
from common6 import cohort

DEST=OUT/'edges'


def status(i,replay,part,dirs,passes):
    state,axis,values=replay
    j=int(np.searchsorted(state,i))
    require(j<len(state) and state[j]==i,'matched joint state')
    n=values[j]
    result=dict(state=i,t=axis[i],wins=int(int(n[3]).bit_count()),readings=int(int(n[2]).bit_count()))
    ok=passes.get(i)
    for k,g in enumerate(co.FILTERS):
        result[g]=int(ok[k])if ok is not None else 0
    require((result['wins']==24)==bool(result['raw']) and
            (result['readings']==12)==bool(result['all12']),'passing status')
    for d in DS:
        ct,y,ax=part[d]
        u=np.searchsorted(ax,axis[i])
        result.update({d+'_'+k:v for k,v in zip((*co.DESCRIPTION,*co.RANKS),np.r_[ct[u],y[u]],strict=True)})
        if d in (V,M):
            hold=dirs[d].get(i)
            result[d+'_omitted']=int(hold.sum())if hold is not None else ''
    return result


def point(s,stamp,meta,raw,heads,maps):
    name=s['signal']
    lo,hi=[hf.ARMS.index(s[k])for k in ('low','high')]
    root,rec,z,axes=rs.overlap.header(name,stamp)
    ix=int(s['row'])
    a,b=next((a,b) for a,b in CHUNKS if a<=ix<b)
    _,f=rs.overlap.piece(root,rec,a,b)
    first,last=int(s['first']),int(s['last'])
    target=float(s['midpoint'])
    require(z[first-1]==float(s['left']) and z[last]==float(s['right']),'adjacent states')
    state=np.arange(np.searchsorted(z,target-.15),np.searchsorted(z,target+.15)+1)
    require(state[0]<first and state[-1]>last,'interior')
    j=ix-a
    with f:
        states=f['state'][f['line']==j]
        flags={int(t):v for t,v in zip(states,f['diagnoses'][f['line']==j],strict=True)}
        held={d:{int(t):v for t,v in zip(states,pr.rs.ok(f[d+'_held'][f['line']==j]),strict=True)}
              for d in (V,M)}
        loc=np.searchsorted(f['joint_first'],state+j*len(z),side='right')-1
        replay=(state,z,f['joint_values'][loc])
        part={d:(f[d+'_counts'][j],f[d+'_rank'][j],axes[d])for d in DS}
    curve={int(t):status(t,replay,part,held,flags)for t in state}
    require([t for t,u in curve.items()if u[rs.MAIN]]==list(range(first,last+1)),'complete interval')
    pairs=[]
    identities=[]
    labels={V:'VisA',M:'MVTec',K:'KSDD2'}
    for edge,best,other in (('lower',first,first-1),('upper',last,last+1)):
        origin,outer=curve[best],curve[other]
        switch=z[min(best,other)]
        n=len(identities)
        active=set()
        for ph in ('cal','test'):
            for d in DS:
                rows=heads[ph,d]
                risk=maps[ph,d][RISKS.index(name)]
                require(keyset(rows)==meta[d][ph]and len(rows)==len(risk),'row identities')
                for g in np.flatnonzero(risk==switch):
                    row=rows[g]
                    cat=row['category']
                    one=raw[d][cat]
                    col=one[3 if ph=='cal'else 4]
                    ci,ti=one[6:8]
                    k=int(np.searchsorted(ci if ph=='cal'else ti,g))
                    require((ci if ph=='cal'else ti)[k]==g,'product offset')
                    pred=[]
                    for r in (origin,outer):
                        h=maps['cal',d][RISKS.index(name),ci]>=r['t']
                        x=np.where(h,one[3][:,hi],one[3][:,lo])
                        cutoff=np.sort(x)[(95*len(x)+99)//100-1]
                        arm=hi if risk[g]>=r['t'] else lo
                        score=float(col[k,arm])
                        pred.append((arm,score,cutoff,int(score>cutoff)))
                    (x1,u1,c1,b1),(x2,u2,c2,b2)=pred
                    require(x1!=x2,'real move')
                    active.add(d)
                    y='normal'if not row['gold']else'micro'if row.get('micro')else'other'
                    identities.append(dict(edge=edge,switch=switch,dataset=d,phase=ph,category=cat,
                        truth=y,row=int(g),product_row=k,inside_arm=hf.ARMS[x1],outside_arm=hf.ARMS[x2],
                        inside_score=u1,outside_score=u2,inside_cut=c1,outside_cut=c2,
                        inside_alarm=b1 if ph=='test'else'',outside_alarm=b2 if ph=='test'else''))
        require(n<len(identities),'no switch')
        failures=[]
        for d in (V,M):
            if other in held[d]:
                failures.extend(d+'_'+k for k,v in zip(raw[d],held[d][other],strict=True)if not v)
        missed=[r for r in ('raw','all12','spare','iso','omit27')if not outer[r]]
        require(missed and all(origin[r]for r in missed),'edge loss')
        pairs.append(dict(edge=edge,switch=switch,images=len(identities)-n,libraries='+'.join(sorted(active)),
                    failures='+'.join(missed),failed_deletions='+'.join(failures),
                    **{'in_'+k:v for k,v in origin.items()},**{'out_'+k:v for k,v in outer.items()}))
    return list(curve.values()),pairs,identities


def main(verify):
    install()
    stamp=rs.c.check()
    token=study.check()
    rows=csv_rows(OUT/'segments/complete.csv')
    raw,_,meta,*_=hf.evidence()
    maps={(ph,d):fields(ph,d,token)for d in DS for ph in ('cal','test')}
    heads={k:cohort(k[1],k[0])[1]for k in maps}
    outputs=[[],[],[]]
    for i,s in enumerate(rows):
        key=dict(case=f'WP{i+1:05d}',signal=s['signal'],arm=s['arm'],midpoint=s['midpoint'])
        for table,records in zip(outputs,point(s,stamp,meta,raw,heads,maps),strict=True):
            table.extend({**key,**r}for r in records)
    require(len(outputs[1])==len(rows)*2 and stamp==rs.c.check(),'both edges')
    for k,values in zip(('curve','changes','images'),outputs,strict=True):
        data=checked_csv(DEST/(k+'.csv'),values,verify)
        require(data['bytes']<4900000,'oversize')
        print(k,data,flush=True)
    print(Counter((r['dataset'],r['phase'],r['truth'])for r in outputs[2]))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
