"""Cross-check the complete tables and expose named positions from the P34 paired results."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
import numpy as np
import su_ranges as ranges
from su_ranges import (a,ix,h,pp,DS,REF,OUT,scan,hashfile,require,finite,position)

PROOF=h.ROOT/'report.json'
KEYS=('su_results.py','su_ranges.py','su_population.py','../operations/paired_panels.py')
BASE=('counts','rank','minimum')


def spec():
    return dict(code={f:hashfile(h.HERE/f)for f in KEYS},ranges=hashfile(ranges.ROOT/'accepted.json'))


def source():
    mark,x=ranges.read()
    r=pp.Population(x['loc'],x['slots'],x['counts'])
    r.grid=scan.open_grid()
    r.route,r.high,r.upper=x['route'],x['n_high'],x['n_upper']
    r.diffuse=r.high-r.upper
    r.uaxis=r.grid[2][h.CP]
    r.z,r.u=np.divmod(r.axis,len(r.uaxis))
    require(np.array_equal(r.shared,x['score'])and np.array_equal(r.weak,x['weak'])and
            np.array_equal(r.radius,x['radius'])and np.array_equal(r.robust,x['strict_width'])and
            r.summary(r.pos)==mark['summary'] and np.all(r.high>=r.upper),'P34 population check')
    r.labs=h.labels()
    r.jobs=scan.tasks(r.grid[2])
    r.offset=np.searchsorted(r.axis,[h.RISK.index(z)*len(r.uaxis)+a0 for z,a0,_ in r.jobs])
    r.native=np.zeros((len(h.RISK),len(r.uaxis),len(h.LINES),len(h.FIELDS)),np.uint16)
    for ji,(z,l,u)in enumerate(r.jobs):
        v=scan.read(r.grid,r.jobs[ji],('counts',))['counts']
        r.native[h.RISK.index(z),l:u]=v
        q=int(r.offset[ji+1])if ji+1<len(r.jobs)else r.n
        require(v[:,:,h.FIELDS.index('spare_iso_omit')].sum()==q-int(r.offset[ji]),'tile alignment')
    require([r.grid[1]['counts'][k]for k in h.FIELDS]==r.native.sum((0,1,2)).tolist(),'native full counts')
    r.against=[]
    for j,d in enumerate(DS):
        rec,w=a.joint.read(d,('counts','against'))
        require(np.array_equal(w['counts'][r.slots[:,j]],r.counts[:,j]),'paired source')
        r.against.append(w['against'])
    print('source',r.n,len(r.first),r.weak.max(),flush=True)
    return r


def native(v):
    return {k:int(x)for k,x in zip(h.FIELDS,v.reshape(-1,len(h.FIELDS)).sum(0),strict=True)}


def panels(r):
    for z,risk in enumerate(h.RISK):
        x=r.pos[r.z==z]
        for line in [-1,*range(len(h.LINES))]:
            if line==-1:
                ids,v,arm=x,r.native[z],'all'
            else:
                ids,v,arm=x[r.line[x]==line],r.native[z,:,line],r.labs[line]['arm']
            row=native(v)
            require(row['spare_iso_omit']==len(ids),'native panel')
            fields={}
            if len(ids):
                strong=ids[r.weak[ids]>1000]
                fields=dict(routes=len(np.unique(r.route[ids])),strict_routes=len(np.unique(r.route[strong])),
                        no_B=int((r.diffuse[ids]==0).sum()),min_H=int(r.high[ids].min()),max_H=int(r.high[ids].max()),
                        min_U=int(r.upper[ids].min()),max_U=int(r.upper[ids].max()),
                        min_B=int(r.diffuse[ids].min()),max_B=int(r.diffuse[ids].max()),
                        eligible_u=len(np.unique(r.u[ids])),eligible_t=len(np.unique(r.state[ids])),
                        strict_u=len(np.unique(r.u[strong])),strict_t=len(np.unique(r.state[strong])))
            yield dict(risk=risk,line=line,arm=arm,states=v.size//len(h.FIELDS)*len(r.grid[2][risk]),
                       **row,**fields,**r.summary(ids))


def intervals(r):
    for i,j in zip(*r.majority,strict=True):
        z,line,u=int(r.z[i]),int(r.line[i]),int(r.u[i])
        t=r.grid[2][h.RISK[z]]
        cells=r.pos[i:j+1]
        yield dict(risk=h.RISK[z],arm=r.labs[line]['arm'],line=line,u_bin=u,first=int(i),last=int(j),
                   u_open=finite(r.uaxis[u-1])if u else '-inf',u_closed=finite(r.uaxis[u]),
                   t_open=finite(t[r.state[i]-1])if r.state[i] else '-inf',t_closed=finite(t[r.state[j]]),
                   routes=len(np.unique(r.route[cells])),**r.summary(cells))


def samples(r):
    yield 'all',r.pos
    yield 'distinct',r.first
    strict=r.pos[r.weak>1000]
    yield 'strict',strict
    yield 'strict_drop_both',strict[r.strong[strict]>0]
    yield 'maxima',r.pos[r.weak==r.weak.max()]


def controls(r,idx):
    for j,d in enumerate(DS):
        freq=np.bincount(r.slots[idx,j],minlength=len(r.against[j]))
        for k,name in enumerate(REF):
            x=r.against[j][:,k]
            hist=np.bincount(x,weights=freq,minlength=2001).astype(np.int64)
            support=np.flatnonzero(hist)
            yield dict(dataset=d,control=name,positions=len(idx),lowest=int(support[0]),peak=int(support[-1]),
                       median_lower=int(np.searchsorted(hist.cumsum(),(len(idx)+1)//2)),
                       mean=float(hist@np.arange(len(hist))/len(idx)),strict=int(hist[1001:].sum()))


def selections(r,panels):
    picks=defaultdict(list)
    for i in np.flatnonzero(r.weak==r.weak.max()):
        picks[int(i)].append(('maximum','',''))
    for row in panels:
        if row['positions']:
            picks[int(row['best_position'])].append(('panel-'+str(row['line']),'',''))
    for row in h.csv_rows(OUT/'rectangles.csv'):
        if int(row['over']) in (-1,950,1000,1020,1040,1060):
            picks[int(row['simple'])].append(('simple-'+row['method']+'-'+row['scope']+'-'+row['over'],
                                               float(row['u']),float(row['t'])))
    for z in range(3):
        for line in range(len(h.LINES)):
            for u in (.425,.43,.435,.435696935861624,.44,.445,.45):
                for t in (1.,1.15,1.16,1.2,1.225,1.25,1.275,1.3,1.4):
                    i=position(r,z,line,u,t)
                    if i>=0:
                        picks[i].append(('decimal',u,t))
    return picks


def cases(r,picks):
    prev=-1
    for i in sorted(picks):
        ji=int(np.searchsorted(r.offset,i,side='right'))-1
        if ji!=prev:
            fields=['line','state','u']+[d+'_'+k for d in DS for k in BASE if k!='minimum'or d!=h.K]
            x=scan.read(r.grid,r.jobs[ji],fields)
            prev=ji
        offset=i-int(r.offset[ji])
        z,line,u,s=map(int,(r.z[i],r.line[i],r.u[i],r.state[i]))
        t=r.grid[2][h.RISK[z]]
        require((line,s,u)==tuple(int(x[k][offset])for k in ('line','state','u')),'winner source')
        obs={}
        for d in DS:
            scores=np.r_[x[d+'_counts'][offset],x[d+'_rank'][offset]]
            obs.update({d+'_'+name:float(v)for name,v in zip(a.METRICS,scores,strict=True)})
            if d!=h.K:
                obs.update({d+'_min_'+k:float(v)for k,v in zip(('micro','fp','auc'),x[d+'_minimum'][offset],strict=True)})
        for tag,v,g in picks[i]:
            if v!='':
                require(position(r,z,line,v,g)==i,'simple representative lookup')
            yield dict(sample=tag,risk=h.RISK[z],line=line,arm=r.labs[line]['arm'],u=v,t=g,
                       u_open=finite(r.uaxis[u-1])if u else '-inf',u_closed=finite(r.uaxis[u]),
                       t_open=finite(t[s-1])if s else '-inf',t_closed=finite(t[s]),H=int(r.high[i]),
                       U=int(r.upper[i]),B=int(r.diffuse[i]),route=int(r.route[i]),**r.record(i),**obs)


def publish(verify):
    settings=spec()
    r=source()
    fields={}
    def save(k,rows):
        pp.public(OUT,k,rows,verify,fields,part=2400)
        print(k,flush=True)
    groups=list(panels(r))
    save('panels',groups)
    save('population',[dict(sample=k,routes=len(np.unique(r.route[j])),**r.summary(j))for k,j in samples(r)])
    save('majority',intervals(r))
    save('thresholds',r.thresholds())
    save('facets',(dict(sample=k,**x)for k,j in samples(r)for x in r.facets(j)))
    save('controls',(dict(sample=k,**x)for k,j in samples(r)for x in controls(r,j)))
    picks=selections(r,groups)
    save('representatives',cases(r,picks))
    save('control_points',(dict(position=i,dataset=d,**dict(zip(REF,map(int,r.against[j][r.slots[i,j]]),strict=True)))
                       for i in sorted(picks)for j,d in enumerate(DS)))
    require(spec()==settings,'P34 inputs changed')
    h.s.rs.fixed(PROOF,dict(spec=settings,tables=fields),verify)
    print('accepted',verify,len(fields),len(picks),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    h.install()
    publish(args.verify)
