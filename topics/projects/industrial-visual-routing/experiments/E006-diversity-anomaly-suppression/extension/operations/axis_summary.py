"""P30/31/32. Calibrated joint comparison on every full point, including tied outputs."""
from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
import axis_replay as ar
import paired_panels as pp
from common6 import require,load,hashfile,run_dir
from paired_panels import DS,FIELDS

SCRIPT=('axis_summary.py','paired_panels.py','test_paired_panels.py')


def number(x):
    return float(x) if np.isfinite(x) else ('+inf' if x>0 else '-inf')


def factors(stage,t):
    if stage=='P30':
        axes=[dict(axis=k,risk=z,cp=c,rule=mode,value=h) for k,(mode,z,c,h)in zip(t.NAMES,t.SIGNALS,strict=True)]
        lines=[dict(arm=v['arm'],low=v['low'],upper=v['high'],other='',side='all',type=v['changes'])for v in t.roster()]
    else:
        axes=[dict(axis=k,risk=z,cp=c,rule=mode,value=h)for k,(z,c,mode,h)in zip(t.NAMES,t.SETTINGS,strict=True)]
        lines=[{k:v[k]for k in ['arm','low','upper','other','side','type']}for v in t.labels()]
    return axes,lines


def inputs(stage,t,ex,draw):
    stamp=ar.check(stage,t,ex,draw)
    require(tuple(t.DS)==DS and tuple(draw.FIELDS)==FIELDS,'paired specification')
    signed={}
    records={}
    for d in DS:
        rec,x=ar.reopen(t,d,stamp,draw,['loc','slots','owners','expected','least','counts','against','mask'])
        pp.verify_counts(x['counts'],x['against'],x['mask'],t.REF.index('AP192'),d==t.K)
        del x['mask']
        signed[d]=hashfile(run_dir(ar.name(t,d))/'accepted.json')
        require(len(x['counts'])==len(x['owners'])and
            np.array_equal(x['slots'][x['owners']],np.arange(len(x['owners']))),'output remap')
        records[d]=x
    loc=records[t.V]['loc']
    require(all(np.array_equal(r['loc'],loc)for r in records.values()),'three matched datasets')
    slots=np.column_stack([records[d]['slots']for d in DS])
    counts=np.stack([v['counts'][v['slots']]for v in records.values()],axis=1)
    return pp.Population(loc,slots,counts),records,signed


def boundaries(stage,t,ex,pop):
    grid,read=ar.source(stage,t,ex,False)
    start=np.empty(pop.n)
    stop=np.empty(pop.n)
    fixed=np.zeros((pop.n,len(t.LEVELS)),bool)
    levels=np.empty((len(t.NAMES),len(t.LEVELS)))
    width=np.empty(len(t.NAMES),np.int32)
    for j,key in enumerate(t.NAMES):
        left,right=np.searchsorted(pop.axis,[j,j+1])
        sel=slice(left,right)
        require(right-left==grid[key]['states'],'location count')
        x=read(key,['joint','thresholds','fixed_state','line','state','drop_fp','drop_both'])
        require(all(np.array_equal(pop.loc[sel,k],x[field])for k,field in
            enumerate(['line','state','drop_fp','drop_both'],1)),'signed labels')
        v=x['joint']
        s=x['state'].astype(np.int64)
        start[sel]=np.where(s,v[s-1],-np.inf)
        stop[sel]=v[s]
        fixed[sel]=s[:,None]==x['fixed_state'][None]
        levels[j]=x['thresholds']
        width[j]=len(v)
    require(np.all(start<stop),'nonempty location')
    return start,stop,fixed,levels,width


def intervals(pop,idx,detail):
    s,e=pp.ranges(pop.axis,pop.line,pop.state,idx)
    for a,b in zip(s,e,strict=True):
        best=pop.best(pop.pos[a:b+1])
        x=detail(a)
        y=detail(b)
        yield dict(axis=x['axis'],arm=x['arm'],line=x['line'],first=a,last=b,size=b+1-a,
            left=x['left'],right=y['right'],first_state=x['state'],last_state=y['state'],
            min_wins=pop.weak[a:b+1].min(),max_wins=pop.weak[best],mean_wins=pop.weak[a:b+1].mean(),
            best=best,drop_fp=pop.fp[a:b+1].sum(),drop_both=pop.strong[a:b+1].sum(),
            distinct=len(np.unique(pop.shared[a:b+1])))


def stratify(pop,axes,lines,choices):
    yield dict(factor='all',value='all'),pop.pos
    for field in ('fp','strong'):
        for value in (0,1):
            yield dict(factor=field,value=value),pop.pos[getattr(pop,field)==value]
    for tag,keys,values,code in [
         ('axis',('risk','cp','rule','value'),axes,pop.axis),('arm',('low','upper','other','side','type'),lines,pop.line)]:
        for key in keys:
            kinds=defaultdict(list)
            for j,r in enumerate(values):
                kinds[r[key]].append(j)
            for val,subset in kinds.items():
                yield dict(factor=tag+'_'+key,value=val),pop.pos[np.isin(code,subset)]
    for k,points in choices:
        yield dict(factor='registered_cut',value=k),points


def bridge(stage,t,pop,rows,axes,lines,choices,points):
    """Exactly reproduce prior paired readouts at the reused P29c anchors."""
    if stage=='P30':
        return []
    import rg_probe
    folder=t.HERE.parent/'tri_frontier/results'
    root=t.ROOT.parent/'tri_frontier/summaries'
    summary=load(root/'accepted.json')
    require(summary['order']==list(t.REF),'reference order')
    if stage=='P31':
        anchors=[(k,'',v) for k,v in rg_probe.CASES]
    else:
        anchors=t.WITNESS
    history={'H03':'MS0296','H04':'MS0296','H05':'MS0297','H06':'MS0298'}
    result=[]
    for key,signal,cut in anchors:
        block='combined/part-%03d.csv'%((int(key[2:])-1)//3500+1)
        path=folder/block
        require(hashfile(path)==summary['tables'][block]['sha256'],'old results')
        row=t.csv_rows(path)[(int(key[2:])-1)%3500]
        require(row['case']==key and (not signal or row['cell'].split('-')[0]==signal),'old case')
        h,c=row['cell'].split('-')
        line=[i for i,r in enumerate(lines)if all(r[k]==row[k]for k in ('low','upper','other','side'))]
        axis=[i for i,r in enumerate(axes)if r['risk']==history[h]and r['cp']==c and r['value']==float(row['t'])]
        require(len(axis)==len(line)==1,'bridge axes '+key)
        ids=dict(choices)[cut]
        matched=ids[(pop.line[ids]==line[0])&(pop.axis[ids]==axis[0])]
        require(len(matched)==1,'bridge state '+key)
        i=matched[0]
        for di,d in enumerate(DS):
            for j,f in enumerate(FIELDS[:3]if d==t.K else FIELDS[:7]):
                require(int(row[d+'_'+f])==pop.counts[i,di,j],'prior paired output '+key+' '+d+' '+f)
            for f,j in [('micro_tp',0),('fp',1),('auc',7),('ap',8)]:
                require(abs(float(row[d+'_'+f])-rows[d]['expected'][i,j])<=1.e-14,'prior point '+key)
        result.append(dict(case=key,z=cut,**points(i)))
    return result


def run(stage,verify=False,smoke=False):
    t,ex,columns,actions=ar.fold.binding(stage)
    t.install()
    import axis_draw as draw
    axes,lines=factors(stage,t)
    pop,rows,source=inputs(stage,t,ex,draw)
    print('validated joint outcomes',stage,pop.n,len(pop.first),pop.weak.max(),flush=True)
    left,right,fixed,levels,width=boundaries(stage,t,ex,pop)
    choices=[(v,pop.pos[fixed[:,i]])for i,v in enumerate(t.LEVELS)]
    def detail(k):
        a,b=pop.axis[k],pop.line[k]
        f=axes[a]
        c=lines[b]
        return dict(**f,line=int(b),**c,left=number(left[k]),right=number(right[k]),**pop.record(k))
    def points(k):
        result=detail(k)
        for d,r in rows.items():
            x=r['expected'][k]
            result.update({d+'_'+f:float(x[j]) for f,j in
                      [('micro',0),('fp',1),('tp',2),('auc',7),('ap',8),('micro05',9)]})
            if d!=t.K:
                result.update({d+'_min_'+f:float(r['least'][k,j])for j,f in enumerate(('micro','fp','auc'))})
        return result
    best=pop.best(pop.pos)
    high=pop.pos[pop.weak>1000]
    winner=pop.pos[pop.weak==pop.weak[best]]
    anchor=bridge(stage,t,pop,rows,axes,lines,choices,points)
    print('anchor',len(anchor),'strict',len(high),'peak',points(best),flush=True)
    if smoke:
        return
    registry={}
    dest=t.OUT/'paired'
    def table(key,data,chunk=3200):
        pp.public(dest,key,data,verify,registry,chunk)
    extra=(('all',pop.pos),('distinct',pop.first),('strict',high),('best',winner))
    table('panels',(dict(**scope,**pop.summary(ids))for scope,ids in stratify(pop,axes,lines,choices)))
    table('thresholds',pop.thresholds())
    table('facets',(dict(sample=kind,**v)for kind,ids in extra if len(ids)for v in pop.facets(ids)))
    table('bridge',anchor)
    table('observed_maxima',map(points,winner),2000)
    table('strict',map(points,high),2000)
    for k in ['best24','single_min','best21','AP192']:
        metric=pop.minima[k]
        ids=pop.pos[metric==metric.max()]
        table(k+'_summary',[dict(rule=k,representative=pop.best(ids),**pop.summary(ids))])
    def profiles(items,code,den):
        m=dict(pp.groups(code))
        for i,r in enumerate(items):
            yield dict(**r,opportunities=int(den[i]),**pop.summary(m.get(i,[])))
    table('axes',profiles(axes,pop.axis,len(lines)*width))
    table('directions',profiles(lines,pop.line,[width.sum()]*len(lines)))
    for key,ids in [('complete',pop.pos),('majority',high),('safer',high[pop.strong[high]>0])]:
        table(key+'_intervals',intervals(pop,ids,detail))
    table('registered',(dict(registered=v,threshold=levels[pop.axis[i],j],**points(i))
        for j,(v,values)in enumerate(choices)for i in values),1800)
    def best_for_each():
        for code,ids in pp.groups(pop.axis.astype(np.int64)*len(lines)+pop.line):
            w=pop.best(ids)
            yield dict(full_positions=len(ids),strict_positions=int((pop.weak[ids]>1000).sum()),**points(w))
    table('axis_arm',best_for_each(),1800)
    def individual():
        for j,k in enumerate(t.REF):
            by=np.column_stack([r['against'][r['slots'],j]for r in rows.values()])
            w=by.min(1)
            keep=pop.pos[w==w.max()]
            yield dict(control=k,full=pop.n,strict=int((w>1000).sum()),strict_distinct=int((w[pop.first]>1000).sum()),
                 peak=int(w.max()),ties=len(keep),median=float(np.median(w)),position=pop.best(keep),
                 **{d+'_at_primary':int(by[best,k])for k,d in enumerate(DS)})
    table('controls',individual())
    require(sum(v['rows']for k,v in registry.items()if k=='strict'or k.startswith('strict-'))==len(high),'strict rows')
    rec=dict(source=source,script={k:hashfile(ar.P/k)for k in SCRIPT},full=pop.n,axis=stage,
        distinct=len(pop.first),peak=int(pop.weak[best]),ties=len(winner),chosen=best,strict=len(high),
        strict_distinct=int((pop.weak[pop.first]>1000).sum()),strict_drop_both=int(pop.strong[high].sum()),
        total=int(len(lines)*width.sum()),datasets={d:len(v['owners'])for d,v in rows.items()},tables=registry)
    t.s.rs.fixed(t.ROOT/'paired_summary.json',rec,verify)
    print('published',stage,verify,len(registry),{k:v for k,v in rec.items()if k not in ('source','script','tables')},flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('stage',choices=tuple(ar.fold.STUDIES))
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    run(args.stage,args.verify,args.smoke)
