"""Exhaustive split-action comparisons. All public counts retain original state multiplicities."""
from argparse import ArgumentParser
import csv
from importlib import import_module
from itertools import combinations
from pathlib import Path
import os
import sys
import numpy as np
from common6 import hashfile, require, load, digest
import paired_panels as pp

HERE=Path(__file__).resolve().parent
CONFIG={'P45':('upper_action','ua'),'P47':('dual_scale','du')}
METRIC=('micro','fp','tp','inclusive_micro','inclusive_fp','strict_micro','strict_fp',
        'AUROC','AP','micro05','rounded_AUROC','rounded_AP','rounded_micro05')
EPSILON=1e-14


def load_context(stage):
    folder,prefix=CONFIG[stage]
    target=HERE.parent/folder
    sys.path.insert(0,str(target))
    modules=[import_module(prefix+'_'+s)for s in ('grid','run','index','points','replay')]
    modules[2].install()
    from verification.archived import install
    install()
    from sr_results import locate,recount
    return modules,locate,recount


def comparable(ids,flags):
    rows=ids[flags[ids]]
    return rows


def matched(a,b):
    """Both inputs sorted by the same unique state key."""
    require(np.all(a[1:]>a[:-1]) and np.all(b[1:]>b[:-1]),'coordinate duplicates')
    _,i,j=np.intersect1d(a,b,assume_unique=True,return_indices=True)
    return i,j


def paired_difference(a,b,pop,metric):
    """Summarize paired ORIGINAL and resampled differences, conditioning on both complete."""
    both=len(a)
    require(len(b)==both,'pair shape')
    if not both:
        return {}
    out={}
    w=pop.weak
    out.update(left_strict=int((w[a]>1000).sum()),right_strict=int((w[b]>1000).sum()),
               both_strict=int(((w[a]>1000)&(w[b]>1000)).sum()),
               same_score=int((pop.shared[a]==pop.shared[b]).sum()))
    items=[('minimum',w)]
    for j,d in enumerate(pp.DS):
        items.append((d,pop.rates[:,j]))
        for k in ((0,1,7)if j<2 else (8,)):
            items.append((d+'_'+METRIC[k],metric[d][:,k]))
    for name,v in items:
        diff=v[b].astype(np.float64)-v[a]
        out.update({name+'_up':int((diff>EPSILON).sum()),name+'_down':int((diff< -EPSILON).sum()),
                    name+'_mean_delta':float(diff.mean()),name+'_median_delta':float(np.median(diff))})
    return out


class Study:
    def __init__(self,stage):
        self.stage=stage
        (u,run,ix,points,replay),locate,recount=load_context(stage)
        self.u=u
        self.run=run
        self.ix=ix
        self.replay=replay
        grid=self.grid=run.open_grid()
        self.w,self.l,self.s=u.WIDTH,len(u.TRIPLES),u.STATE_COUNT
        self.dir=u.HERE/'results'/'paired'
        self.labels=u.labels()
        self.masks=u.mask_labels() if stage=='P47' else [dict(index=i,cp31=v)for i,v in enumerate(u.LEVELS)]
        self.sources={'scan':hashfile(grid[0]/'accepted.json'),'program':hashfile(Path(__file__)),
            'recount':hashfile(Path(locate.__code__.co_filename)),'panels':hashfile(HERE/'paired_panels.py')}
        self.files={}
        self.axes=[]
        self.raw=[]
        locs=[]
        self.rows=[]
        self.metric={}
        self.margin={}
        require(len(u.FIELDS)==14 and tuple(u.DS)==pp.DS,'definition')
        for i,job in enumerate(run.tasks()):
            name=job[0]
            row=run.read(grid,job)
            self.axes.append(row['shared'])
            require(job==(u.RISK[i],0,self.w) and len(row['shared'])==self.s and
                    np.all(np.diff(row['shared'])>0) and np.isposinf(row['shared'][-1]),'risk range')
            self.raw.append(recount(row,self.s,self.w,self.l))
            locs.append(locate(row,self.s,i,self.w,self.l))
            self.rows.append(row)
        self.raw=np.stack(self.raw,axis=0)
        loc=np.concatenate(locs,axis=0)
        self.off=off=np.cumsum([0]+list(map(len,locs)),dtype=np.int64)
        self.n=n=len(loc)
        total=self.raw.sum(axis=(0,1,2),dtype=np.int64)
        require(n==int(total[-3]) and int(grid[1]['counts']['states'])==u.TOTAL and
                all(int(v)==int(grid[1]['counts'][k]) for k,v in zip(u.FIELDS,total)),'all original counts')
        self.total=dict(zip(u.FIELDS,map(int,total)))
        slots=np.empty((n,3),np.uint32)
        counts=np.empty((n,3,len(pp.FIELDS)),np.int16)
        self.packed={}
        self.against={}
        for j,d in enumerate(u.DS):
            def field(k):
                return np.concatenate([row[d+'_'+k]for row in self.rows])
            self.metric[d]=np.column_stack([field('counts'),field('rank')])
            require(self.metric[d].shape==(n,13),'observed metric layout')
            if j<2:
                self.margin[d]=field('minimum')
            old=u.ROOT/'overlap'/d/'accepted.json'
            self.sources[d+'_history']=hashfile(old)
            require(load(old)['dataset']==d,'history dataset')
            if stage=='P45':
                require(load(old)['counts']==dict(P34=23156,P39=47807,P40=2),'historical witnesses')
            self.sources[d+'_points']=hashfile(points.DEST/d/'accepted.json')
            rec,_=points.check(d)
            require(rec['design']['points']==n,'native verification')
            for name,tag in [('index',ix.tag(d)),('joint',replay.joint.tag(d))]:
                self.sources[d+'_'+name]=hashfile(u.run_dir(tag)/'accepted.json')
            rec,x=ix.read_index(d,('slots','owners','offsets'))
            raw,y=replay.joint.read(d,('counts','against','mask'))
            require(tuple(raw['spec']['reference'])==tuple(u.REF) and
                    tuple(raw['spec']['columns'])==pp.FIELDS and
                    np.array_equal(x['offsets'],off) and x['slots'].shape==(n,) and
                    np.array_equal(x['slots'][x['owners']],np.arange(len(y['counts']))),'aligned draw grid')
            pp.verify_counts(y['counts'],y['against'],y['mask'],u.REF.index('AP192'),j==2)
            self.packed[d]=y['mask']
            self.against[d]=y['against']
            slots[:,j]=x['slots']
            counts[:,j]=y['counts'][x['slots']]
            print('checked',stage,d,n,len(y['mask']),flush=True)
        self.pop=p=pp.Population(loc,slots,counts)
        self.risk,self.mask=np.divmod(p.axis,self.w)
        self.key=p.axis.astype('i8')*self.s+p.state
        # Positions in each line are sorted by risk, mask and state.
        self.by_line={i:q for i,q in pp.groups(p.line)}
        self.summary_template={k:''for k in p.summary(p.pos[:1])}
        self.summary_template.update(positions=0,distinct=0,strict=0,distinct_strict=0,
                                     strict_drop_both=0,strict_drop_fp=0,above_55=0)

    def public(self,key,rows,verify,part=2800):
        pp.public(self.dir,key,rows,verify,self.files,part=part)

    def name(self,i):
        r=self.risk[i]
        z=self.axes[r]
        a=self.pop.state[i]
        return dict(risk=self.u.RISK[r],mask_index=int(self.mask[i]),line=int(self.pop.line[i]),
                    t_open=float(z[a-1])if a else '-inf',t_closed=float(z[a])if a+1<len(z)else '+inf')

    def record(self,i):
        rec=dict(**self.name(i),**self.pop.record(i))
        for d,a in self.metric.items():
            rec.update({d+'_'+k:(int(v) if j<7 else float(v))for j,(k,v)in enumerate(zip(METRIC,a[i]))})
            if d in self.margin:
                rec.update({d+'_least_'+k:float(v)for k,v in zip(('micro','fp','AUROC'),self.margin[d][i])})
        return rec

    def summary(self,ids):
        return self.pop.summary(ids)if len(ids)else self.summary_template

    def panels(self):
        u,p=self.u,self.pop
        shape=self.raw.shape[:3]
        R,M,L=np.ogrid[tuple(slice(s)for s in shape)]
        arr=np.array(u.TRIPLES)
        def grouping(name,values,levels):
            codes=np.broadcast_to(values,shape)
            native=self.raw.reshape(-1,len(u.FIELDS))
            lines=codes[self.risk,self.mask,p.line]
            by={v:k for v,k in pp.groups(lines)}
            for i,key in enumerate(levels):
                keep=(codes.ravel()==i)
                total=len(keep.nonzero()[0])*self.s
                raw=native[keep].sum(axis=0,dtype=np.int64)
                ids=by.get(i,p.pos[:0])
                require(len(ids)==raw[-3],'panel position count')
                yield dict(group=name,label=key,states=total,**dict(zip(u.FIELDS,map(int,raw))),**self.summary(ids))
        yield from grouping('all',0,['all'])
        yield from grouping('risk',R,u.RISK)
        yield from grouping('mask',M,range(self.w))
        yield from grouping('line',L,range(self.l))
        for j,role in enumerate('LUB'):
            levels=list(dict.fromkeys(arr[:,j]))
            yield from grouping(role,np.array([levels.index(k) for k in arr[:,j]]),levels)
        if self.stage=='P47':
            levels=['CP31','CP30','band','reverse_band']
            yield from grouping('kind',np.array([levels.index('reverse_band' if m.reverse else m.kind)
                                for m in u.MASKS])[None,:,None],levels)
        if self.stage=='P45':
            factors=(*u.FACTORIAL,*u.EXTRA)
            for k,name in [(0,'D'),(2,'lambda'),(3,'beta'),(4,'coverage')]:
                levels=list(dict.fromkeys(v[k]for v in factors))
                code=[levels.index(factors[u.UPPER.index(x)][k])for x in arr[:,1]]
                yield from grouping(name,np.array(code),levels)

    def histogram(self):
        p=self.pop
        block=p.axis*self.l+p.line
        by={v:q for v,q in pp.groups(block)}
        for i,count in enumerate(self.raw.reshape(-1,len(self.u.FIELDS))):
            z,j=divmod(i,self.l)
            r,m=divmod(z,self.w)
            ids=by.get(i,p.pos[:0])
            require(len(ids)==count[-3],'native panel size')
            best=p.best(ids) if len(ids) else None
            yield dict(risk=self.u.RISK[r],mask_index=m,line=j,states=self.s,
                **dict(zip(self.u.FIELDS,map(int,count))),strict=int((p.weak[ids]>1000).sum()),
                strict_both=int(((p.weak[ids]>1000)&(p.strong[ids]>0)).sum()),
                best_position=best,best_minimum=''if best is None else int(p.weak[best]))

    def common(self,indices):
        hits={}
        for j,d in enumerate(pp.DS):
            bits=np.bitwise_and.reduce(self.packed[d][self.pop.slots[indices,j]],axis=0)
            hits[d+'_common']=int(pp.POPCOUNT[bits].sum())
        return hits

    def spans(self):
        p=self.pop
        for left,right in zip(*p.majority):
            ids=p.pos[left:right+1]
            first=self.name(left)
            first['t_closed']=self.name(right)['t_closed']
            yield dict(**first,first=int(left),last=int(right),length=len(ids),
                different_scores=len(np.unique(p.shared[ids])),all_both=int(p.strong[ids].min()),
                minimum=int(p.weak[ids].min()),peak=int(p.weak[ids].max()),**self.common(ids))

    def controls(self):
        p=self.pop
        k=p.best(p.pos)
        for i,name in enumerate(self.u.REF):
            vals=np.column_stack([self.against[d][p.slots[:,j],i]for j,d in enumerate(pp.DS)])
            weak=vals.min(1)
            yield dict(control=name,positions=self.n,distinct=len(p.first),strict=int((weak>1000).sum()),
                       different_strict=int((weak[p.first]>1000).sum()),peak=int(weak.max()),
                       **dict(zip(pp.DS,map(int,vals[k]))))

    def line_changes(self):
        p,u=self.pop,self.u
        # Full original decisions are paired first, irrespective of acceptance of either side.
        selected=[]
        for a,b in combinations(range(self.l),2):
            diff=[j for j in range(3)if u.TRIPLES[a][j]!=u.TRIPLES[b][j]]
            if len(diff)!=1:
                continue
            role=diff[0]
            tag='LUB'[role]
            if self.stage=='P45' and role==1:
                factors=(*u.FACTORIAL,*u.EXTRA)
                x,y=[factors[u.UPPER.index(u.TRIPLES[v][1])]for v in (a,b)]
                varying=[j for j in (0,2,3,4) if x[j]!=y[j]]
                if len(varying)==1:
                    k=varying[0]
                    tag={0:'D',2:'lambda',3:'beta',4:'C'}[k]
                    if k==2 and x[k]>y[k]:
                        a,b=b,a
                elif x[0:3]==y[0:3] and 'off' in (x[3],y[3]):
                    tag='beta_and_C'
                elif 'X_OO_8_FR' in (u.TRIPLES[a][1],u.TRIPLES[b][1]):
                    tag='vs_peak_U'
                    if u.TRIPLES[b][1]=='X_OO_8_FR':
                        a,b=b,a
                else:
                    continue
            selected.append((a,b,tag))
        values=np.zeros((len(selected),3),dtype=np.int64)
        for row in self.rows:
            x=row['change'].astype(np.int64)
            width=np.diff(x,append=self.w*self.l*self.s)
            flags=np.column_stack([(row['decisions']&np.uint64(2**24-1))==2**24-1,
                      (row['conditions']&1)!=0,(row['conditions']&128)!=0])
            # Pack the state dimension so all paired intersections include every state.
            outcomes=[np.packbits(np.repeat(flag,width).reshape(self.w,self.l,self.s),axis=-1)
                      for flag in flags.T]
            for k,table in enumerate(outcomes):
                for i,(a,b,_)in enumerate(selected):
                    values[i,k]+=int(pp.POPCOUNT[table[:,a]&table[:,b]].sum())
        for (a,b,tag),counts in zip(selected,values):
            left,right=[self.by_line.get(k,p.pos[:0])for k in (a,b)]
            i,j=matched(self.key[left],self.key[right])
            require(len(i)==counts[2],'paired raw vs complete point alignment')
            changes=paired_difference(left[i],right[j],p,self.metric)
            out=dict(factor=tag,left=a,right=b,states=len(self.rows)*self.w*self.s)
            for k,shared in zip(('raw','all12','spare_iso_omit'),counts):
                na,nb=[int(self.raw[:,:,line,u.FIELDS.index(k)].sum())for line in (a,b)]
                out.update({k+'_both':int(shared),k+'_left_only':na-int(shared),k+'_right_only':nb-int(shared)})
            yield dict(**out,**changes)

    def export(self,verify):
        p=self.pop
        def publish(label,rows,part=2800):
            self.public(label,rows,verify,part)
        for file in sorted(self.u.OUT.glob('*.csv')):
            with file.open()as fp:
                publish(file.stem,csv.DictReader(fp))
            require(self.files[file.stem]['sha256']==hashfile(file),'source inventory')
        if self.stage=='P45':
            publish('masks',self.masks)
            publish('actions',(dict(upper=x,D=d,A=a,weight=l,beta=b,C=c)
                for x,(d,a,l,b,c) in zip(self.u.UPPER,(*self.u.FACTORIAL,*self.u.EXTRA))))
        publish('panels',self.panels())
        publish('slices',self.histogram())
        publish('thresholds',p.thresholds())
        publish('facets',p.facets(p.pos))
        publish('controls',self.controls())
        publish('spans',self.spans())
        publish('matched',self.line_changes())
        winners=p.pos[p.weak>1000]
        publish('over_half',(self.record(i)for i in winners),2000)
        show={p.best(q)for q in self.by_line.values()}
        for v in (self.risk,self.mask):
            show.update(p.best(q)for _,q in pp.groups(v))
        show.add(p.best(p.pos))
        publish('representatives',(self.record(i)for i in sorted(show)))
        report=dict(stage=self.stage,states=self.u.TOTAL,counts=self.total,summary=p.summary(p.pos),
                    sources=self.sources,tables=self.files)
        self.ix.draw.fixed(self.u.ROOT/'action_summary.json',dict(report=report,stamp=digest(report)),verify)
        print('accepted',self.stage,verify,digest(report),report['summary'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=tuple(CONFIG))
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    Study(args.stage).export(args.verify)
