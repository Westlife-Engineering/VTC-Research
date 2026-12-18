"""Reconcile primary and fixed-static panels, with direct probes of pre-specified windows."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import numpy as np
import os

from common6 import require,load,digest,hashfile
import paired_panels as pp
from expanded_actions import install,static,inventory
install()

SCOPES=('P47','P48','P49','P50')


class View:
    def __init__(self,stage):
        study=self.study=inventory.Study(stage)
        self.stage=stage
        self.u=u=study.u
        self.src=src=dict(study.sources)
        src.update(program_join=hashfile(Path(__file__)),inventory=hashfile(u.ROOT/'action_summary.json'),
                   statics=hashfile(Path(static.__file__)))
        mark=load(u.ROOT/'action_summary.json')
        require(mark['stamp']==digest(mark['report'])and mark['report']['stage']==stage,'primary summary')
        p=self.pop=study.pop
        self.mask=study.mask
        self.risk=study.risk
        self.bits={}
        self.mask_labels=u.mask_labels()
        self.tables={}
        self.deploy=np.ones(study.l,bool)
        if stage=='P49':
            self.deploy[np.asarray(u.DIAGNOSTIC_LINES)]=False
        self.rates=np.empty_like(p.rates)
        self.observed=np.ones(study.n,bool)
        for j,d in enumerate(pp.DS):
            src[d+'_static']=hashfile(static.folder(stage,d)/'accepted.json')
            rec,arrays=static.read(stage,d,modules=(study.ix,study.replay))
            require(rec['positions']==study.n and rec['slots']==len(study.packed[d])and
                    np.all((arrays['bits']&study.packed[d])==arrays['bits'])
                    and np.array_equal(pp.POPCOUNT[arrays['bits']].sum(1),arrays['counts'][:,1]),
                    'signed combined event subset')
            self.rates[:,j]=arrays['counts'][p.slots[:,j],1]
            self.observed&=arrays['observed'][p.slots[:,j]]
            self.bits[d]=arrays['bits']
        self.weak=self.rates.min(1)
        require(np.all(self.weak<=p.weak),'strictly nested criteria')
        self.strict=self.observed&(self.weak>1000)
        self.ranges=(p.axis.astype(np.int64)*study.l+p.line)*study.s+p.state
        require(np.all(np.diff(self.ranges)>0),'position key ordering')
        self.select=p.pos[self.deploy[p.line]]
        self.strong=p.strong.astype(bool)
        self.kind=['deployable','diagnostic']

    def summary(self,idx):
        p=self.pop
        q=idx[self.observed[idx]]
        over=idx[p.weak[idx]>1000]
        keep=idx[self.strict[idx]]
        out=dict(complete=len(idx),distinct=len(np.unique(p.shared[idx])),
            primary_over=len(over),distinct_primary=len(np.unique(p.shared[over])),
            public_original=len(q),public_over=len(keep),distinct_public=len(np.unique(p.shared[keep])),
            public_strong=int(self.strong[keep].sum()),
            primary_peak='',primary_id='',public_at_primary='',public_peak='',public_id='',
            primary_at_public='',public_ties=0,public_distinct_ties=0)
        if len(idx):
            top=p.best(idx)
            out.update(primary_peak=int(p.weak[top]),primary_id=top,public_at_primary=int(self.weak[top]))
        if len(q):
            high=q[self.weak[q]==self.weak[q].max()]
            top=p.best(high)
            out.update(public_peak=int(self.weak[top]),public_id=top,
                  primary_at_public=int(p.weak[top]),public_ties=len(high),public_distinct_ties=len(np.unique(p.shared[high])))
        return out

    def groups(self):
        p,u=self.pop,self.u
        main=self.deploy[p.line]
        grouping=[('risk',self.risk,u.RISK),('mask',self.mask,list(range(len(self.mask_labels)))),
                  ('line',p.line,list(u.LINES))]
        def add_names(key,values,by):
            levels=list(dict.fromkeys(values))
            grouping.append((key,np.asarray([levels.index(s)for s in values])[by],levels))
        if self.stage=='P47':
            for field,vals in [('kind',['reverse' if x.reverse else x.kind for x in u.MASKS]),
                               ('band',['%s,%s'%(x.a,x.b) if x.kind=='band' else x.kind for x in u.MASKS])]:
                add_names(field,vals,self.mask)
        if self.stage=='P48':
            add_names('cp',[v['kind']for v in self.mask_labels],self.mask)
        if self.stage=='P50':
            for j,name in enumerate(('base','k','alpha','g')):
                add_names(name,[v[j] for v in u.SETTINGS],self.risk)
            add_names('origin',['P39'if n in u.PRIOR else 'other'for n in u.RISK],self.risk)
        for j,name in enumerate('LUB'):
            add_names(name,[v[j] for v in u.TRIPLES],p.line)
        for k,subset in enumerate([main,~main]):
            if not subset.any():continue
            scope=self.kind[k]
            ids=p.pos[subset]
            yield dict(scope=scope,family='all',value='all',**self.summary(ids))
            for name,group,names in grouping:
                index={a:ids[b]for a,b in pp.groups(group[ids])}
                for g,label in enumerate(names):
                    if name=='line'and self.deploy[g]==bool(k):continue
                    sub=index.get(g,p.pos[:0])
                    yield dict(scope=scope,family=name,value=label,**self.summary(sub))

    def point(self,i):
        p=self.pop
        return dict(scope=self.kind[int(not self.deploy[p.line[i]])],**self.study.record(i),
              public_original=int(self.observed[i]),public_min=int(self.weak[i]),
              **{d+'_public':int(self.rates[i,j])for j,d in enumerate(pp.DS)})

    def intersection(self,ids):
        require(len(ids)>0,'empty support')
        result={}
        for j,d in enumerate(pp.DS):
            slots=np.unique(self.pop.slots[ids,j])
            for mode,bits in (('primary',self.study.packed[d]),('public',self.bits[d])):
                z=np.full(250,255,np.uint8)
                for start in range(0,len(slots),4096):
                    z&=np.bitwise_and.reduce(bits[slots[start:start+4096]],axis=0)
                result[d+'_'+mode]=int(pp.POPCOUNT[z].sum())
        for mode in ('primary','public'):
            result[mode+'_intersection']=min(result[d+'_'+mode]for d in pp.DS)
        return result

    def support(self):
        p=self.pop
        left,right=pp.ranges(p.axis,p.line,p.state,p.pos[self.strict])
        for a,b in zip(left,right):
            ids=p.pos[a:b+1]
            yield dict(**dict(self.study.name(a),t_closed=self.study.name(b)['t_closed']),
                scope=self.kind[int(not self.deploy[p.line[a]])],start=int(a),stop=int(b),positions=len(ids),
                distinct=len(np.unique(p.shared[ids])),all_strong=int(self.strong[ids].all()),
                worst=int(self.weak[ids].min()),best=int(self.weak[ids].max()),**self.intersection(ids))

    def candidates(self,r,masks,line,lo,hi,open_left=False):
        """Every threshold in the stated interval, with the exact risk comparator."""
        s=self.study
        y=s.axes[r]
        a=np.searchsorted(y,lo,side='right'if open_left else 'left')
        b=np.searchsorted(y,hi,side='left')
        require(0<=a<=b<len(y),'stated interval')
        v=np.arange(a,b+1,dtype=np.int64)
        coords=((np.asarray(masks,dtype=np.int64)[:,None]*s.l+line)*s.s+v[None]).ravel()
        row=s.rows[r]
        flags=np.searchsorted(row['change'],coords,side='right')-1
        win=(row['decisions'][flags]&np.uint64(2**24-1))==2**24-1
        checks=row['conditions'][flags]
        complete=(checks&128)!=0
        q=coords+r*s.w*s.l*s.s
        ids=np.searchsorted(self.ranges,q[complete])
        require(np.array_equal(self.ranges[ids],q[complete]),'preset coordinates')
        return dict(states=len(q),raw=int(win.sum()),all12=int(((checks&1)>0).sum()),
                    full=int(complete.sum()),strong=int(((checks&512)>0).sum())),ids

    def probe(self,label,risks,masks,lo,hi,open_left=False,lines=None):
        p=self.pop
        for line in (self.u.LINES if lines is None else lines):
            total=defaultdict(int)
            cells=[]
            for risk in risks:
                counts,ids=self.candidates(self.u.RISK.index(risk),masks,line,lo,hi,open_left)
                for k,v in counts.items():total[k]+=v
                cells.append(ids)
            ids=np.concatenate(cells)
            complete=len(ids)==total['states']
            rec=dict(preset=label,risk='+'.join(risks),mask_ids=' '.join(map(str,masks)),
                scope=self.kind[int(not self.deploy[line])],line=line,lo=lo,hi=hi,open_left=int(open_left),
                **total,strict=int((p.weak[ids]>1000).sum()),public_strict=int(self.strict[ids].sum()),
                first=''if not len(ids)else int(ids[0]),primary_low='',public_low='',
                VisA_primary='',MVTec_primary='',KSDD2_primary='',VisA_public='',MVTec_public='',
                KSDD2_public='',primary_intersection='',public_intersection='')
            if complete:
                rec.update(primary_low=int(p.weak[ids].min()),public_low=int(self.weak[ids].min()),
                           **self.intersection(ids))
            yield rec

    def probes(self):
        if self.stage=='P47':
            key=[0,1,2,3,4,5,6,7,12,24,25]
            require(self.u.MASKS[24]==self.u.Mask('band',.435,.44,.36,False),
                    'pressure mask')
            for t in (1.2,1.25):
                for k in key:yield from self.probe('P40_same_gate',('MS0297',),[k],t,t)
            for risk,lo,hi in [('TM0711',1.199,1.204),('TM0177',1.298,1.301),('TM0177',1.30,1.30)]:
                for k in range(self.study.w):
                    yield from self.probe('band', (risk,), [k],lo,hi)
                yield from self.probe('two_prior',(risk,),[3,4],lo,hi)
        elif self.stage=='P48':
            m=[next(int(x['index'])for x in self.mask_labels if x['ms0298']==name)
               for name in ('AC0023','AC0071','AC0075','AC0003','AC0659')]
            for a in [[v]for v in m]+[m[:3],m[3:],m]:
                yield from self.probe('matched_P32',('MS0298',),a,
                     1.1645577491848236,1.1719262000932436,True)
        elif self.stage=='P49':
            for risks,lo,hi in [(('TM0177',),1.298,1.301),(('TM0133','TM0148'),1.255,1.265)]:
                for k in [[6],[7],[8],[6,7,8]]:
                    yield from self.probe('low_roles',risks,k,lo,hi)
        elif self.stage=='P50':
            for i,name in enumerate(self.u.RISK):
                yield from self.probe('fixed_signal', (name,), [self.u.CP31.index(.435696935861624)],
                                      1.30,1.30,lines=[0])

    def join_masks(self):
        """Pair masks only at identical risk, t, L, U and B on the accepted lattice."""
        p=self.pop
        group={m:ids for m,ids in pp.groups(self.mask)}
        order=(self.risk.astype('i8')*self.study.l+p.line)*self.study.s+p.state
        a0=[3,4,5] if self.stage=='P47' else [0,38,76]if self.stage=='P48' else []
        for a in a0:
            left=group.get(a,p.pos[:0])
            for b in range(self.study.w):
                right=group.get(b,p.pos[:0])
                i,k=inventory.matched(order[left],order[right])
                x,y=left[i],right[k]
                yield dict(left=a,right=b,left_complete=len(left),right_complete=len(right),both=len(i),
                    left_strict_total=int((p.weak[left]>1000).sum()),right_strict_total=int((p.weak[right]>1000).sum()),
                    left_public_total=int(self.strict[left].sum()),right_public_total=int(self.strict[right].sum()),
                    left_public=int(self.strict[x].sum()),right_public=int(self.strict[y].sum()),
                    both_public=int((self.strict[x]&self.strict[y]).sum()),
                    **inventory.paired_difference(x,y,p,self.study.metric))

    def export(self,verify):
        s=self.study
        p=self.pop
        out=s.u.HERE/'results'/'comparison'
        def add(k,v):pp.public(out,k,v,verify,self.tables,part=3200)
        groups=list(self.groups())
        add('panels',groups)
        add('windows',self.probes())
        add('same_mask_effects',self.join_masks())
        add('support',self.support())
        # Primary maxima, public maxima, and every original-and-public majority candidate.
        ids={int(r[k])for r in groups for k in ('primary_id','public_id')if r[k]!=''}
        add('representatives',(self.point(i) for i in sorted(ids)))
        add('joint_majority',(self.point(i)for i in p.pos[self.strict]))
        report=dict(sources=self.src,tables=self.tables,stage=self.stage,totals=self.summary(self.select))
        self.study.ix.draw.fixed(s.u.ROOT/'common_summary.json',dict(report=report,stamp=digest(report)),verify)
        print('accepted',self.stage,verify,digest(report),report['totals'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=SCOPES)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    View(args.stage).export(args.verify)
